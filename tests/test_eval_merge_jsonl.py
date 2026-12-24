import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from config.benchmarks import BENCHMARKS
from scripts import eval_merge_jsonl as replay


class ReplayTests(unittest.TestCase):
    def test_registered_benchmarks_in_canonical_and_legacy_layouts(self):
        for name, tasks in BENCHMARKS.items():
            task = tasks[0]["name"]
            for middle in [(), ("cram",)]:
                with self.subTest(name=name, middle=middle):
                    path = Path("results", "llava", name.upper(), *middle, task, "last", "merge.jsonl")
                    self.assertEqual(replay.parse_result_layout(path)[:3], (name, task, "last"))

    def test_unrecognized_benchmark_is_not_guessed(self):
        with self.assertRaises(ValueError):
            replay.parse_result_layout(Path("results/llava/other/cram/task/last/merge.jsonl"))

    def replay_fixture(self, name, annotations, predictions, expected, explicit=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stage = root / "TriGap" / "cram" / name / "last"
            stage.mkdir(parents=True)
            (stage / "merge.jsonl").write_text(
                "".join(json.dumps(value) + "\n" for value in predictions), encoding="utf-8"
            )
            ann = root / "test.json"
            ann.write_text(json.dumps(annotations), encoding="utf-8")
            cfg = next(c for c in BENCHMARKS["trigap"] if c["name"] == name)
            args = ["eval_merge_jsonl.py", str(stage)]
            if explicit:
                args.extend(["--benchmark", "trigap", "--task-id", str(BENCHMARKS["trigap"].index(cfg))])
            with patch.dict(cfg, eval_annotation_path=str(ann)), patch.object(sys, "argv", args):
                self.assertEqual(replay.main(), 0)
            self.assertEqual((stage / "Result.text").read_text(encoding="utf-8").splitlines(), expected)

    def test_same_id_different_questions_use_the_primary_scorer(self):
        self.replay_fixture(
            "IconQA",
            [{"question_id": 7, "text": "Color?", "answer": "red"},
             {"question_id": 7, "text": "Shape?", "answer": "round"}],
            [{"question_id": 7, "prompt": "Shape?", "text": "round"},
             {"question_id": 7, "prompt": "Color?", "text": "red"}],
            ["Samples: 2", "Accuracy: 100.00%"],
        )

    def test_explicit_docvqa_uses_anls_instead_of_exact_match(self):
        self.replay_fixture(
            "DocVQA",
            [{"question_id": 1, "answer": ["dark", "blue"]}],
            [{"question_id": "1", "text": "blur"}],
            ["Samples: 1", "ANLS: 75.00%"],
            explicit=True,
        )


if __name__ == "__main__":
    unittest.main()
