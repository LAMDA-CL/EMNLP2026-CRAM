# Erratum: CRAM Results on TriGap

An unexpected reference-matching behavior in the ChemVQA evaluation script released with [PRISM](https://github.com/LAMDA-CL/Prism) was reported in [PRISM issue #7](https://github.com/LAMDA-CL/Prism/issues/7). CRAM followed the TriGap evaluation pipeline provided by PRISM, so its reported ChemVQA scores were also affected. Following the correction to this pipeline, we re-evaluated the ChemVQA results and updated the corresponding average scores.

## Reference Matching in the PRISM Evaluation Pipeline

In the TriGap ChemVQA test split, there are 3,000 questions but only 1,576 distinct question IDs. Different questions about the same molecule image can therefore have the same `question_id`.

The original PRISM evaluator in [`backbone/shared/eval/eval_deepseek_r1.py`](https://github.com/LAMDA-CL/Prism/blob/main/backbone/shared/eval/eval_deepseek_r1.py) indexed annotations using only `question_id`. When multiple annotations shared an ID, the dictionary retained the last annotation with that ID. As a result, predictions for different questions about the same image were compared against a single reference answer.

## Corrected Evaluation

Reference matching now uses **both the question ID and the question text**. Annotations are indexed by `(annotation['question_id'], annotation['text'])`, and predictions retrieve their references using `(result['question_id'], result['prompt'])`. The corresponding code change is available in [PRISM pull request #8](https://github.com/LAMDA-CL/Prism/pull/8).

## Updated Results

The table below reports the corrected CRAM results on TriGap. **Only the ChemVQA scores and the corresponding averages are updated**.

![Corrected CRAM results on TriGap, including updated ChemVQA scores and ten-dataset averages.](docs/assets/images/erratum_trigap_cram.png)

Under the corrected evaluation, CRAM achieves **45.80% on ChemVQA**, ranking second among the compared methods, and retains the highest average accuracy on TriGap at **49.95%**. DISCO achieves the highest ChemVQA accuracy at **46.53%**. Please use the corrected values in this table when reporting or comparing these results.

The [released predictions](results/llava/TriGap/cram/ChemVQA/last/merge.jsonl) are unchanged. Scoring them against the [test annotations](https://huggingface.co/datasets/JuntaoTang/TriGap/blob/49cb511c81bf51668e6a2e0ff18637bb99c3ce4d/ChemVQA/test.json) with the corrected matcher yields 1,374 correct answers out of 3,000. The [per-question comparisons](results/llava/TriGap/cram/ChemVQA/last/ans_gt.json) and the [TriGap summary](results/llava/TriGap/cram/summary.txt) reflect that score.

We thank the community for identifying this behavior and helping clarify the evaluation protocol.
