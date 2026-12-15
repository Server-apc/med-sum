# Recorded evaluation results

These are actual aggregate values from the original project artifacts:

- `tale_eval_test_summary_original.json` was copied unchanged from
  `fine_tune/TALE/results/eval_test_summary.json`.
- `biovil_semantic_results.json` was copied unchanged from the project-level BioViL-T
  evaluation output.

## TALE held-out test summary

The `tale_full` row reports **231** test examples:

| Metric | Recorded value |
|---|---:|
| ROUGE-1 | 0.8097 |
| ROUGE-2 | 0.6590 |
| ROUGE-L | 0.7036 |
| BERTScore | 0.9482 |
| Term preservation rate (TPR) | 0.7818 |
| Term anchoring rate (TAR) | 0.9058 |
| NLI support rate | 0.9932 |
| NLI contradiction rate | 0.0045 |
| Number hallucination rate | 0.0000 |
| Negation error rate | 0.0000 |
| TALE score | 0.9090 |

These are the values as recorded in the existing summary, not a guarantee of
performance on new data. The reference explanations were authored by an LLM and are
not clinician-reviewed, as noted in the original TALE documentation.

## Separate BioViL-T semantic-similarity run

The original `biovil_semantic_results.json` reports 268 examples and 1,538 generated
claims. At its configured 0.7 similarity threshold, 1,365 claims (88.75%) were
classified as semantically supported; mean similarity was 0.8596. The source result
explicitly warns that semantic similarity is **not equivalent to clinical entailment
or hallucination detection**.

This BioViL-T result is a separate evaluation and should not be combined with the
TALE test metrics above.
