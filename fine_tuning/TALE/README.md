# TALE: Term-Anchored Lay Explanation of radiology reports (offline, CPU, Indic)

TALE turns a radiology report (OCR markdown) into an 8–10 sentence patient explanation.
Every key medical word in the explanation is **kept as written in the report** and followed
by its **meaning in brackets**. The explanation can then be translated into Indian languages,
and the whole pipeline runs offline on a CPU laptop.

```
raw report ─► [1] pre-processing ─► [2] lexicon term hints ─► [3] BioBART-v2-large + LoRA
          ─► [4] source-grounded guards G0–G8 ─► [5] term-protected translation (NLLB-600M)
```

## What is new (thesis contributions)

| # | Contribution | Where |
|---|---|---|
| C1 | **Term-anchored explanation as a task**. The definition, the style guide, the automatic validator, and 2,071 reference explanations (authored by Claude, each one machine-validated). | `gold/STYLE_GUIDE.md`, `tale/validate_gold.py` |
| C2 | **A report-faithful pre-processing layer**. It recovers impressions that the earlier pipeline cut at 255 characters, turns the CT-severity tables into sentences, removes CORADS legends and signatures, de-identifies patients, rejects journal articles, and builds a fact frame. | `tale/preprocess.py`, Fig. 01 |
| C3 | **Lexicon-Augmented Generation (LAG)**. A radiology lay lexicon is mined from the train references, and each term gets a *salience* score: P(explained \| present in the report). The most salient glosses are fed to the model as `[TERMS]`, so a 0.46B model only has to place explanations, not memorise them. | `tale/lexicon.py`, `tale/modeling.py`, Fig. 11 |
| C4 | **Source-grounded, auditable guards (G0–G8)**. These are deterministic checks against the source report covering brackets, repetition, numbers, negation, unsupported findings, laterality, gloss insertion and filler. They need no references and work for any model (they also improve MedGemma). Every edit is logged. | `tale/postprocess.py`, Fig. 06 |
| C5 | **Term-Protected Translation (TPT)**. English terms are masked before translation, the gloss is translated, and the term is restored, with a placeholder-loss check and a repair step. Patients see the exact word printed on their report, explained in their own language. | `tale/translate.py`, Fig. 10 |
| C6 | **A multi-axis evaluation**. It measures term preservation and term anchoring, NLI faithfulness, negation and number errors, readability of the plain layer, cost, and a composite TALE-Score. It reports bootstrap CIs and paired tests. | `tale/evaluate.py`, Figs. 03–09 |
| C7 | **Low-cost deployment**. A 3.8%-parameter LoRA is trained on an 8 GB Pascal GPU. Inference runs with int8 on 4 CPU threads, with no network access. | `tale/cli.py`, `scripts/export_offline.py` |

## Why the old setup could not "beat MedGemma"

BioBART was trained on MedGemma-4B outputs and evaluated against MedGemma-4B outputs, so a
student can at best copy its teacher. TALE fixes the protocol: **all systems, MedGemma included,
are scored against independent references** and on reference-free safety metrics computed from
the source report.

## Run

```bash
# 0. environment: layered venv on the 'gpu' conda env (+ peft, textstat, sacrebleu)
python -m tale.preprocess --src ../../results/markdown --meta ../gemma_output/target_summary_v2.csv --out data/reports_clean.jsonl
python -m tale.split
python -m tale.validate_gold --inputs data/shards/shard_00.jsonl --outputs gold/claude/shard_00
python -m tale.collect_refs          # -> gold/references.jsonl
python -m tale.lexicon               # -> lexicon/tale_lexicon.json
python -m tale.train_lora --run lora_lag                      # full TALE
python -m tale.train_lora --run lora_plain --no_hints         # ablation
python scripts/run_baselines.py                               # MedGemma / old BioBART
python -m tale.pipeline --model models/lora_lag/merged --name tale --device cuda
python -m tale.pipeline --guard_only medgemma_tale            # guards on MedGemma
python -m tale.evaluate --systems medgemma_v2_old biobart_old medgemma_tale medgemma_tale+guard tale_raw tale_full
python scripts/run_translation.py --system tale_full --langs hindi marathi
python scripts/plots.py                                       # -> results/figures/*.png|pdf

# laptop (offline, CPU)
python scripts/export_offline.py      # once, creates models/offline/ (~4.3 GB)
python -m tale.cli report.md --langs hindi marathi --threads 4   # add --fast for int8
```

## Notes and limitations
* The references were written by an LLM (Claude) and pass the automatic validator. They have not yet
  been reviewed by a radiologist. A clinician review of the 231 test references is the
  recommended next step before the numbers go into the thesis.
* The NLI faithfulness metric uses best-evidence entailment and is lenient (all systems score
  about 0.96). The negation and number checks, and the guard audit, are more discriminative.
* Translation uses NLLB-200-distilled-600M, which runs locally without remote code.
  IndicTrans2 is likely stronger for Indic languages but needs `trust_remote_code`. It can be swapped into
  `TermProtectedTranslator` if that is acceptable.
