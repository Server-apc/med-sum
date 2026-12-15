# Radiology Report OCR and Patient-Friendly Summarization

An original project combining document OCR and image preprocessing with LoRA
fine-tuning of Hugging Face BioBART for patient-friendly radiology explanations.
The repository contains the project code and aggregate evaluation artifacts. It does
not include private source reports, report-level Markdown, training references, or
model checkpoints.

## What the project does

1. **OCR and correction** — process radiology PDFs/DOCX files, preprocess scanned
   pages, clean OCR text, and parse reports into structured workbooks.
2. **LoRA fine-tuning** — fine-tune Hugging Face
   [`GanjinZero/biobart-v2-large`](https://huggingface.co/GanjinZero/biobart-v2-large)
   with PEFT. The implementation uses rank 32, alpha 64, dropout 0.05, and targets the
   attention projections and feed-forward layers.
3. **Grounded explanations** — TALE adds report-derived term hints and deterministic
   guards for issues such as unsupported findings, negation, numbers, laterality,
   repetitions, and medical-term glosses.
4. **Evaluation** — evaluate against the project's held-out reference set and keep
   aggregate metrics separate from report-level outputs.

## Recorded results

The figures in [RESULTS.md](results/RESULTS.md) are transcribed from the existing
project evaluation artifacts; they are not newly claimed benchmarks. The held-out
TALE references were authored by an LLM and have not been reviewed by a radiologist.
These results are research measurements, not clinical validation.

## Repository layout

```text
ocr_image_correction/      OCR, image preprocessing, parsing, and audit code
fine_tuning/TALE/          LoRA training, inference, evaluation, and scripts
data/raw/                  Private local inputs; intentionally not tracked
results/                   Aggregate results and an ignored local Markdown output area
```

The OCR dependencies are defined in `ocr_image_correction/pyproject.toml`. To run
OCR on data you are authorized to process:

```bash
uv sync --project ocr_image_correction
uv run --project ocr_image_correction python ocr_image_correction/ocr_processor_new.py \
  --input-dir /path/to/authorized/reports \
  --output-dir results/markdown
```

The TALE training code expects the project's prepared split, reference explanations,
and lexicon under `fine_tuning/TALE/`. Those data files and trained weights are not
included; see `fine_tuning/TALE/README.md` for the original workflow.

## Privacy and reproducibility

- Patient reports and report-level Markdown are deliberately omitted from this
  showcase. Do not remove the `.gitignore` protections or add real patient files to
  a public repository.
- Training data, references, model weights, and local caches are not bundled. A
  reproducible training run requires authorized access to those inputs and the
  Hugging Face base model.
- The BioBART model is identified by its Hugging Face model ID above; review its
  current model-card license and access terms before redistributing any weights.
- The reference explanations are LLM-authored and lack clinician review. The
  semantic-similarity metric is not a substitute for clinical entailment or safety
  assessment.

## Resume summary

Built an OCR-to-explanation pipeline for radiology reports; implemented PEFT LoRA
fine-tuning of Hugging Face BioBART, report-grounded safeguards, and multi-axis
evaluation. See [the recorded metrics](results/RESULTS.md) and the original source
code in this repository.
