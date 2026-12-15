# OCR and image correction

This folder contains the project's document OCR, image preprocessing, Markdown cleanup,
report parsing, spreadsheet review, and audit tools. Install the dependencies with `uv`:

```bash
uv sync --project ocr_image_correction
uv run --project ocr_image_correction python ocr_image_correction/ocr_processor_new.py \
  --input-dir /path/to/authorized/reports --output-dir results/markdown
```

The code defaults to `../data/raw/medical_reports/` and `../results/markdown/`.
Supply an authorized local input folder with `--input-dir`; report data is not included
in this public showcase.
