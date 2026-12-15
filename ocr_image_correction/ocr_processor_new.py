import os
# Force CPU only to avoid CUDA kernel errors
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import logging
import subprocess
import tempfile
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# Silence docling's internal logging (it dumps full tracebacks to stderr for
# every bad/unsupported file, which is a real source of slowdown across
# thousands of files with multiple worker processes writing to the console).
logging.getLogger("docling").setLevel(logging.ERROR)
logging.getLogger("docx").setLevel(logging.ERROR)

# We'll import postprocess_markdown if available, otherwise just use raw text.
try:
    from postprocess import postprocess_markdown
    HAS_POSTPROCESS = True
except ImportError:
    HAS_POSTPROCESS = False

# ==========================================================
# CONFIG
# ==========================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_ROOT / "data/raw/medical_reports"
OUTPUT_FOLDER = PROJECT_ROOT / "results/markdown"
LOG_FOLDER = PROJECT_ROOT / "results/logs/ocr"
OUTPUT_NAME = None

# Keep worker count modest for CPU-only ML pipelines - too many workers
# fighting over CPU/RAM for model inference can cause thrashing (and, if a
# worker gets OOM-killed, ProcessPoolExecutor silently spawns a replacement,
# which DOES reload the models from scratch - that's the real "loads weights
# again and again" scenario, not the normal per-worker-startup load).
NUM_WORKERS = 4

# This will hold the DocumentConverter instance for each worker process
converter = None


def init_worker():
    """
    Initialize the docling DocumentConverter once per worker process.
    This runs exactly once per worker at pool startup, not per file.
    """
    global converter
    from docling.document_converter import DocumentConverter
    from docling.datamodel.base_models import InputFormat

    # Restrict to the formats we actually feed it. This avoids docling
    # setting up pipelines/models for formats we never use (pptx, html,
    # image, xlsx, audio, etc.), which is unnecessary overhead per worker.
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.DOCX]
    )


def is_temp_or_lock_file(file_path: Path) -> bool:
    """Word/Office lock files start with '~$' and are not real documents."""
    return file_path.name.startswith("~$") or file_path.name.startswith(".~")


def get_clean_name(file_path: Path, base_dir: Path) -> str:
    """
    Extracts name of person, date, month, year from folder structure if possible.
    Folder structure expected: <year>/<month>/<date_str>/<modality>/<filename>
    Example: 2020/AUGUST/19.08.20/BRAIN/HUKUM SINGH.docx
    """
    try:
        rel_path = file_path.relative_to(base_dir)
        parts = rel_path.parts

        if len(parts) >= 4 and parts[0].isdigit() and len(parts[0]) == 4:
            year = parts[0]
            month = parts[1]
            date_str = parts[2]

            name = file_path.stem
            name = name.replace(" ", "_").replace(".", "_")
            date_clean = date_str.replace(".", "_")

            return f"{name}_{date_clean}_{month}_{year}.md"
        else:
            return f"{file_path.stem.replace(' ', '_')}.md"
    except Exception:
        return f"{file_path.stem.replace(' ', '_')}.md"


def convert_doc_to_docx(file_path: Path, tmp_dir: Path) -> Path | None:
    """
    Legacy binary .doc files aren't supported by docling. Convert them to
    .docx with LibreOffice headless first. Returns the new path, or None if
    conversion isn't possible (e.g. LibreOffice not installed, or the file
    fails to convert).
    """
    try:
        result = subprocess.run(
            [
                "soffice", "--headless", "--norestore",
                "--convert-to", "docx",
                "--outdir", str(tmp_dir),
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        converted = tmp_dir / f"{file_path.stem}.docx"
        if result.returncode == 0 and converted.exists():
            return converted
        return None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def process_document(file_path: Path):
    global converter

    # Fixed: base_dir now points at DATA_FOLDER itself, matching how files
    # actually sit on disk (previously an extra, non-existent subfolder was
    # appended here, so relative_to() always failed and every file silently
    # fell back to plain "<name>.md" with no date/month/year in it).
    out_name = OUTPUT_NAME or get_clean_name(file_path, Path(DATA_FOLDER))
    out_md = Path(OUTPUT_FOLDER) / out_name

    if out_md.exists():
        return (file_path.name, "SKIPPED", None)

    if is_temp_or_lock_file(file_path):
        return (file_path.name, "SKIPPED_TEMP", None)

    target_path = file_path
    tmp_dir_ctx = None

    try:
        if file_path.suffix.lower() == ".doc":
            tmp_dir_ctx = tempfile.TemporaryDirectory()
            converted = convert_doc_to_docx(file_path, Path(tmp_dir_ctx.name))
            if converted is None:
                return (
                    file_path.name,
                    "SKIPPED_UNSUPPORTED_DOC",
                    "Legacy .doc format; LibreOffice conversion unavailable/failed",
                )
            target_path = converted

        result = converter.convert(str(target_path))
        markdown = result.document.export_to_markdown()

        if HAS_POSTPROCESS:
            markdown = postprocess_markdown(markdown)

        with open(out_md, "w", encoding="utf-8") as f:
            f.write(markdown)

        return (file_path.name, "SUCCESS", None)

    except Exception as e:
        return (file_path.name, "ERROR", str(e))
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()


def main():
    global DATA_FOLDER, OUTPUT_FOLDER, LOG_FOLDER, OUTPUT_NAME

    parser = argparse.ArgumentParser(description="OCR medical reports to Markdown.")
    parser.add_argument("--input-dir", type=Path, default=DATA_FOLDER)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_FOLDER)
    parser.add_argument("--log-dir", type=Path, default=LOG_FOLDER)
    parser.add_argument("--limit", type=int, help="Process at most this many documents.")
    parser.add_argument("--output-name", help="Use this name when processing a single document.")
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    if args.output_name and args.limit != 1:
        parser.error("--output-name requires --limit 1")

    DATA_FOLDER = args.input_dir
    OUTPUT_FOLDER = args.output_dir
    LOG_FOLDER = args.log_dir
    OUTPUT_NAME = args.output_name

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(LOG_FOLDER, exist_ok=True)

    extensions = {".pdf", ".doc", ".docx"}
    all_candidates = [
        p for p in Path(DATA_FOLDER).rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]

    # Filter out temp/lock files up front so we don't even submit them -
    # no point paying multiprocessing overhead on files we know are junk.
    files_to_process = [p for p in all_candidates if not is_temp_or_lock_file(p)]
    pre_skipped_temp = len(all_candidates) - len(files_to_process)
    files_to_process.sort()
    if args.limit is not None:
        files_to_process = files_to_process[:args.limit]

    if not files_to_process:
        print("No valid documents found.")
        return

    print(f"\nFound {len(all_candidates)} candidate files "
          f"({pre_skipped_temp} temp/lock files excluded up front).")
    print(f"Processing {len(files_to_process)} documents with {NUM_WORKERS} workers...")

    failed = []
    skipped_temp = []
    skipped_unsupported = []
    skipped_done = 0
    success_count = 0

    with ProcessPoolExecutor(max_workers=NUM_WORKERS, initializer=init_worker) as executor:
        future_to_doc = {executor.submit(process_document, doc): doc for doc in files_to_process}

        for future in tqdm(as_completed(future_to_doc), total=len(files_to_process), desc="Documents"):
            doc_name, status, detail = future.result()

            if status == "SKIPPED":
                skipped_done += 1
            elif status == "SKIPPED_TEMP":
                skipped_temp.append(doc_name)
            elif status == "SKIPPED_UNSUPPORTED_DOC":
                skipped_unsupported.append((doc_name, detail))
            elif status == "SUCCESS":
                success_count += 1
            elif status == "ERROR":
                failed.append((doc_name, detail))

    print(f"\nProcessing complete.")
    print(f"  Successfully processed: {success_count}")
    print(f"  Skipped (already done): {skipped_done}")
    print(f"  Skipped (temp/lock files): {len(skipped_temp)}")
    print(f"  Skipped (unsupported legacy .doc): {len(skipped_unsupported)}")
    print(f"  Failed: {len(failed)}")

    # Write details to log files instead of flooding the console.
    if failed:
        with open(Path(LOG_FOLDER) / "failed_files.log", "w", encoding="utf-8") as f:
            for name, err in failed:
                f.write(f"{name}\t{err}\n")
        print(f"  -> details in {Path(LOG_FOLDER) / 'failed_files.log'}")

    if skipped_unsupported:
        with open(Path(LOG_FOLDER) / "skipped_unsupported_doc.log", "w", encoding="utf-8") as f:
            for name, err in skipped_unsupported:
                f.write(f"{name}\t{err}\n")
        print(f"  -> details in {Path(LOG_FOLDER) / 'skipped_unsupported_doc.log'}")


if __name__ == "__main__":
    main()