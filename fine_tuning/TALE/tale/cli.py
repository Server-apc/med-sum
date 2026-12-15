"""
Offline, CPU-only patient explanation of one report (laptop use).

  python -m tale.cli path/to/report.md --langs hindi marathi [--threads 4] [--fast] [--json out.json]

Uses models/offline/ (built by scripts/export_offline.py); no network access is made.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from tale.pipeline import TalePipeline  # noqa: E402

OFFLINE = Path(__file__).resolve().parents[1] / "models/offline"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--langs", nargs="*", default=["hindi"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mt", choices=["indictrans2", "nllb"], help="translation model (default: IndicTrans2 if bundled)")
    ap.add_argument("--fast", action="store_true", help="int8 fast mode: ~2x faster, lower quality")
    ap.add_argument("--json")
    a = ap.parse_args()

    t0 = time.time()
    p = TalePipeline(OFFLINE / "tale-biobart", lexicon_path=OFFLINE / "tale_lexicon.json",
                     device="cpu", int8=a.fast, threads=a.threads, mt_backend=a.mt)
    t1 = time.time()
    out = p.explain(Path(a.report).read_text(errors="replace"), langs=a.langs)
    t2 = time.time()
    print("\n=== Explanation (English) ===\n" + out["explanation"])
    for lang in a.langs:
        print(f"\n=== {lang.title()} ===\n" + out[lang])
    if out["audit"]:
        print("\n[guards]", {k: len(v) for k, v in out["audit"].items()})
    print(f"\n[load {t1 - t0:.1f}s | explain+translate {t2 - t1:.1f}s | {a.threads} CPU threads | "
          f"{'int8' if a.fast else 'fp32'}]")
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
