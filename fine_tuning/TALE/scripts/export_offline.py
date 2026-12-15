"""
Build a self-contained offline bundle for a laptop (no internet, no HF cache, CPU only):

  models/offline/
    tale-biobart/          merged BioBART-LoRA explainer   (~1.8 GB fp32, int8 at load ~0.5 GB RAM)
    nllb-200-distilled-600M/  translator                    (~2.4 GB fp32, int8 at load ~0.8 GB RAM)
    tale_lexicon.json

  python scripts/export_offline.py            # run once on a machine with the models cached
  copy models/offline + the tale/ package to the laptop, then:
  python -m tale.cli report.md --langs hindi marathi
"""

import os
import shutil
from pathlib import Path

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models/offline"
NLLB = "facebook/nllb-200-distilled-600M"
NLLB_CACHE = os.getenv("HF_HUB_CACHE")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src = ROOT / "models/lora_lag/merged"
    dst = OUT / "tale-biobart"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    tok = AutoTokenizer.from_pretrained(NLLB, cache_dir=NLLB_CACHE)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB, cache_dir=NLLB_CACHE)
    tok.save_pretrained(OUT / "nllb-200-distilled-600M")
    model.save_pretrained(OUT / "nllb-200-distilled-600M")
    # IndicTrans2 (gated: accept the licence at huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M)
    try:
        it = "ai4bharat/indictrans2-en-indic-dist-200M"
        AutoTokenizer.from_pretrained(it, trust_remote_code=True, cache_dir=NLLB_CACHE).save_pretrained(
            OUT / "indictrans2-en-indic-dist-200M")
        AutoModelForSeq2SeqLM.from_pretrained(it, trust_remote_code=True, cache_dir=NLLB_CACHE).save_pretrained(
            OUT / "indictrans2-en-indic-dist-200M")
        print("bundled IndicTrans2")
    except Exception as e:  # noqa: BLE001
        print("IndicTrans2 not bundled:", type(e).__name__, str(e)[:120])
    shutil.copy(ROOT / "lexicon/tale_lexicon.json", OUT / "tale_lexicon.json")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e9
    print(f"offline bundle at {OUT} ({size:.1f} GB)")


if __name__ == "__main__":
    main()
