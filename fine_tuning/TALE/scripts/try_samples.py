"""
Try TALE on a few reports, end to end and offline: raw report -> explanation -> translations.

  # 5 random test reports (they have references, so you can compare)
  python scripts/try_samples.py --n 5 --langs hindi marathi

  # your own report files (markdown / text from the OCR step)
  python scripts/try_samples.py --files ../../results/markdown/AKEELA_BANO.md other.md

Writes a readable side-by-side file to results/samples.md (and prints it).
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from tale.pipeline import TalePipeline  # noqa: E402

OFFLINE = ROOT / "models/offline"
SRC_DIR = ROOT.parents[1] / "results/markdown"
META = ROOT.parent / "gemma_output/target_summary_v2.csv"


def pick_test_files(n, seed):
    reports = [json.loads(l) for l in open(ROOT / "data/reports_split.jsonl")]
    refs = {json.loads(l)["uid"]: json.loads(l) for l in open(ROOT / "gold/references.jsonl")}
    test = [r for r in reports if r["split"] == "test" and r["uid"] in refs]
    random.Random(seed).shuffle(test)
    files = pd.read_csv(META).set_index("sample_id")["source_file"]
    return [(SRC_DIR / files.loc[r["sample_ids"][0]], refs[r["uid"]]["explanation"]) for r in test[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--files", nargs="*")
    ap.add_argument("--langs", nargs="*", default=["hindi"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mt", choices=["indictrans2", "nllb"], help="translation model (default: IndicTrans2 if bundled)")
    ap.add_argument("--fast", action="store_true", help="int8: ~3x faster, lower quality")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "results/samples.md"))
    a = ap.parse_args()

    items = [(Path(f), None) for f in a.files] if a.files else pick_test_files(a.n, a.seed)
    t0 = time.time()
    p = TalePipeline(OFFLINE / "tale-biobart", lexicon_path=OFFLINE / "tale_lexicon.json",
                     device="cpu", int8=a.fast, threads=a.threads, mt_backend=a.mt)
    print(f"models loaded in {time.time() - t0:.1f}s ({'int8' if a.fast else 'fp32'}, {a.threads} threads)\n")

    lines = [f"# TALE samples ({'int8' if a.fast else 'fp32'}, {a.threads} CPU threads, offline)\n"]
    for i, (path, ref) in enumerate(items, 1):
        s = time.time()
        out = p.explain(path.read_text(errors="replace"), langs=a.langs)
        sec = time.time() - s
        imp = out["source"].split("[IMPRESSION]", 1)[-1].strip()
        block = [f"## {i}. {path.name}  ({sec:.0f}s)", "", f"**Radiologist's impression:** {imp}", "",
                 f"**TALE explanation:** {out['explanation']}", ""]
        if ref:
            block += [f"**Reference (for comparison):** {ref}", ""]
        for lang in a.langs:
            block += [f"**{lang.title()}:** {out[lang]}", ""]
        if out["audit"]:
            block += [f"_Guards fired: {', '.join(f'{k} x{len(v)}' for k, v in out['audit'].items())}_", ""]
        text = "\n".join(block)
        print(text + "\n" + "-" * 80, flush=True)
        lines.append(text)
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
