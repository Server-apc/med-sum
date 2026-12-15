"""
Baselines on the TALE test split (cleaned inputs, same reports for every system).

  B0  medgemma_v2_old   : MedGemma-4B summaries already in the old CSV (truncated inputs, no term rule)
  B1  medgemma_tale     : MedGemma-4B (Ollama) prompted with the TALE style guide (zero-shot)
  B2  biobart_old       : the previous full fine-tune (biobart-medsum_v2/final)

  python scripts/run_baselines.py --systems medgemma_tale biobart_old medgemma_v2_old
"""

import argparse
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

TALE_PROMPT = """You explain radiology reports to patients in India who have no medical training.
Write ONE paragraph of 8-10 short sentences (110-190 words) in simple English, second person ("your lungs").
Rules:
- Keep each important medical term from the report exactly as written, and put its everyday meaning in round brackets right after it the first time, e.g. "consolidation (parts of the lung filled with fluid or infection instead of air)".
- Start with which scan was done, then the main result, then each abnormal finding with side, size and scores, then the important normal findings, then any advice in the report.
- Never add diagnoses, causes, treatments or numbers not in the report. Keep negations ("no bleeding") and uncertainty ("suggests", "may be").
- End with exactly: Please discuss these results with your doctor, who can explain what they mean for you.

Report:
{source}

Explanation:"""


def load_test():
    R = [json.loads(l) for l in open(ROOT / "data/reports_split.jsonl")]
    return [r for r in R if r["split"] == "test"]


def run_medgemma(test, model="medgemma:4b"):
    out = []
    for i, r in enumerate(test):
        t0 = time.time()
        resp = requests.post("http://localhost:11434/api/generate", json={
            "model": model, "prompt": TALE_PROMPT.format(source=r["source"]), "stream": False,
            "options": {"temperature": 0.2, "num_predict": 400, "num_ctx": 4096}}, timeout=600).json()
        out.append({"uid": r["uid"], "prediction": resp["response"].strip(), "seconds": time.time() - t0})
        if i % 20 == 0:
            print(f"medgemma {i}/{len(test)} {out[-1]['seconds']:.1f}s", flush=True)
    return out


def run_biobart_old(test, path=ROOT.parent / "biobart-medsum_v2/final"):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSeq2SeqLM.from_pretrained(path).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    out = []
    for r in test:
        # the old model's own input format (train_v2.build_input), on cleaned text
        parts = [f"[MODALITY] {r['modality']}", f"[BODY_PART] {r['body_part']}",
                 f"[OBSERVATION] {r['findings']}", f"[CONCLUSION] {r['impression']}"]
        text = "summarize for patient: " + " ".join(p for p in parts if p.split("] ", 1)[1])
        t0 = time.time()
        enc = tok(text, return_tensors="pt", truncation=True, max_length=768).to(dev)
        with torch.no_grad():
            ids = model.generate(**enc, max_length=160, num_beams=4, early_stopping=True)
        out.append({"uid": r["uid"], "prediction": tok.decode(ids[0], skip_special_tokens=True),
                    "seconds": time.time() - t0})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["medgemma_v2_old", "biobart_old", "medgemma_tale"])
    a = ap.parse_args()
    test = load_test()
    OUT.mkdir(exist_ok=True)
    for s in a.systems:
        if s == "medgemma_v2_old":
            preds = [{"uid": r["uid"], "prediction": r["old_medgemma_summary"], "seconds": None} for r in test]
        elif s == "medgemma_tale":
            preds = run_medgemma(test)
        elif s == "biobart_old":
            preds = run_biobart_old(test)
        with open(OUT / f"test_{s}.jsonl", "w") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print("wrote", s, len(preds))


if __name__ == "__main__":
    main()
