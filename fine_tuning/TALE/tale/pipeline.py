"""
End-to-end TALE pipeline (CPU-deployable):

  raw OCR report -> preprocess (clean, de-identify, parse) -> lexicon term hints
  -> BioBART-LoRA (merged, optional int8) -> TALE guards -> term-protected translation

Library use:
    p = TalePipeline("models/lora_lag/merged")
    out = p.explain(raw_markdown_text, langs=["hindi", "marathi"])

Batch use (writes outputs/test_<name>.jsonl for tale.evaluate):
    python -m tale.pipeline --model models/lora_lag/merged --name tale --device cpu --int8
    python -m tale.pipeline --guard_only medgemma_tale     # guards applied to another system's outputs
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")      # never touch the network at inference time

import torch  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from tale.lexicon import Lexicon
from tale.modeling import build_input
from tale.postprocess import TaleGuard
from tale.preprocess import fact_frame, model_input, parse_report

ROOT = Path(__file__).resolve().parents[1]

GEN_KW = dict(num_beams=4, no_repeat_ngram_size=4, length_penalty=1.1, max_new_tokens=320,
              min_new_tokens=90, early_stopping=True, repetition_penalty=1.1)


class TalePipeline:
    def __init__(self, model_dir, lexicon_path=ROOT / "lexicon/tale_lexicon.json", device="cpu",
                 int8=False, hints=True, threads=None, mt_backend=None):
        if threads:
            torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).eval()
        if int8 and device == "cpu":
            # fast mode: ~2x faster on CPU, lower quality (see results/laptop_benchmark.json)
            self.model = torch.quantization.quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8)
        self.model.to(device)
        self.device, self.int8, self.threads = device, int8, threads or torch.get_num_threads()
        self.lex = Lexicon.load(lexicon_path)
        self.hints = hints
        self.guard = TaleGuard(self.lex)
        self._mt = None
        # translation model: IndicTrans2 when bundled offline, else NLLB-200
        self.mt_backend = mt_backend or ("indictrans2" if (ROOT / "models/offline/indictrans2-en-indic-dist-200M").exists()
                                         else "nllb")

    def generate(self, source):
        text = build_input(source, self.tok, self.lex if self.hints else None)
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        with torch.no_grad():
            ids = self.model.generate(**enc, **GEN_KW)
        return self.tok.decode(ids[0], skip_special_tokens=True)

    def translator(self):
        if self._mt is None:
            from tale.translate import TermProtectedTranslator
            self._mt = TermProtectedTranslator(lexicon_terms=self.lex.entries, device=self.device,
                                               int8=self.int8, threads=self.threads, backend=self.mt_backend)
        return self._mt

    def explain(self, raw_report, langs=()):
        rep = parse_report(raw_report)
        rep.setdefault("modality", "")
        rep.setdefault("body_part", "")
        source = model_input(rep)
        raw = self.generate(source)
        final, audit = self.guard(source, raw)
        out = {"source": source, "facts": fact_frame(rep), "raw": raw, "explanation": final, "audit": audit}
        for lang in langs:
            out[lang] = self.translator().translate(final, lang)["text"]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--name", default="tale")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--no_hints", action="store_true")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--split", default="test")
    ap.add_argument("--guard_only", help="apply TALE guards to outputs/test_<system>.jsonl")
    a = ap.parse_args()

    reports = [json.loads(l) for l in open(ROOT / "data/reports_split.jsonl")]
    test = [r for r in reports if r["split"] == a.split]

    if a.guard_only:
        guard = TaleGuard(Lexicon.load(ROOT / "lexicon/tale_lexicon.json"))
        src = {r["uid"]: r["source"] for r in test}
        rows = [json.loads(l) for l in open(ROOT / f"outputs/{a.split}_{a.guard_only}.jsonl")]
        with open(ROOT / f"outputs/{a.split}_{a.guard_only}+guard.jsonl", "w") as f:
            for r in rows:
                t0 = time.time()
                text, audit = guard(src[r["uid"]], r["prediction"] or "")
                f.write(json.dumps({"uid": r["uid"], "prediction": text, "audit": audit,
                                    "seconds": (r.get("seconds") or 0) + time.time() - t0}) + "\n")
        print("guarded", a.guard_only, len(rows))
        return

    p = TalePipeline(a.model, device=a.device, int8=a.int8, hints=not a.no_hints, threads=a.threads)
    f_raw = open(ROOT / f"outputs/{a.split}_{a.name}_raw.jsonl", "w")
    f_full = open(ROOT / f"outputs/{a.split}_{a.name}_full.jsonl", "w")
    for i, r in enumerate(test):
        t0 = time.time()
        raw = p.generate(r["source"])
        t1 = time.time()
        final, audit = p.guard(r["source"], raw)
        t2 = time.time()
        f_raw.write(json.dumps({"uid": r["uid"], "prediction": raw, "seconds": t1 - t0}) + "\n")
        f_full.write(json.dumps({"uid": r["uid"], "prediction": final, "audit": audit, "seconds": t2 - t0}) + "\n")
        if i % 20 == 0:
            print(f"{i}/{len(test)} {t2 - t0:.1f}s", flush=True)
    f_raw.close(); f_full.close()


if __name__ == "__main__":
    main()
