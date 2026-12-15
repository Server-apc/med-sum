"""
Laptop-class benchmark: same N test reports, 4 CPU threads, no GPU, no network.

  TALE int8 / TALE fp32 : BioBART-LoRA + guards (tale.pipeline)
  MedGemma-4B Q4 (CPU)  : Ollama with num_gpu=0, num_thread=4, TALE prompt

Writes outputs/test_<system>.jsonl (subset) and results/laptop_benchmark.json
(seconds/report, peak RSS for TALE). Run when the machine is otherwise idle.

  CUDA_VISIBLE_DEVICES="" python scripts/laptop_benchmark.py --n 20 --threads 4
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_baselines import TALE_PROMPT  # noqa: E402
from tale.pipeline import TalePipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip_medgemma", action="store_true")
    ap.add_argument("--variants", nargs="+", default=["int8", "fp32"])
    a = ap.parse_args()

    refs = {json.loads(l)["uid"] for l in open(ROOT / "gold/references.jsonl") if json.loads(l)["split"] == "test"}
    test = [json.loads(l) for l in open(ROOT / "data/reports_split.jsonl")]
    test = [r for r in test if r["split"] == "test" and r["uid"] in refs][:a.n]
    out_p = ROOT / "results/laptop_benchmark.json"
    res = json.load(open(out_p)) if out_p.exists() else {}

    for name, int8 in [(f"tale_cpu_{v}", v == "int8") for v in a.variants]:
        t0 = time.time()
        p = TalePipeline(ROOT / "models/offline/tale-biobart", lexicon_path=ROOT / "models/offline/tale_lexicon.json",
                         device="cpu", int8=int8, threads=a.threads)
        load = time.time() - t0
        rows = []
        for r in test:
            s = time.time()
            text, audit = p.guard(r["source"], p.generate(r["source"]))
            rows.append({"uid": r["uid"], "prediction": text, "audit": audit, "seconds": time.time() - s})
        with open(ROOT / f"outputs/test_{name}.jsonl", "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in rows)
        res[name] = {"load_s": load, "sec_per_report": sum(x["seconds"] for x in rows) / len(rows),
                     "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
        print(name, res[name], flush=True)
        del p

    if not a.skip_medgemma:
        rows = []
        for r in test:
            s = time.time()
            out = requests.post("http://localhost:11434/api/generate", json={
                "model": "medgemma:4b", "prompt": TALE_PROMPT.format(source=r["source"]), "stream": False,
                "options": {"temperature": 0.2, "num_predict": 400, "num_ctx": 4096,
                            "num_gpu": 0, "num_thread": a.threads}}, timeout=1800).json()
            rows.append({"uid": r["uid"], "prediction": out["response"].strip(), "seconds": time.time() - s})
        with open(ROOT / "outputs/test_medgemma_cpu.jsonl", "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in rows)
        res["medgemma_cpu"] = {"sec_per_report": sum(x["seconds"] for x in rows) / len(rows),
                               "model_file_gb": 3.3}
        print("medgemma_cpu", res["medgemma_cpu"], flush=True)

    res["_config"] = {"n": len(test), "threads": a.threads}
    json.dump(res, open(out_p, "w"), indent=1)


if __name__ == "__main__":
    main()
