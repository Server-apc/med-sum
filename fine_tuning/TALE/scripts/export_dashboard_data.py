"""Export result files as small CSV/JSON datasets for the TALE results dashboard -> results/dashboard/"""

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/dashboard"
OUT.mkdir(parents=True, exist_ok=True)

LABELS = {
    "tale_full": "TALE (BioBART-LoRA + guards)", "tale_raw": "BioBART-LoRA, no guards",
    "medgemma_tale": "MedGemma-4B (TALE prompt)", "medgemma_tale+guard": "MedGemma-4B + TALE guards",
    "biobart_old": "BioBART full FT (old)", "medgemma_v2_old": "MedGemma-4B (old summaries)",
    "tale_plain_full": "BioBART-LoRA, no term hints",
}
PARAMS = {"tale_full": 0.46, "tale_raw": 0.46, "medgemma_tale": 4.3, "medgemma_tale+guard": 4.3,
          "biobart_old": 0.41, "medgemma_v2_old": 4.3, "tale_plain_full": 0.46}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def write(name, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows))


def r4(x):
    return None if x is None else round(float(x), 4)


def main():
    S = json.load(open(ROOT / "results/eval_test_summary.json"))
    rows = []
    for s in LABELS:
        if s not in S:
            continue
        v = S[s]
        row = {"system": s, "label": LABELS[s], "params_b": PARAMS[s], "n": v["n"]}
        for k in ["tale_score", "tpr", "tar", "nli_sup", "rougeL", "rouge2", "bertscore", "neg_err", "num_hall",
                  "fkgl", "words", "seconds"]:
            row[k] = r4(v.get(k))
            if k in ("tale_score", "tpr", "tar", "rougeL", "neg_err"):
                lo, hi = v.get(k + "_ci", (None, None))
                row[k + "_lo"], row[k + "_hi"] = r4(lo), r4(hi)
        row["gloss_sim"] = r4(v.get("gloss_sim"))
        rows.append(row)
    write("systems.csv", rows)

    g_rows = []
    for s in ["tale_full", "medgemma_tale+guard"]:
        recs = jl(ROOT / f"outputs/test_{s}.jsonl")
        c = Counter()
        for r in recs:
            for k, v in (r.get("audit") or {}).items():
                c[k] += len(v)
        for g, lab in [("bracket_repair", "G0 broken bracket"), ("repetition", "G1 repetition"),
                       ("filler", "G8 filler sentence"), ("number", "G2 number"), ("negation", "G3 negation"),
                       ("unsupported", "G4 unsupported finding"), ("laterality", "G5 laterality"),
                       ("gloss_inserted", "G6 gloss inserted"), ("gloss_deduplicated", "G6 gloss de-duplicated")]:
            g_rows.append({"system": s, "label": LABELS[s], "guard": lab, "per_report": round(c[g] / len(recs), 4)})
    write("guards.csv", g_rows)

    refs = {r["uid"]: r for r in jl(ROOT / "gold/references.jsonl") if r["split"] == "test"}
    freq = Counter(t["term"].lower() for r in refs.values() for t in r["terms"])
    terms = [t for t, _ in freq.most_common(40) if not re.search(r"\d", t) and t != "ct scan"][:15]
    t_rows = []
    for s in ["tale_full", "medgemma_tale", "medgemma_tale+guard", "biobart_old"]:
        preds = {r["uid"]: (r["prediction"] or "").lower() for r in jl(ROOT / f"outputs/test_{s}.jsonl")}
        for t in terms:
            us = [u for u, r in refs.items() if any(x["term"].lower() == t for x in r["terms"]) and u in preds]
            rate = sum(bool(re.search(re.escape(t) + r"\s*\(", preds[u])) for u in us) / len(us)
            t_rows.append({"term": t, "system": s, "label": LABELS[s], "n_reports": len(us), "anchor_rate": round(rate, 4)})
    write("terms.csv", t_rows)

    L = json.load(open(ROOT / "results/laptop_benchmark.json"))
    LS = json.load(open(ROOT / "results/eval_laptop_summary.json"))
    names = {"tale_cpu_int8": "TALE int8", "tale_cpu_fp32": "TALE fp32", "medgemma_cpu": "MedGemma-4B Q4"}
    write("laptop.csv", [{"variant": k, "label": lab, "threads": L["_config"]["threads"], "n": L["_config"]["n"],
                          "sec_per_report": r4(L[k]["sec_per_report"]), "tale_score": r4(LS[k]["tale_score"]),
                          "tar": r4(LS[k]["tar"]), "tpr": r4(LS[k]["tpr"])}
                         for k, lab in names.items() if k in L and k in LS])

    t_rows = []
    for f in sorted((ROOT / "results").glob("translation_reference_*_summary.json")):
        backend = f.stem.replace("translation_reference_", "").replace("_summary", "")
        name = {"nllb": "NLLB-200 600M", "indictrans2": "IndicTrans2 200M"}.get(backend, backend)
        for k, v in json.load(open(f)).items():
            t_rows.append({"backend": name, "language": k.split("/")[0].title(),
                           "mode": "Term-protected" if k.endswith("tpt") else "Naive",
                           **{m: r4(v.get(m)) for m in ["term_retention", "reattached", "number_fidelity",
                                                         "bt_chrf", "seconds"]}})
    write("translation.csv", t_rows)

    H = json.load(open(ROOT / "models/lora_lag/train_summary.json"))["log_history"]
    tr = [{"epoch": round(h["epoch"], 3), "split": "train", "loss": r4(h["loss"])} for h in H if "loss" in h]
    ev = [{"epoch": round(h["epoch"], 3), "split": "validation", "loss": r4(h["eval_loss"])} for h in H if "eval_loss" in h]
    write("training.csv", tr + ev)

    import pandas as pd
    old = pd.read_csv(ROOT.parent / "gemma_output/target_summary_v2.csv")
    split = Counter(r["split"] for r in jl(ROOT / "data/reports_split.jsonl"))
    write("corpus.csv", [
        {"stage": "OCR report rows", "count": len(old)},
        {"stage": "Patient reports", "count": len(old) - 2},
        {"stage": "Unique after cleaning", "count": sum(split.values())},
        {"stage": "Train", "count": split["train"]}, {"stage": "Validation", "count": split["val"]},
        {"stage": "Test", "count": split["test"]},
        {"stage": "References written", "count": len(jl(ROOT / "gold/references.jsonl"))},
        {"stage": "Old conclusions cut at 255 chars", "count": int((old["conclusion"].fillna("").str.len() == 255).sum())},
    ])

    # one worked example: a test report with an abnormal impression
    reps = {r["uid"]: r for r in jl(ROOT / "data/reports_split.jsonl")}
    outs = {s: {r["uid"]: r for r in jl(ROOT / f"outputs/test_{s}.jsonl")} for s in ["tale_full", "medgemma_tale"]}
    uid = next(u for u, r in refs.items() if reps[u]["facts"]["ct_severity"] and u in outs["tale_full"])
    ex = [{"role": "report", "text": reps[uid]["impression"]},
          {"role": "reference", "text": refs[uid]["explanation"]},
          {"role": "tale_full", "text": outs["tale_full"][uid]["prediction"]},
          {"role": "medgemma_tale", "text": outs["medgemma_tale"][uid]["prediction"]}]
    tr_file = max((ROOT / "outputs").glob("translation_reference_*.jsonl"), key=lambda p: "indictrans2" in p.name)
    tr_rows = [r for r in jl(tr_file) if r["uid"] == uid and r["mode"] == "tpt"]
    ex += [{"role": f"reference_{r['lang']}", "text": r["translation"]} for r in tr_rows]
    json.dump(ex, open(OUT / "example.json", "w"), ensure_ascii=False, indent=1)
    print("example.json", uid, len(ex))


if __name__ == "__main__":
    main()
