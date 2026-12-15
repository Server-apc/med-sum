"""
TALE evaluation suite. Every system is scored on the same test reports against the
Claude-authored references (independent of every system, incl. MedGemma).

Metric families
  overlap      ROUGE-1/2/L, BERTScore-F1 (roberta-large)
  anchoring    TPR   term preservation recall  = ref terms kept verbatim in the output
               TAR   term anchoring rate       = kept terms that carry a bracket gloss
               GSim  gloss similarity          = BERTScore of output gloss vs reference gloss
  faithful     NLI-Sup / NLI-Con  claim-level entailment / contradiction vs the SOURCE report
               (PubMedBERT-MNLI-MedNLI, best-evidence over source windows)
               NumHall  outputs containing a number absent from the report
               NegErr   outputs asserting a finding the report negates
  readability  FKGL of the plain layer (brackets removed), words, sentences
  cost         seconds / report (device noted per system)
  composite    TALE-Score = mean(TPR, TAR, NLI-Sup, 1-NegErr, 1-NumHall, ROUGE-L, readability band)

  python -m tale.evaluate --systems medgemma_v2_old biobart_old medgemma_tale tale_raw tale_full
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
HF_HOME_DEFAULT = str(Path.home() / ".cache/huggingface")

from tale.clinical import DOCTOR_SENTENCE, numbers, sentences, strip_brackets  # noqa: E402
from tale.lexicon import Lexicon  # noqa: E402
from tale.postprocess import FREE_NUMBERS, TaleGuard  # noqa: E402


def load(path):
    return {json.loads(l)["uid"]: json.loads(l) for l in open(path) if l.strip()}


# ------------------------------------------------------------------ anchoring
def anchoring(pred, ref_terms):
    low = pred.lower()
    kept = [t for t in ref_terms if t["term"].lower() in low]
    anchored = [t for t in kept if re.search(re.escape(t["term"].lower()) + r"\s*\(", low)]
    return (len(kept) / len(ref_terms) if ref_terms else np.nan,
            len(anchored) / len(kept) if kept else 0.0, kept, anchored)


def out_gloss(pred, term):
    m = re.search(re.escape(term) + r"\s*\(([^()]*)\)", pred, re.I)
    return m.group(1) if m else None


# ------------------------------------------------------------------ NLI
class NLI:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        name = "pritamdeka/PubMedBERT-MNLI-MedNLI"
        kw = {"cache_dir": HF_HOME_DEFAULT + "/hub"}
        self.tok = AutoTokenizer.from_pretrained(name, **kw)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, **kw).eval().to(device)
        self.torch, self.device = torch, device

    def scores(self, premises, hyp):
        enc = self.tok(premises, [hyp] * len(premises), truncation=True, max_length=320,
                       padding=True, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            p = self.model(**enc).logits.softmax(-1).cpu().numpy()
        return p  # cols: contradiction, entailment, neutral

    def claim_labels(self, source, pred):
        src = [s for s in re.split(r"(?<=[.;])\s+|\[(?:FINDINGS|IMPRESSION|EXAM)\]", source) if len(s.split()) > 2]
        windows = [" ".join(src[i:i + 3]) for i in range(0, max(1, len(src)), 2)] or [source]
        imp = source.split("[IMPRESSION]", 1)[-1]
        windows.append(imp[:1500])
        out = []
        for c in sentences(strip_brackets(pred.replace(DOCTOR_SENTENCE, ""))):
            if len(c.split()) < 4:
                continue
            p = self.scores(windows, c)
            ent, con = p[:, 1].max(), p[:, 0][p[:, 1].argmax()]
            out.append("sup" if ent >= 0.5 else ("con" if p[:, 0].max() >= 0.8 and ent < 0.2 else "neu"))
        return out


# ------------------------------------------------------------------ bootstrap
def boot_ci(x, n=2000, seed=0):
    x = np.asarray([v for v in x if not np.isnan(v)])
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired_p(a, b, n=5000, seed=0):
    """one-sided paired bootstrap p-value that mean(a) <= mean(b)"""
    d = np.asarray(a) - np.asarray(b)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    m = rng.choice(d, (n, len(d))).mean(1)
    return float((m <= 0).mean())


def fk_band(g):
    """1.0 inside the target grade 6-9 band, decaying linearly outside it."""
    return 1.0 if 6 <= g <= 9 else max(0.0, 1 - min(abs(g - 6), abs(g - 9)) / 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--baseline", default="medgemma_tale")
    ap.add_argument("--no_bertscore", action="store_true")
    ap.add_argument("--tag", default=None, help="output name (default: the split)")
    a = ap.parse_args()

    import textstat
    import torch
    from rouge_score import rouge_scorer
    device = "cuda" if torch.cuda.is_available() else "cpu"

    reports = load(ROOT / "data/reports_split.jsonl")
    refs = {u: r for u, r in load(ROOT / "gold/references.jsonl").items() if r["split"] == a.split}
    lex = Lexicon.load(ROOT / "lexicon/tale_lexicon.json")
    guard = TaleGuard(lex)
    nli = NLI(device)
    rs = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    if not a.no_bertscore:
        from bert_score import BERTScorer
        os.environ["HF_HOME"] = HF_HOME_DEFAULT
        bs = BERTScorer(model_type="roberta-large", lang="en", rescale_with_baseline=False, device=device)

    per_row, summary = {}, {}
    for sysname in a.systems:
        preds = load(ROOT / f"outputs/{a.split}_{sysname}.jsonl")
        uids = [u for u in refs if u in preds]
        rows = []
        for u in uids:
            src, ref, pred = reports[u]["source"], refs[u], preds[u]["prediction"] or ""
            r = rs.score(ref["explanation"], pred)
            tpr, tar, kept, anchored = anchoring(pred, ref["terms"])
            claims = nli.claim_labels(src, pred)
            plain = strip_brackets(pred)
            asserted = [t for s in sentences(pred) for t in guard._terms_asserted(s)]
            neg_err = any(t in src.lower() and guard._src_negated(t, src) for t in asserted)
            rows.append({
                "uid": u, "rouge1": r["rouge1"].fmeasure, "rouge2": r["rouge2"].fmeasure,
                "rougeL": r["rougeL"].fmeasure, "tpr": tpr, "tar": tar,
                "n_anchored": len(re.findall(r"\([^()]{3,}\)", pred)),
                "nli_sup": claims.count("sup") / len(claims) if claims else 0.0,
                "nli_con": claims.count("con") / len(claims) if claims else 0.0,
                "num_hall": float(bool(numbers(plain) - numbers(src) - FREE_NUMBERS)),
                "neg_err": float(neg_err),
                "fkgl": textstat.flesch_kincaid_grade(plain) if plain.strip() else np.nan,
                "words": len(pred.split()), "sentences": len(sentences(pred)),
                "seconds": preds[u].get("seconds") or np.nan,
                "_glosses": [(t["meaning"], out_gloss(pred, t["term"])) for t in anchored],
                "_pred": pred, "_ref": ref["explanation"],
            })
        if not a.no_bertscore:
            P, R, F = bs.score([x["_pred"] for x in rows], [x["_ref"] for x in rows], batch_size=16)
            for x, f in zip(rows, F.tolist()):
                x["bertscore"] = f
            pairs = [(g_ref, g_out) for x in rows for g_ref, g_out in x["_glosses"] if g_out]
            gsim = bs.score([p[1] for p in pairs], [p[0] for p in pairs])[2].mean().item() if pairs else np.nan
        else:
            gsim = np.nan
        for x in rows:
            x["tale_score"] = np.nanmean([x["tpr"], x["tar"], x["nli_sup"], 1 - x["neg_err"],
                                          1 - x["num_hall"], x["rougeL"], fk_band(x["fkgl"])])
        per_row[sysname] = rows
        keys = ["rouge1", "rouge2", "rougeL", "bertscore", "tpr", "tar", "n_anchored", "nli_sup", "nli_con",
                "num_hall", "neg_err", "fkgl", "words", "sentences", "seconds", "tale_score"]
        summary[sysname] = {"n": len(rows), "gloss_sim": gsim}
        for k in keys:
            vals = [x.get(k, np.nan) for x in rows]
            summary[sysname][k] = float(np.nanmean(vals)) if not all(np.isnan(v) for v in vals) else None
            summary[sysname][k + "_ci"] = boot_ci(vals)
        print(f"{sysname:18s} n={len(rows)} R-L={summary[sysname]['rougeL']:.3f} TPR={summary[sysname]['tpr']:.3f} "
              f"TAR={summary[sysname]['tar']:.3f} NLI-sup={summary[sysname]['nli_sup']:.3f} "
              f"NegErr={summary[sysname]['neg_err']:.3f} NumHall={summary[sysname]['num_hall']:.3f} "
              f"FKGL={summary[sysname]['fkgl']:.1f} TALE={summary[sysname]['tale_score']:.3f}", flush=True)

    # paired significance vs baseline on shared uids
    if a.baseline in per_row:
        base = {x["uid"]: x for x in per_row[a.baseline]}
        for s, rows in per_row.items():
            if s == a.baseline:
                continue
            sig = {}
            for k in ["rougeL", "tpr", "tar", "nli_sup", "tale_score", "bertscore"]:
                pairs = [(x.get(k, np.nan), base[x["uid"]].get(k, np.nan)) for x in rows if x["uid"] in base]
                if pairs:
                    sig[k] = paired_p([p[0] for p in pairs], [p[1] for p in pairs])
            summary[s][f"p_vs_{a.baseline}"] = sig

    out, tag = ROOT / "results", a.tag or a.split
    json.dump(summary, open(out / f"eval_{tag}_summary.json", "w"), indent=1)
    with open(out / f"eval_{tag}_per_row.jsonl", "w") as f:
        for s, rows in per_row.items():
            for x in rows:
                f.write(json.dumps({"system": s, **{k: v for k, v in x.items() if not k.startswith("_")}}) + "\n")
    print("saved results/eval_%s_summary.json" % tag)


if __name__ == "__main__":
    main()
