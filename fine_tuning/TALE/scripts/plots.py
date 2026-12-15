"""
Thesis figures for TALE (PNG 300 dpi + PDF) -> results/figures/

Every system keeps one colour in every figure (colour follows the entity, never its rank).
Palette: validated categorical reference palette (light mode).

  python scripts/plots.py
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results/figures"
FIG.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

# fixed entity -> slot (never re-assigned by rank or by filtering)
SYSTEMS = {
    "tale_full":            ("TALE (BioBART-LoRA + guards)", SLOTS[0]),
    "medgemma_tale":        ("MedGemma-4B (TALE prompt)",    SLOTS[1]),
    "tale_raw":             ("BioBART-LoRA, no guards",      SLOTS[2]),
    "biobart_old":          ("BioBART full FT (old)",        SLOTS[3]),
    "medgemma_tale+guard":  ("MedGemma-4B + TALE guards",    SLOTS[4]),
    "medgemma_v2_old":      ("MedGemma-4B (old summaries)",  SLOTS[5]),
    "tale_plain_full":      ("BioBART-LoRA, no term hints",  SLOTS[6]),
}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "legend.frameon": False, "font.family": "DejaVu Sans",
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  ", name)


def jl(path):
    return [json.loads(l) for l in open(path) if l.strip()] if Path(path).exists() else []


def present(summary):
    return [s for s in SYSTEMS if s in summary]


# --------------------------------------------------------------------------- 1 data
def fig_data():
    import pandas as pd
    old = pd.read_csv(ROOT.parent / "gemma_output/target_summary_v2.csv")
    new = jl(ROOT / "data/reports_clean.jsonl")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
    stages = [("OCR report rows", len(old)), ("Patient reports\n(articles rejected)", len(old) - 2),
              ("Unique after cleaning", len(new))]
    splits = Counter(r["split"] for r in jl(ROOT / "data/reports_split.jsonl"))
    y = np.arange(len(stages))[::-1]
    ax[0].barh(y, [s[1] for s in stages], color=SLOTS[0], height=0.55)
    for yi, (lab, v) in zip(y, stages):
        ax[0].text(v + 30, yi, f"{v:,}", va="center", color=INK, fontsize=10)
    ax[0].set_yticks(y, [s[0] for s in stages])
    ax[0].set_xlim(0, max(s[1] for s in stages) * 1.18)
    ax[0].grid(axis="y", visible=False)
    ax[0].set_title("Corpus funnel")
    ax[0].text(0, -0.9, f"split  train {splits['train']} / val {splits['val']} / test {splits['test']} "
                        "(grouped by impression)", color=INK2, fontsize=9, transform=ax[0].get_yaxis_transform())

    old_len = old["conclusion"].fillna("").str.len().clip(upper=1200)
    new_len = np.clip([len(r["impression"]) for r in new], 0, 1200)
    bins = np.linspace(0, 1200, 49)
    ax[1].hist(old_len, bins=bins, color=SLOTS[1], alpha=0.85, label="old CSV conclusion")
    ax[1].hist(new_len, bins=bins, histtype="step", linewidth=2, color=SLOTS[0], label="TALE parsed impression")
    ax[1].axvline(255, color=INK2, linestyle="--", linewidth=1)
    ax[1].annotate("hard cut at 255 chars\n(lost CORADS, severity\nscore, advice)", (255, ax[1].get_ylim()[1] * 0.8),
                   xytext=(420, ax[1].get_ylim()[1] * 0.6), color=INK2, fontsize=9,
                   arrowprops=dict(arrowstyle="-", color=MUTED))
    ax[1].set_xlabel("impression length (characters)")
    ax[1].set_ylabel("reports")
    ax[1].set_title("Pre-processing recovers truncated impressions")
    ax[1].legend(loc="upper right")
    save(fig, "01_data_funnel_truncation")


# --------------------------------------------------------------------------- 2 training
def fig_training():
    runs = [(p.parent.name, json.load(open(p))) for p in sorted((ROOT / "models").glob("*/train_summary.json"))]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4))
    names = {"lora_lag": ("tale_full", "LoRA + term hints"), "lora_plain": ("tale_plain_full", "LoRA, no hints")}
    for run, s in runs:
        key, lab = names.get(run, ("tale_full", run))
        c = SYSTEMS[key][1]
        tr = [(h["epoch"], h["loss"]) for h in s["log_history"] if "loss" in h]
        ev = [(h["epoch"], h["eval_loss"]) for h in s["log_history"] if "eval_loss" in h]
        ax.plot(*zip(*tr), color=c, linewidth=1.2, alpha=0.45)
        ax.plot(*zip(*ev), color=c, linewidth=2, marker="o", markersize=6, label=f"{lab} (validation)")
        best = min(ev, key=lambda x: x[1])
        ax.annotate(f"best {best[1]:.3f}", best, xytext=(6, -14), textcoords="offset points", color=INK2, fontsize=9)
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy (label-smoothed)")
    ax.set_title("LoRA fine-tuning of BioBART-v2-large (3.8% trainable)")
    ax.text(0.99, 0.97, "faint line = training loss", transform=ax.transAxes, ha="right", va="top",
            color=MUTED, fontsize=9)
    ax.legend(loc="upper center")
    save(fig, "02_training_curves")


# --------------------------------------------------------------------------- 3 main metrics
METRICS = [("tale_score", "TALE-Score (composite)", True), ("tpr", "Term preservation recall", True),
           ("tar", "Term anchoring rate", True), ("nli_sup", "NLI-supported claims", True),
           ("rougeL", "ROUGE-L vs reference", True), ("bertscore", "BERTScore-F1", True),
           ("neg_err", "Negation errors (lower better)", False), ("num_hall", "Number hallucination (lower better)", False)]


def fig_main(summary):
    systems = present(summary)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), sharey=True)
    for ax, (k, title, _) in zip(axes.flat, METRICS):
        y = np.arange(len(systems))[::-1]
        for yi, s in zip(y, systems):
            v = summary[s].get(k)
            if v is None:
                continue
            lo, hi = summary[s].get(k + "_ci", (v, v))
            ax.plot([lo, hi], [yi, yi], color=SYSTEMS[s][1], linewidth=2.2, solid_capstyle="round")
            ax.plot(v, yi, "o", color=SYSTEMS[s][1], markersize=8, markeredgecolor=SURF, markeredgewidth=2)
            ax.text(hi, yi + 0.28, f"{v:.2f}", color=INK2, fontsize=8, ha="right")
        ax.set_title(title, fontsize=10.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        if k in ("neg_err", "num_hall"):
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_yticks(y, [SYSTEMS[s][0] for s in systems])
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(systems) - 0.3)
    fig.suptitle("Test set (Claude-authored references, n=%d): mean and 95%% bootstrap CI"
                 % summary[systems[0]]["n"], x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout()
    save(fig, "03_main_metrics_ci")


# --------------------------------------------------------------------------- 4 radar
def fig_radar(summary):
    keys = [("tpr", "Term\npreservation"), ("tar", "Term\nanchoring"), ("nli_sup", "Faithfulness\n(NLI)"),
            ("neg_err", "Negation\nsafety"), ("num_hall", "Number\nsafety"), ("rougeL", "Content\noverlap"),
            ("fkgl", "Readability\n(grade 6-9)"), ("seconds", "Speed")]
    systems = [s for s in ["tale_full", "medgemma_tale", "biobart_old"] if s in summary]   # <=3 for all-pairs CVD
    secs = [summary[s]["seconds"] for s in summary if summary[s].get("seconds")]
    ang = np.linspace(0, 2 * np.pi, len(keys), endpoint=False).tolist()
    fig = plt.figure(figsize=(6.6, 6.6))
    ax = fig.add_subplot(projection="polar")

    def val(s, k):
        v = summary[s].get(k)
        if v is None:
            return 0.0
        if k in ("neg_err", "num_hall"):
            return 1 - v
        if k == "fkgl":
            return 1.0 if 6 <= v <= 9 else max(0.0, 1 - min(abs(v - 6), abs(v - 9)) / 6)
        if k == "seconds":
            return float(np.log(max(secs) / v) / np.log(max(secs) / min(secs))) if len(secs) > 1 else 1.0
        return v
    for s in systems:
        v = [val(s, k) for k, _ in keys]
        ax.plot(ang + ang[:1], v + v[:1], color=SYSTEMS[s][1], linewidth=2, label=SYSTEMS[s][0])
        ax.fill(ang + ang[:1], v + v[:1], color=SYSTEMS[s][1], alpha=0.10)
    ax.set_xticks(ang, [l for _, l in keys], fontsize=9, color=INK2)
    ax.tick_params(axis="x", pad=14)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["", "0.5", "", "1.0"], color=MUTED, fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.spines["polar"].set_color(GRID)
    ax.set_title("Capability profile (1 = best)", pad=24)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=1)
    save(fig, "04_capability_radar")


# --------------------------------------------------------------------------- 5 cost/quality
def fig_frontier(summary, meta):
    systems = [s for s in present(summary) if summary[s].get("seconds")]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for s in systems:
        x, y = summary[s]["seconds"], summary[s]["tale_score"]
        size = 60 + 40 * np.sqrt(meta.get(s, {}).get("params_b", 0.4))
        ax.scatter(x, y, s=size * 3, color=SYSTEMS[s][1], edgecolor=SURF, linewidth=2, zorder=3)
        m = meta.get(s, {})
        off = {"tale_raw": (12, -26), "medgemma_tale": (12, -22)}.get(s, (12, 6))
        ax.annotate(f"{SYSTEMS[s][0]}\n{m.get('params_b', '?')}B params, {m.get('device', '?')}",
                    (x, y), xytext=off, textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("seconds per report (log scale; device in label)")
    ax.set_ylabel("TALE-Score")
    ax.set_title("Quality vs cost: up and to the left is better")
    ax.margins(x=0.35, y=0.2)
    save(fig, "05_cost_quality_frontier")


# --------------------------------------------------------------------------- 6 guards
def fig_guards():
    rows = {}
    for s in ["tale_full", "medgemma_tale+guard"]:
        recs = jl(ROOT / f"outputs/test_{s}.jsonl")
        if recs:
            c = Counter()
            for r in recs:
                for k, v in (r.get("audit") or {}).items():
                    c[k] += len(v)
            rows[s] = (c, len(recs))
    if not rows:
        return
    guards = ["bracket_repair", "repetition", "filler", "number", "negation", "unsupported", "laterality", "gloss_inserted", "gloss_deduplicated"]
    labels = ["G0 broken bracket", "G1 repetition", "G8 filler sentence", "G2 number", "G3 negation", "G4 unsupported finding", "G5 laterality",
              "G6 gloss inserted", "G6 gloss de-duplicated"]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    y = np.arange(len(guards))[::-1]
    h = 0.8 / len(rows)
    for i, (s, (c, n)) in enumerate(rows.items()):
        vals = [c[g] / n for g in guards]
        ax.barh(y + (len(rows) / 2 - i - 0.5) * h, vals, height=h - 0.04, color=SYSTEMS[s][1], label=SYSTEMS[s][0])
        for yi, v in zip(y, vals):
            if v > 0:
                ax.text(v + 0.01, yi + (len(rows) / 2 - i - 0.5) * h, f"{v:.2f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("guard firings per report")
    ax.set_title("What the source-grounded guards repair (test set)")
    ax.legend(loc="lower right")
    save(fig, "06_guard_audit")


# --------------------------------------------------------------------------- 7 term heatmap
def fig_term_heatmap():
    refs = {r["uid"]: r for r in jl(ROOT / "gold/references.jsonl") if r["split"] == "test"}
    systems = [s for s in SYSTEMS if (ROOT / f"outputs/test_{s}.jsonl").exists()]
    freq = Counter(t["term"].lower() for r in refs.values() for t in r["terms"])
    terms = [t for t, n in freq.most_common(40) if not re.search(r"\d", t) and t not in ("ct scan",)][:18]
    M = np.full((len(terms), len(systems)), np.nan)
    for j, s in enumerate(systems):
        preds = {r["uid"]: (r["prediction"] or "").lower() for r in jl(ROOT / f"outputs/test_{s}.jsonl")}
        for i, t in enumerate(terms):
            us = [u for u, r in refs.items() if any(x["term"].lower() == t for x in r["terms"]) and u in preds]
            if us:
                M[i, j] = np.mean([bool(re.search(re.escape(t) + r"\s*\(", preds[u])) for u in us])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f3f0"] + SEQ)
    fig, ax = plt.subplots(figsize=(1.3 * len(systems) + 3, 0.36 * len(terms) + 1.8))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(terms)):
        for j in range(len(systems)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(systems)), [SYSTEMS[s][0].replace(" (", "\n(") for s in systems], fontsize=8, rotation=0)
    ax.set_yticks(range(len(terms)), terms, fontsize=9)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(systems)), minor=True)
    ax.set_yticks(np.arange(-.5, len(terms)), minor=True)
    ax.grid(which="minor", color=SURF, linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("share of reports where the term is kept AND explained in brackets", color=INK2)
    ax.set_title("Term anchoring per medical term (test reports that need the term)")
    save(fig, "07_term_anchoring_heatmap")


# --------------------------------------------------------------------------- 8 readability / length
def fig_distributions(per_row):
    systems = [s for s in SYSTEMS if s in per_row]
    refs = [r for r in jl(ROOT / "gold/references.jsonl") if r["split"] == "test"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    y = np.arange(len(systems))[::-1]
    for a_, key, lab in [(ax[0], "fkgl", "Flesch-Kincaid grade of the plain layer (brackets removed)"),
                         (ax[1], "words", "words per explanation")]:
        data = [[x[key] for x in per_row[s] if x.get(key) is not None and not np.isnan(x[key])] for s in systems]
        parts = a_.violinplot(data, positions=y, orientation="horizontal", showextrema=False, widths=0.8)
        for b, s in zip(parts["bodies"], systems):
            b.set_facecolor(SYSTEMS[s][1]); b.set_alpha(0.35); b.set_edgecolor(SYSTEMS[s][1])
        for yi, d, s in zip(y, data, systems):
            q1, med, q3 = np.percentile(d, [25, 50, 75])
            a_.plot([q1, q3], [yi, yi], color=SYSTEMS[s][1], linewidth=3, solid_capstyle="round")
            a_.plot(med, yi, "o", color=SURF, markeredgecolor=SYSTEMS[s][1], markersize=7, markeredgewidth=2)
        a_.set_xlabel(lab)
        a_.grid(axis="y", visible=False)
    ax[0].axvspan(6, 9, color=SLOTS[2], alpha=0.10, linewidth=0)
    ax[0].text(7.5, len(systems) - 0.45, "target grade 6-9", ha="center", fontsize=8.5, color=INK2)
    if refs:
        ax[1].axvspan(110, 190, color=SLOTS[2], alpha=0.10, linewidth=0)
        ax[1].text(150, len(systems) - 0.45, "8-10 sentence target", ha="center", fontsize=8.5, color=INK2)
    ax[0].set_yticks(y, [SYSTEMS[s][0] for s in systems])
    fig.suptitle("Readability and length distributions (violin; bar = IQR, ring = median)",
                 x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout()
    save(fig, "08_readability_length")


# --------------------------------------------------------------------------- 9 per region
def fig_region(per_row):
    region = {r["uid"]: r["region"] for r in jl(ROOT / "data/reports_split.jsonl")}
    systems = [s for s in SYSTEMS if s in per_row]
    regs = ["chest", "head", "abdomen", "ent", "other"]
    M = np.full((len(regs), len(systems)), np.nan)
    N = np.zeros(len(regs), int)
    for j, s in enumerate(systems):
        by = defaultdict(list)
        for x in per_row[s]:
            by[region.get(x["uid"], "other")].append(x["tale_score"])
        for i, rg in enumerate(regs):
            if by[rg]:
                M[i, j] = np.mean(by[rg]); N[i] = len(by[rg])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(1.4 * len(systems) + 2.5, 3.6))
    lo, hi = np.nanmin(M), np.nanmax(M)
    im = ax.imshow(M, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
    for i in range(len(regs)):
        for j in range(len(systems)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="#ffffff" if (M[i, j] - lo) / max(hi - lo, 1e-9) > 0.5 else INK)
    ax.set_xticks(range(len(systems)), [SYSTEMS[s][0].replace(" (", "\n(") for s in systems], fontsize=8)
    ax.set_yticks(range(len(regs)), [f"{r} (n={n})" for r, n in zip(regs, N)])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).outline.set_visible(False)
    ax.set_title("TALE-Score by body region")
    save(fig, "09_region_heatmap")


# --------------------------------------------------------------------------- 10 translation
def fig_translation():
    files = sorted((ROOT / "results").glob("translation_reference_*_summary.json"))
    if not files:
        return
    runs = []   # (label, mode, summary) in fixed order: protected runs per backend, then naive NLLB
    for f in files:
        b = f.stem.replace("translation_reference_", "").replace("_summary", "")
        runs.append((b, json.load(open(f))))
    langs = sorted({k.split("/")[0] for _, sm in runs for k in sm})
    bars = [(f"{'IndicTrans2' if b == 'indictrans2' else 'NLLB'} term-protected", sm, "tpt",
             SLOTS[0] if b == "indictrans2" else SLOTS[2]) for b, sm in runs]
    nllb = next((sm for b, sm in runs if b == "nllb"), None)
    if nllb:
        bars.append(("NLLB naive", nllb, "naive", SLOTS[1]))
    mets = [("term_retention", "Medical-term retention"), ("number_fidelity", "Number fidelity"),
            ("bt_chrf", "Back-translation chrF++")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    x = np.arange(len(langs))
    w = 0.8 / len(bars)
    for ax, (k, title) in zip(axes, mets):
        for i, (lab, sm, mode, c) in enumerate(bars):
            vals = [(sm.get(f"{l}/{mode}") or {}).get(k) or np.nan for l in langs]
            pos = x + (i - (len(bars) - 1) / 2) * w
            ax.bar(pos, vals, width=w * 0.92, color=c, label=lab)
            for p_, v in zip(pos, vals):
                if not np.isnan(v):
                    ax.text(p_, v, f"{v:.2f}" if k != "bt_chrf" else f"{v:.0f}", ha="center", va="bottom",
                            fontsize=7.5, color=INK2)
        ax.set_xticks(x, [l.title() for l in langs])
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=len(bars), fontsize=9, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("Indic translation on CPU, offline", x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout()
    save(fig, "10_translation_fidelity")


# --------------------------------------------------------------------------- 11 lexicon
def fig_lexicon():
    lex = json.load(open(ROOT / "lexicon/tale_lexicon.json"))
    terms = list(lex)
    x = np.array([lex[t]["anchored"] for t in terms])
    y = np.array([lex[t]["salience"] for t in terms])
    g = np.array([lex[t]["gloss_agreement"] for t in terms])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    sc = ax.scatter(x, y, c=g, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("s", SEQ[1:]),
                    s=28, edgecolor=SURF, linewidth=0.8, vmin=0.3, vmax=1)
    ax.set_xscale("log")
    for t in sorted(terms, key=lambda t: -lex[t]["anchored"])[:14]:
        ax.annotate(t, (lex[t]["anchored"], lex[t]["salience"]), xytext=(4, 3), textcoords="offset points",
                    fontsize=7.5, color=INK2)
    cb = fig.colorbar(sc, ax=ax, fraction=0.03)
    cb.set_label("gloss agreement across references", color=INK2)
    cb.outline.set_visible(False)
    ax.set_xlabel("times anchored in train references (log)")
    ax.set_ylabel("salience = P(explained | present in report)")
    ax.set_title(f"TALE lexicon: {len(terms)} radiology terms mined from references")
    save(fig, "11_lexicon_salience")


# --------------------------------------------------------------------------- 12 laptop
def fig_laptop():
    p = ROOT / "results/laptop_benchmark.json"
    if not p.exists():
        return
    b = json.load(open(p))
    rows = [("tale_cpu_int8", "TALE int8", SYSTEMS["tale_full"][1]),
            ("tale_cpu_fp32", "TALE fp32", SYSTEMS["tale_raw"][1]),
            ("medgemma_cpu", "MedGemma-4B Q4", SYSTEMS["medgemma_tale"][1])]
    rows = [r for r in rows if r[0] in b]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    y = np.arange(len(rows))[::-1]
    for yi, (k, lab, c) in zip(y, rows):
        v = b[k]["sec_per_report"]
        ax.barh(yi, v, color=c, height=0.55)
        ax.text(v * 1.01, yi, f"{v:.1f} s", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[1] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("seconds per report (English explanation incl. guards)")
    ax.set_title(f"Laptop-class CPU: {b['_config']['threads']} threads, no GPU, offline (n={b['_config']['n']})")
    save(fig, "12_laptop_cpu_latency")


def main():
    summary = json.load(open(ROOT / "results/eval_test_summary.json")) if (ROOT / "results/eval_test_summary.json").exists() else {}
    per_row = defaultdict(list)
    for r in jl(ROOT / "results/eval_test_per_row.jsonl"):
        per_row[r["system"]].append(r)
    meta = json.load(open(ROOT / "results/system_meta.json")) if (ROOT / "results/system_meta.json").exists() else {}
    print("figures ->", FIG)
    fig_data(); fig_training(); fig_lexicon(); fig_translation(); fig_guards(); fig_term_heatmap(); fig_laptop()
    if summary:
        fig_main(summary); fig_radar(summary); fig_frontier(summary, meta)
        fig_distributions(per_row); fig_region(per_row)


if __name__ == "__main__":
    main()
