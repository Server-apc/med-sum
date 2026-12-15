"""
TALE pre-processing layer: raw OCR markdown radiology report -> clean, de-identified,
section-parsed report + structured "fact frame".

Why a dedicated layer (and not the old CSV):
  * the old CSV truncated conclusions at 255 chars and cut findings at the first table,
    so CORADS / CT-severity scores and later impressions were silently lost;
  * reports carry patient names, dates, referrers and doctor signatures (PHI);
  * ~40% of characters in some lines are OCR junk (U+FFFD), and template boilerplate
    (CORADS legend, severity-score method) dominates token budget of a 1024-token model.

Usage:
  python -m tale.preprocess --src ../../results/markdown \
         --meta ../gemma_output/target_summary_v2.csv --out data/reports_clean.jsonl
"""

import argparse
import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------ #
# 1. Text normalisation
# ------------------------------------------------------------------ #

# OCR glued words observed in this corpus
GLUE_FIXES = {
    r"\bFalxcerebri\b": "Falx cerebri",
    r"\bsupratentorialcisternal\b": "supratentorial cisternal",
    r"\bprussacks\W?s\b": "Prussak's",
    r"\bKoch\W?s\b": "Koch's",
}

UNICODE_FIXES = {
    "’": "'", "‘": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", " ": " ", "≥": ">=", "≤": "<=",
    "°": " degrees", "×": "x",
}


def normalise_text(t: str) -> str:
    t = html.unescape(t)
    t = unicodedata.normalize("NFKC", t)
    for a, b in UNICODE_FIXES.items():
        t = t.replace(a, b)
    t = t.replace("�", " ")
    t = re.sub(r"[^\x09\x0a\x20-\x7e]", " ", t)          # drop residual non-ASCII
    for pat, rep in GLUE_FIXES.items():
        t = re.sub(pat, rep, t, flags=re.I)
    return t


def strip_md(line: str) -> str:
    line = re.sub(r"<!--.*?-->", " ", line)
    line = re.sub(r"[*_`#]+", "", line)
    line = re.sub(r"^\s*(?:[-+•]|\d+[.)])\s+", "", line)   # list markers
    return re.sub(r"\s+", " ", line).strip()


# ------------------------------------------------------------------ #
# 2. Tables: drop PHI / legend tables, verbalise clinical tables
# ------------------------------------------------------------------ #

def _cells(row: str):
    return [strip_md(c) for c in row.strip().strip("|").split("|")]


def verbalise_table(rows):
    """Return clinical sentence(s) for a markdown table, or '' if it is boilerplate/PHI."""
    body = [r for r in rows if not re.match(r"^\s*\|?\s*:?-{2,}", r)]
    if not body:
        return ""
    header = " ".join(_cells(body[0])).upper()
    flat = " ".join(" ".join(_cells(r)) for r in body).upper()

    if re.search(r"PATIENT|AGE/SEX|REFERRED|DATE", flat[:300]):
        return ""                                   # demographic header -> PHI, drop
    if "LEVEL OF SUSPICION" in flat or ("CORADS" in header and "SUSPICION" in flat):
        return ""                                   # CORADS legend -> boilerplate
    if "LOBES INVOLVED" in header or "INVOLVEMENT" in header:
        parts = []
        for r in body[1:]:
            c = [x for x in _cells(r) if x]
            if len(c) >= 3:
                parts.append(f"{c[0].lower()} {c[1].replace(' ', '')} involvement (score {c[2]})")
            elif len(c) == 2:
                parts.append(f"{c[0].lower()} {c[1]}")
        return ("Lobe-wise involvement: " + "; ".join(parts) + ".") if parts else ""

    # generic table -> "a: b, c." per row
    out = []
    for r in body:
        c = [x for x in _cells(r) if x]
        if len(c) >= 2:
            out.append(f"{c[0]}: {', '.join(c[1:])}.")
        elif c:
            out.append(c[0] + ".")
    return " ".join(out)


# ------------------------------------------------------------------ #
# 3. Boilerplate & PHI
# ------------------------------------------------------------------ #

SIGNATURE_RE = re.compile(
    r"^(dr\.?\s*[a-z]|m\.?\s*d\.?\s*\(|m\.?b\.?b\.?s|consultant|ex\.? ?cl|mumbai$|reg(d)?\.?\s*(no)?\s*[-:]|"
    r"radiologist$|dnb|dmrd|md radio)", re.I)

SEVERITY_METHOD_RE = re.compile(
    r"This method is by scoring.*?(?:more than 75\s*% involvement\.?|maximum involvement\)?[^.]*\.)",
    re.I | re.S)
SEVERITY_LEGEND_LINE_RE = re.compile(r"^\s*(<|>|&lt;|&gt;)?\s*\d+\s*%?\s*-?\s*\d*\s*%\s*involvement\.?\s*$", re.I)

PHI_PATTERNS = [
    (re.compile(r"\b(?:MR|MRS|MS|MISS|MASTER|BABY|SMT|SHRI)\.?\s+[A-Z][A-Za-z.]*(?:\s+[A-Z][A-Za-z.]*){0,3}"), "[PATIENT]"),
    (re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"), "[DATE]"),
    (re.compile(r"\b(?:reg(?:d|istration)?\.?\s*(?:no\.?)?\s*[-:]?\s*)\d{5,}\b", re.I), ""),
]


def deidentify(t: str) -> str:
    for pat, rep in PHI_PATTERNS:
        t = pat.sub(rep, t)
    return t


# ------------------------------------------------------------------ #
# 4. Parse a report
# ------------------------------------------------------------------ #

IMPRESSION_HDR = re.compile(r"^(impression|conclusion|opinion|final impression|summary)\s*:?\s*(.*)$", re.I)
FINDINGS_HDR = re.compile(r"^(findings?|observations?|report)\s*:?\s*(.*)$", re.I)
TECH_HDR = re.compile(r"^(technique|protocol)\s*:?\s*(.*)$", re.I)
TITLE_RE = re.compile(r"\b(CT|CECT|HRCT|MSCT|NCCT|X-?RAY|MRI|USG|SCAN)\b", re.I)


def parse_report(raw: str) -> dict:
    t = normalise_text(raw)
    t = SEVERITY_METHOD_RE.sub(" ", t)
    t = re.sub(r"\bContd\.*\s*", " ", t, flags=re.I)
    t = re.sub(r"(?:Ex\.\s*)?Cl\.\s*asso\.?[^\n]*?Hospital", " ", t, flags=re.I)
    lines = t.split("\n")

    # group tables
    blocks, buf = [], []
    for ln in lines:
        if ln.strip().startswith("|"):
            buf.append(ln)
            continue
        if buf:
            blocks.append(("table", buf)); buf = []
        blocks.append(("line", ln))
    if buf:
        blocks.append(("table", buf))

    title, technique, findings, impression = "", [], [], []
    section = "findings"
    for kind, val in blocks:
        if kind == "table":
            s = verbalise_table(val)
            if s:
                (impression if section == "impression" else findings).append(s)
            continue
        s = strip_md(val)
        if not s or SEVERITY_LEGEND_LINE_RE.match(s) or SIGNATURE_RE.match(s):
            continue
        if re.match(r"^(references|this is a computer generated)", s, re.I):
            break
        m = IMPRESSION_HDR.match(s)
        if m and len(s) < 60 + len(m.group(2)):
            section = "impression"
            if m.group(2):
                impression.append(m.group(2))
            continue
        m = FINDINGS_HDR.match(s)
        if m and len(m.group(1)) == len(s.rstrip(':').strip()) or (m and len(s) < 15):
            section = "findings"
            continue
        m = TECH_HDR.match(s)
        if m:
            if m.group(2):
                technique.append(m.group(2))
            section = "technique"
            continue
        if not title and TITLE_RE.search(s) and len(s) < 70 and s.upper() == s:
            title = re.sub(r"\(\s*", "(", re.sub(r"\s*\)", ")", s)).strip(": ")
            continue
        if re.search(r"slices were obtained|sections were obtained|slices were taken|images were acquired|scanning was done", s, re.I):
            technique.append(s)
            continue
        {"findings": findings, "impression": impression, "technique": technique}[section].append(s)

    legend = re.compile(r"\|?\s*CO-?RADS\s*\d\s*:\s*(No|Low|indeterminate|High|Very high|PCR)\b[^.]*\.?\s*", re.I)
    findings = [legend.sub(" ", x).replace("|", " ").strip() for x in findings]
    impression = [legend.sub(" ", x).replace("|", " ").strip() for x in impression]
    findings = [deidentify(x) for x in findings if x]
    impression = [deidentify(x) for x in impression if x]
    # Reports without an impression header: last sentences after advice are kept as findings
    return {
        "exam": title,
        "technique": " ".join(technique),
        "findings": "\n".join(findings).strip(),
        "impression": "\n".join(impression).strip(),
    }


# ------------------------------------------------------------------ #
# 5. Fact frame (used to condition the model and by post-processing guards)
# ------------------------------------------------------------------ #

LATERALITY = ["right", "left", "bilateral", "both"]
REC_RE = re.compile(r"\b(advi[cs]e[d]?|suggest(?:ed)?|recommend(?:ed)?|please correlate|correlat(?:e|ion))\b[^.]*\.?", re.I)
MEASURE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:x\s*\d+(?:\.\d+)?\s*){0,2}(?:mm|cm|ml|cc|hu|%)\b", re.I)


ABNORMAL_RE = re.compile(
    r"\b(infarct|ha?emorrhage|bleed|mass|fracture|effusion|consolidation|opacit|tumou?r|metasta|nodule|"
    r"collection|fibrosis|atrophy|thickening|sinusitis|calculus|calculi|cyst|lesion|enlarged|dilat|"
    r"edema|oedema|otitis|covid|koch|bronchiectasis|emphysema|lymphadenopathy|degenerative)", re.I)
NEG_CUE_RE = re.compile(r"\b(no|not|without|negative|absence|free of|ruled out|unremarkable)\b", re.I)


def is_normal(text: str) -> bool:
    """A report is normal if no impression sentence asserts an abnormality (sentence-level negation)."""
    for sent in re.split(r"(?<=[.;])\s+|\n", text):
        if ABNORMAL_RE.search(sent) and not NEG_CUE_RE.search(sent):
            return False
    return True


def fact_frame(rep: dict) -> dict:
    full = rep["findings"] + "\n" + rep["impression"]
    corads = re.findall(r"CO-?RADS[\s-]*(\d)", full, re.I)
    sev = re.search(r"(?:CT\s*)?severity\s*score\s*(?:is\s*)?[:\-]?\s*(\d{1,2})\s*/\s*25", full, re.I)
    sev_band = re.search(r"\b(mild|moderate|severe)\s+(?:lung\s+)?involvement", full, re.I)
    return {
        "corads": int(corads[-1]) if corads else None,
        "ct_severity": int(sev.group(1)) if sev else None,
        "ct_severity_band": sev_band.group(1).lower() if sev_band else None,
        "measurements": sorted(set(m.group(0).strip() for m in MEASURE_RE.finditer(full)))[:20],
        "laterality": sorted({w for w in LATERALITY if re.search(rf"\b{w}\b", full, re.I)}),
        "recommendations": [m.group(0).strip() for m in REC_RE.finditer(rep["impression"] or full)][:5],
        "is_normal": is_normal(rep["impression"] or full),
    }


NON_REPORT_RE = re.compile(r"\b(DOI\s*:|abstract|open access|published online|et al\.|competing interests|"
                           r"pictorial review|manuscript|keywords)\b", re.I)


def is_patient_report(rep: dict) -> bool:
    """Quality gate: reject journal articles / reviews that slipped into the OCR corpus."""
    text = rep["findings"] + " " + rep["impression"]
    return len(NON_REPORT_RE.findall(text)) < 2 and len(text.split()) <= 1500


def model_input(rep: dict) -> str:
    """Compact, tagged source string fed to BioBART (fits 1024 tokens)."""
    parts = [f"[EXAM] {rep['exam'] or (rep.get('modality', '') + ' ' + rep.get('body_part', '')).strip()}"]
    if rep["findings"]:
        parts.append(f"[FINDINGS] {rep['findings']}")
    if rep["impression"]:
        parts.append(f"[IMPRESSION] {rep['impression']}")
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


# ------------------------------------------------------------------ #
# 6. CLI
# ------------------------------------------------------------------ #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--meta", required=True, help="old CSV (for modality/body_part/sample_id)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    meta = pd.read_csv(a.meta)
    groups, n_rejected = {}, 0
    for _, r in meta.iterrows():
        p = Path(a.src) / r["source_file"]
        rep = parse_report(p.read_text(errors="replace"))
        rep["modality"] = str(r["modality"]) if pd.notna(r["modality"]) else ""
        rep["body_part"] = str(r["body_part"]) if pd.notna(r["body_part"]) else ""
        if (not rep["findings"] and not rep["impression"]) or not is_patient_report(rep):
            n_rejected += 1
            continue
        key = re.sub(r"\W+", " ", (rep["findings"] + rep["impression"]).lower()).strip()
        uid = hashlib.sha1(key.encode()).hexdigest()[:12]
        if uid not in groups:
            rep["uid"] = uid
            rep["facts"] = fact_frame(rep)
            rep["source"] = model_input(rep)
            rep["sample_ids"] = []
            rep["old_medgemma_summary"] = r.get("generated_summary", "")
            groups[uid] = rep
        groups[uid]["sample_ids"].append(int(r["sample_id"]))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for rep in groups.values():
            f.write(json.dumps(rep, ensure_ascii=False) + "\n")
    n_words = [len(r["source"].split()) for r in groups.values()]
    print(f"rows={len(meta)} rejected={n_rejected} unique_clean_reports={len(groups)} "
          f"mean_src_words={sum(n_words)/len(n_words):.0f} max={max(n_words)}")


if __name__ == "__main__":
    main()
