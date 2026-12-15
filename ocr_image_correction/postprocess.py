"""
postprocess.py
~~~~~~~~~~~~~~
Post-processing step for OCR-extracted markdown text.

Fixes:
  • Common OCR ligature / character-substitution errors
  • Non-medical spelling mistakes
  • Preserves every recognised medical / anatomical / radiological term intact
  • Preserves table formatting, markdown syntax, and numeric values

Usage:
    from postprocess import postprocess_markdown
    clean = postprocess_markdown(raw_markdown_text)
"""

import re
from spellchecker import SpellChecker


# ─────────────────────────────────────────────────────────────────────────────
# 1. MEDICAL TERM WHITELIST
#    All tokens in this set are NEVER modified.  Add more as needed.
# ─────────────────────────────────────────────────────────────────────────────

MEDICAL_TERMS: set[str] = {
    # ── General anatomy ──────────────────────────────────────────────────────
    "vertebra", "vertebrae", "vertebral", "intervertebral", "paravertebral",
    "prevertebral", "cervical", "thoracic", "lumbar", "sacral", "coccygeal",
    "atlantoaxial", "atlanto-axial", "odontoid", "atlas", "axis",
    "foramina", "foramen", "neuroforamen", "neural", "facet",
    "ligamentum", "flavum", "ligamentous", "posterior", "anterior",
    "lateral", "bilateral", "unilateral", "medial", "dorsal", "ventral",
    "cranial", "caudal", "rostral", "proximal", "distal", "contralateral",
    "ipsilateral", "supraspinous", "interspinous", "spinous", "transverse",
    "pedicle", "lamina", "laminae", "endplate",

    # ── Spine / disc ─────────────────────────────────────────────────────────
    "disc", "discs", "discal", "peridiscal", "annulus", "fibrosus", "nucleus",
    "pulposus", "protrusion", "herniation", "extrusion", "sequestration",
    "bulge", "spondylosis", "spondylolisthesis", "spondylolysis",
    "osteophyte", "osteophytes", "osteophytic", "spur", "spurs",
    "desiccation", "dessication",   # both OCR variants
    "stenosis", "narrowing", "canal", "spinal", "cord",
    "myelopathy", "radiculopathy", "myelomalacia", "syrinx", "syringomyelia",

    # ── MRI-specific ─────────────────────────────────────────────────────────
    "mri", "mrl",  # common OCR swap for MRI
    "t1", "t2", "t1wi", "t2wi", "flair", "stir", "dwi", "adc",
    "t2wl", "t1wl",                # OCR variants seen in the example
    "hyperintense", "hypointense", "isointense", "heterogeneous",
    "homogeneous", "enhancement", "gadolinium", "contrast",
    "sagittal", "axial", "coronal", "oblique", "sequence", "sequences",
    "weighted", "signal", "intensity",

    # ── Radiology / imaging ──────────────────────────────────────────────────
    "radiograph", "radiographic", "radiography", "fluoroscopy",
    "xray", "x-ray", "ct", "ctscan", "ultrasound", "sonography",
    "echocardiography", "angiography", "myelography", "discography",
    "radiodianosis", "radiodiagnosis", "dnb", "mbbs",

    # ── Pathology / findings ─────────────────────────────────────────────────
    "thecal", "sac", "subarachnoid", "epidural", "subdural",
    "intradural", "extramedullary", "intramedullary",
    "encroaching", "encroachment", "obliterating", "obliteration",
    "compression", "compressive", "impingement", "indentation", "indenting",
    "effacement", "abutting", "abutment",
    "hypertrophy", "hypertrophied", "atrophy", "atrophied",
    "edema", "oedema", "myelitis", "arachnoiditis",
    "ossification", "calcification", "enthesopathy",
    "spondylarthropathy", "ankylosis",

    # ── Nerve / vascular ─────────────────────────────────────────────────────
    "nerve", "root", "rootlet", "nerve root", "exiting",
    "dorsal root", "ganglion", "plexus", "brachial", "lumbar", "sacral",
    "cauda", "equina", "conus", "medullaris", "filum", "terminale",
    "dura", "dural", "mater", "arachnoid", "pia",
    "artery", "arteries", "vein", "veins", "vascular",
    "vertebral artery", "basilar",

    # ── Measurements / units ─────────────────────────────────────────────────
    "mm", "cm", "ml", "mg", "mcg",

    # ── Report sections / formatting words ──────────────────────────────────
    "observations", "impression", "impressions", "findings",
    "clinical", "history", "indication", "technique",
    "comparison", "conclusion", "diagnosis", "provisional",
    "recommended", "correlation",

    # ── Common lab / medical abbreviations ───────────────────────────────────
    "wbc", "rbc", "hb", "hba1c", "esr", "crp", "tsh", "ecg", "eeg",
    "bp", "hr", "rr", "spo2", "bmi", "gfr", "egfr",

    # ── Drugs / contrast agents ──────────────────────────────────────────────
    "iodine", "iodinated", "omnipaque", "magnevist", "dotarem",

    # ── Procedural ───────────────────────────────────────────────────────────
    "laminectomy", "discectomy", "foraminotomy", "fusion",
    "arthroplasty", "decompression", "kyphoplasty", "vertebroplasty",
    "interbody", "pedicle screw",

    # ── Misc clinical ────────────────────────────────────────────────────────
    "parasar", "parasar",   # patient name in example – keep as-is
    "chetan", "garg",       # doctor name
    "diagnostics", "prime",
}

# Lower-case version used for look-ups (we match case-insensitively)
_MEDICAL_LOWER: set[str] = {t.lower() for t in MEDICAL_TERMS}


# ─────────────────────────────────────────────────────────────────────────────
# 2. OCR CHARACTER-LEVEL FIXUPS
#    Applied before spell-check.  Order matters – run more specific first.
# ─────────────────────────────────────────────────────────────────────────────

# Each entry: (compiled_regex, replacement)
_OCR_FIXUPS: list[tuple[re.Pattern, str]] = [
    # ── Ligature / glyph substitutions ──────────────────────────────────────
    (re.compile(r"\bﬁ\b"),  "fi"),
    (re.compile(r"\bﬂ\b"),  "fl"),
    (re.compile(r"\bﬀ\b"),  "ff"),
    (re.compile(r"\bﬃ\b"),  "ffi"),
    (re.compile(r"\bﬄ\b"),  "ffl"),
    (re.compile(u"\u2019"),  "'"),   # ' RIGHT SINGLE QUOTATION MARK → straight
    (re.compile(u"\u2018"),  "'"),   # ' LEFT SINGLE QUOTATION MARK → straight
    (re.compile(u"\u201C"),  '"'),   # " LEFT DOUBLE QUOTATION MARK → straight
    (re.compile(u"\u201D"),  '"'),   # " RIGHT DOUBLE QUOTATION MARK → straight

    # ── Digit ↔ letter OCR swaps inside words ───────────────────────────────
    # "0" → "O" only when surrounded by letters (e.g. "0BJ" → "OBJ")
    (re.compile(r"(?<=[A-Za-z])0(?=[A-Za-z])"),  "O"),
    # "1" → "I" only when surrounded by letters
    (re.compile(r"(?<=[A-Za-z])1(?=[A-Za-z])"),  "I"),

    # ── Punctuation inside words ─────────────────────────────────────────────
    # Remove stray periods inside a word: "inter·vertebral" → "intervertebral"
    (re.compile(r"(?<=[A-Za-z])·(?=[A-Za-z])"), ""),
    # Stray comma inside a word: "disc,bulge" → "disc bulge"  (keep space)
    (re.compile(r"(?<=[A-Za-z]),(?=[A-Za-z])"), " "),

    # ── Common whole-word OCR mistakes ──────────────────────────────────────
    (re.compile(r"\bMRl\b"),  "MRI"),
    (re.compile(r"\bMRl\b", re.IGNORECASE), "MRI"),
    (re.compile(r"\bT2Wl\b"), "T2WI"),
    (re.compile(r"\bT1Wl\b"), "T1WI"),
    (re.compile(r"\bWiTH\b"), "with"),       # all-caps artefact
    (re.compile(r"\bintervertebra!\b", re.IGNORECASE), "intervertebral"),
    # Stray exclamation mark at end of a word (common scan artefact)
    (re.compile(r"(?<=[A-Za-z])!(?=\s|$|[,.\)])"), "l"),

    # ── HTML entities left in markdown ──────────────────────────────────────
    (re.compile(r"&amp;"),  "&"),
    (re.compile(r"&lt;"),   "<"),
    (re.compile(r"&gt;"),   ">"),
    (re.compile(r"&nbsp;"), " "),
]


# ─────────────────────────────────────────────────────────────────────────────
# 3. SPELL-CHECKER SETUP
# ─────────────────────────────────────────────────────────────────────────────

def _build_spell_checker() -> SpellChecker:
    spell = SpellChecker(language="en", distance=1)

    # Teach the checker every medical term so it never flags them
    spell.word_frequency.load_words(list(MEDICAL_TERMS))

    # Also add common radiological abbreviations as known words
    extra = {
        # level labels used in reports
        "c1", "c2", "c3", "c4", "c5", "c6", "c7",
        "l1", "l2", "l3", "l4", "l5",
        "s1", "s2",
        "t1", "t2", "t3", "t4", "t5",
        "c3-4", "c4-5", "c5-6", "c6-7",
        "l4-5", "l5-s1",
        # common report words that a general dictionary might miss
        "postero", "antero", "postero-central",
        "peg", "parasar",
    }
    spell.word_frequency.load_words(list(extra))

    return spell


_SPELL: SpellChecker = _build_spell_checker()

# Tokens that should NEVER be touched regardless of spell-check result
_NEVER_CORRECT_PATTERNS: list[re.Pattern] = [
    re.compile(r"^\d"),                          # starts with digit
    re.compile(r"\d"),                           # contains any digit
    re.compile(r"^[A-Z]{2,}$"),                  # all-caps abbreviation
    re.compile(r"^[A-Za-z]\d"),                  # letter+digit (e.g. C3, T2)
    re.compile(r"^-"),                           # hyphenated fragment
    re.compile(r"[^A-Za-z'-]"),                  # non-alpha chars
]


def _is_protected_token(token: str) -> bool:
    """Return True if the token must not be spell-corrected."""
    low = token.lower().strip(".,;:!?\"'()")
    if low in _MEDICAL_LOWER:
        return True
    for pat in _NEVER_CORRECT_PATTERNS:
        if pat.search(token):
            return True
    return False


def _spell_correct_word(word: str) -> str:
    """
    Return a spell-corrected version of `word`, or `word` unchanged if
    it is protected, already correct, or no high-confidence fix is found.
    """
    if _is_protected_token(word):
        return word

    # Strip leading/trailing punctuation for the check, restore afterwards
    stripped = word.strip(".,;:!?\"'()[]{}")
    prefix   = word[: len(word) - len(word.lstrip(".,;:!?\"'()[]{}"))]
    suffix   = word[len(word.rstrip(".,;:!?\"'()[]{}"))]  if word != stripped else ""
    suffix   = word[len(prefix) + len(stripped):]

    if not stripped or len(stripped) <= 2:
        return word

    if stripped.lower() in _MEDICAL_LOWER:
        return word

    # Only correct if pyspellchecker is confident (the word is unknown AND
    # exactly one candidate exists with distance 1)
    if stripped.lower() not in _SPELL:
        candidates = _SPELL.candidates(stripped.lower())
        if candidates and len(candidates) == 1:
            fix = list(candidates)[0]
            # Preserve original capitalisation pattern
            if stripped.isupper():
                fix = fix.upper()
            elif stripped[0].isupper():
                fix = fix.capitalize()
            return prefix + fix + suffix

    return word


# ─────────────────────────────────────────────────────────────────────────────
# 4. LINE-LEVEL PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

# Patterns for lines / blocks that must be left completely untouched
_SKIP_LINE_PATTERNS: list[re.Pattern] = [
    re.compile(r"^\s*\|"),          # markdown table row
    re.compile(r"^\s*[-|=]{3,}"),   # table divider / markdown HR
    re.compile(r"^\s*#{1,6}\s"),    # markdown heading
    re.compile(r"^\s*```"),         # code fence
    re.compile(r"^\s*<!--"),        # HTML comment
    re.compile(r"^={10,}"),         # separator line (our page headers)
    re.compile(r"^\s*[-*+]\s"),     # markdown list item (process tokens inside)
]


def _process_line(line: str) -> str:
    """Apply OCR fixups + spell correction to a single line of text."""

    # Skip structural markdown lines unchanged
    for pat in _SKIP_LINE_PATTERNS:
        if pat.match(line):
            return line

    # 1. OCR character-level fixups (regex replacements)
    for pattern, replacement in _OCR_FIXUPS:
        line = pattern.sub(replacement, line)

    # 2. Token-level spell correction
    # Split on whitespace but preserve the whitespace structure
    tokens = re.split(r"(\s+)", line)
    corrected = []
    for tok in tokens:
        if re.match(r"\s+", tok):
            corrected.append(tok)
        else:
            corrected.append(_spell_correct_word(tok))

    return "".join(corrected)


# ─────────────────────────────────────────────────────────────────────────────
# 5. PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def postprocess_markdown(text: str) -> str:
    """
    Apply all post-processing corrections to OCR-extracted markdown text.

    Parameters
    ----------
    text : str
        Raw markdown string from docling / OCR pipeline.

    Returns
    -------
    str
        Cleaned, spell-corrected markdown string.
    """
    lines = text.splitlines(keepends=True)
    result = []
    for line in lines:
        # Keep line endings intact
        ending = ""
        if line.endswith("\r\n"):
            ending = "\r\n"
            line = line[:-2]
        elif line.endswith("\n"):
            ending = "\n"
            line = line[:-1]
        elif line.endswith("\r"):
            ending = "\r"
            line = line[:-1]

        result.append(_process_line(line) + ending)

    return "".join(result)


def postprocess_file(input_path: str, output_path: str) -> None:
    """
    Read a markdown file, post-process it, and write the cleaned version.

    Parameters
    ----------
    input_path  : str  Path to the raw OCR markdown file.
    output_path : str  Destination path for the cleaned file.
    """
    with open(input_path, "r", encoding="utf-8") as f:
        raw = f.read()

    cleaned = postprocess_markdown(raw)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(cleaned)

    print(f"Post-processing complete → {output_path}")