"""Model input construction shared by training and inference.

Lexicon-Augmented input (LAG): the report is followed by a [TERMS] field listing the
salient lexicon terms found in the report together with their lay gloss, so a 400M
seq2seq model only has to *copy and place* explanations instead of memorising them.

Impression-preserving truncation: when the input exceeds the encoder budget, only the
FINDINGS section is shortened; the impression (the radiologist's conclusion) and the
term hints are always kept whole.
"""

import re

PREFIX = "explain for patient: "


def split_source(source: str):
    m = re.match(r"\[EXAM\](.*?)(?:\[FINDINGS\](.*?))?(?:\[IMPRESSION\](.*))?$", source, re.S)
    exam, findings, impression = (g.strip() if g else "" for g in m.groups())
    return exam, findings, impression


def terms_field(source, lexicon, k=8):
    if lexicon is None:
        return ""
    hints = lexicon.hints(source, k=k)
    return " | ".join(f"{t} = {lexicon.gloss(t)}" for t in hints)


def build_input(source, tokenizer, lexicon=None, max_len=1024, k=8):
    exam, findings, impression = split_source(source)
    terms = terms_field(source, lexicon, k)
    head = f"{PREFIX}[EXAM] {exam} "
    tail = (f" [IMPRESSION] {impression}" if impression else "") + (f" [TERMS] {terms}" if terms else "")
    budget = max_len - len(tokenizer(head + tail, add_special_tokens=True)["input_ids"]) - 8
    f_ids = tokenizer(findings, add_special_tokens=False)["input_ids"]
    if len(f_ids) > budget:
        findings = tokenizer.decode(f_ids[:max(budget, 0)], skip_special_tokens=True) + " ..."
    return f"{head}[FINDINGS] {findings}{tail}"
