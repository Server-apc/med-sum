"""
Evaluate Term-Protected Translation (TPT) vs naive translation, CPU-only, per backend.

For each English explanation and language:
  term retention   anchored English terms present verbatim in the final translation
  reattached       share of terms that survived only because the fallback re-attached them
  number fidelity  numbers in the English text present in the translation (native digits normalised)
  back-translation chrF++ of (target -> English, always NLLB so backends are judged alike) vs the English
  seconds          CPU time

  python scripts/run_translation.py --system reference --backend nllb --langs hindi marathi --n 60
  python scripts/run_translation.py --system reference --backend indictrans2 --langs hindi marathi --n 60
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tale.clinical import numbers  # noqa: E402
from tale.translate import LANGS, TermProtectedTranslator, ascii_digits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="reference")
    ap.add_argument("--backend", default="nllb", choices=["nllb", "indictrans2"])
    ap.add_argument("--langs", nargs="+", default=["hindi", "marathi"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()

    import sacrebleu
    if a.system == "reference":
        rows = [json.loads(l) for l in open(ROOT / "gold/references.jsonl")]
        items = [(r["uid"], r["explanation"]) for r in rows if r["split"] == "test"][:a.n]
    else:
        rows = [json.loads(l) for l in open(ROOT / f"outputs/test_{a.system}.jsonl")]
        items = [(r["uid"], r["prediction"]) for r in rows][:a.n]

    tag = f"{a.system}_{a.backend}"
    lex_terms = json.load(open(ROOT / "lexicon/tale_lexicon.json"))
    mt = TermProtectedTranslator(threads=a.threads, lexicon_terms=lex_terms, backend=a.backend)
    recs = []
    for lang in a.langs:
        for protect in (True, False):
            t0 = time.time()
            for uid, en in items:
                s0 = time.time()
                res = mt.translate(en, lang, protect=protect)
                sec = time.time() - s0
                terms = mt.mask(en)[1]
                tr = res["text"]
                kept = [t for t in terms if t.lower() in tr.lower()]
                nums_en = numbers(en)
                nums_ok = nums_en & numbers(ascii_digits(tr))
                recs.append({"uid": uid, "lang": lang, "mode": "tpt" if protect else "naive", "translation": tr,
                             "term_retention": len(kept) / len(terms) if terms else None,
                             "reattached": len(res["lost"]) / len(terms) if terms and protect else None,
                             "number_fidelity": len(nums_ok) / len(nums_en) if nums_en else None,
                             "seconds": sec, "repaired": res["repaired"]})
            print(f"{lang} {'TPT' if protect else 'naive'} done in {time.time() - t0:.0f}s", flush=True)
    del mt

    # back-translation with NLLB for every backend
    bt = TermProtectedTranslator(threads=a.threads, backend="nllb")
    en_by = dict(items)
    for lang in a.langs:
        bt.tok.src_lang = LANGS[lang]
        for r in [r for r in recs if r["lang"] == lang]:
            enc = bt.tok(re.sub(r"\s+", " ", r["translation"]), return_tensors="pt", truncation=True, max_length=512)
            with bt.torch.no_grad():
                ids = bt.model.generate(**enc, forced_bos_token_id=bt.tok.convert_tokens_to_ids("eng_Latn"),
                                        num_beams=2, max_new_tokens=400)
            r["back_translation"] = bt.tok.decode(ids[0], skip_special_tokens=True)
            r["bt_chrf"] = sacrebleu.sentence_chrf(r["back_translation"], [en_by[r["uid"]]], word_order=2).score
    with open(ROOT / f"outputs/translation_{tag}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summ = {}
    for lang in a.langs:
        for mode in ("tpt", "naive"):
            rr = [r for r in recs if r["lang"] == lang and r["mode"] == mode]

            def avg(k):
                v = [r[k] for r in rr if r[k] is not None]
                return round(sum(v) / len(v), 4) if v else None
            summ[f"{lang}/{mode}"] = {k: avg(k) for k in
                                      ["term_retention", "reattached", "number_fidelity", "bt_chrf", "seconds"]}
            print(lang, mode, summ[f"{lang}/{mode}"])
    json.dump(summ, open(ROOT / f"results/translation_{tag}_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
