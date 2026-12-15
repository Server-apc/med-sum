"""
Term-Protected Translation (TPT) of TALE explanations into Indian languages, CPU-only.

Patients in India receive reports in English; the medical word printed on the report is what
they will search for or ask a doctor about. TPT therefore keeps each anchored term in its
original English form and translates only its lay gloss and the surrounding sentence:

  "consolidation (parts of the lung filled with fluid ...)"  ->  "consolidation (फेफड़े के वे हिस्से ...)"

Steps: mask anchored terms as [T1], [T2] ... -> sentence-level translation -> restore terms
-> verify every placeholder survived; a sentence that loses a placeholder is re-translated with
the term unmasked, and a term that is still missing is re-attached in English in brackets.

Backends (both run offline once downloaded):
  nllb         facebook/nllb-200-distilled-600M      (plain transformers)
  indictrans2  ai4bharat/indictrans2-en-indic-dist-200M  (remote code; gated: accept the licence on HF)
"""

import re
from pathlib import Path

LANGS = {"hindi": "hin_Deva", "marathi": "mar_Deva", "bengali": "ben_Beng", "tamil": "tam_Taml",
         "telugu": "tel_Telu", "gujarati": "guj_Gujr", "kannada": "kan_Knda", "malayalam": "mal_Mlym",
         "punjabi": "pan_Guru"}
# zero code points: Devanagari, Bengali, Gurmukhi, Gujarati, Tamil, Telugu, Kannada, Malayalam
NATIVE_DIGITS = {zero + d: ord("0") + d for zero in (0x966, 0x9E6, 0xA66, 0xAE6, 0xBE6, 0xC66, 0xCE6, 0xD66)
                 for d in range(10)}
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")


def ascii_digits(s):
    return s.translate(NATIVE_DIGITS)


OFFLINE = Path(__file__).resolve().parents[1] / "models/offline"
HUB_IDS = {"nllb": "facebook/nllb-200-distilled-600M", "indictrans2": "ai4bharat/indictrans2-en-indic-dist-200M"}


def load_indic_processor():
    """IndicTransToolkit's package __init__ imports a collator written for transformers 4; the
    compiled IndicProcessor itself works, so load that extension module directly."""
    import glob
    import importlib.util
    pkg = importlib.util.find_spec("IndicTransToolkit").submodule_search_locations[0]
    spec = importlib.util.spec_from_file_location("IndicTransToolkit.processor", glob.glob(pkg + "/processor*.so")[0])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.IndicProcessor(inference=True)


class TermProtectedTranslator:
    def __init__(self, model=None, device="cpu", threads=16, cache_dir=None, lexicon_terms=(), int8=False,
                 backend="nllb"):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.backend = backend
        # prefer the local offline bundle (scripts/export_offline.py); fall back to the hub cache
        local = OFFLINE / HUB_IDS[backend].split("/")[1]
        model = model or (str(local) if local.exists() else HUB_IDS[backend])
        self.lexicon_terms = list(lexicon_terms)
        torch.set_num_threads(threads)
        self.torch = torch
        remote = backend == "indictrans2"
        kw = {"cache_dir": cache_dir, "trust_remote_code": remote}
        self.tok = AutoTokenizer.from_pretrained(model, **({"src_lang": "eng_Latn"} if not remote else {}), **kw)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model, **kw).eval()
        self.ip = load_indic_processor() if remote else None
        if int8 and device == "cpu":
            self.model = torch.quantization.quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8)
        self.model.to(device)
        self.device = device

    def _mt(self, sents, tgt, beams=4):
        if not sents:
            return []
        if self.backend == "indictrans2":
            batch = self.ip.preprocess_batch(sents, src_lang="eng_Latn", tgt_lang=tgt)
            enc = self.tok(batch, truncation=True, padding="longest", max_length=256, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                out = self.model.generate(**enc, num_beams=beams, max_length=256, use_cache=True)
            dec = self.tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            return self.ip.postprocess_batch(dec, lang=tgt)
        enc = self.tok(sents, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, forced_bos_token_id=self.tok.convert_tokens_to_ids(tgt),
                                      num_beams=beams, max_new_tokens=256)
        return self.tok.batch_decode(out, skip_special_tokens=True)

    def mask(self, text, known_terms=()):
        """Replace each glossed term by [Tk]. The term is the longest known/lexicon term ending
        right before the bracket; otherwise the single word before it."""
        cands = sorted({t.lower() for t in known_terms} | set(self.lexicon_terms), key=len, reverse=True)
        terms, out, last = [], [], 0
        for m in re.finditer(r"\s+\(([^()]{3,200})\)", text):
            before = text[last:m.start()]
            low = before.lower()
            term = next((c for c in cands if low.endswith(c) and
                         (len(low) == len(c) or not low[-len(c) - 1].isalnum())), None)
            if term is None:
                w = re.search(r"([A-Za-z0-9][\w'/+\-]*)$", before)
                if not w:
                    continue
                term = w.group(1).lower()
            cut = len(before) - len(term)
            terms.append(before[cut:])
            out.append(before[:cut] + f"[T{len(terms)}] ({m.group(1)})")
            last = m.end()
        out.append(text[last:])
        return "".join(out), terms

    def translate(self, text, lang="hindi", protect=True, known_terms=()):
        tgt = LANGS.get(lang, lang)
        if not protect:
            sents = SENT_RE.split(text)
            return {"text": " ".join(self._mt(sents, tgt)), "terms": [], "lost": [], "repaired": 0}
        masked, terms = self.mask(text, known_terms)
        sents = SENT_RE.split(masked)
        outs = self._mt(sents, tgt)
        repaired, lost = 0, []
        for i, (src_s, out_s) in enumerate(zip(sents, outs)):
            need = re.findall(r"\[T(\d+)\]", src_s)
            missing = [k for k in need if not re.search(rf"\[\s*T\s*{k}\s*\]", out_s)]
            if missing:                                   # fallback: translate unmasked, re-attach terms
                plain = re.sub(r"\[T(\d+)\]", lambda m: terms[int(m.group(1)) - 1], src_s)
                out_s = self._mt([plain], tgt)[0]
                for k in missing:
                    t = terms[int(k) - 1]
                    if t.lower() not in out_s.lower():
                        lost.append(t)                    # keep the report's English word visible
                        out_s = re.sub(r"([।.!?]?)\s*$", lambda m: f" ({t}){m.group(1)}", out_s, count=1)
                repaired += 1
            outs[i] = re.sub(r"\[\s*T\s*(\d+)\s*\]", lambda m: terms[int(m.group(1)) - 1], out_s)
        return {"text": " ".join(outs), "terms": terms, "lost": lost, "repaired": repaired}
