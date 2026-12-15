# TALE reference-explanation style guide (v1)

Every reference ("gold") explanation in this project follows these rules. They are the
operational definition of a *Term-Anchored Lay Explanation* and are checked automatically
by `python -m tale.validate_gold`.

## Output record (one JSON object per line)

```json
{"uid": "<12-char id from the input>",
 "explanation": "<one paragraph, plain English>",
 "terms": [{"term": "<exact medical term as used in the explanation>",
            "meaning": "<the lay meaning written in the brackets>"}],
 "urgency": "routine | follow_up | prompt"}
```

## Content rules

1. **Length.** One paragraph of 8–10 sentences, about 110–190 words. A completely normal
   study may be shorter, about 90–130 words, but must still explain what was checked.
2. **Structure.**
   1. Which scan was done and of which body part.
   2. The main result, meaning the impression or conclusion, most important first.
   3. Each abnormal finding, with location (side or lobe), size or score when the report gives one,
      and what it means in everyday words.
   4. The important normal or reassuring findings, grouped. Do not list every normal structure.
   5. Any advice or recommendation in the report, for example a further test or correlation.
   6. Close with exactly: `Please discuss these results with your doctor, who can explain what they mean for you.`
3. **Term anchoring (core rule).** Keep the radiologist's key medical term itself, and
   put its lay meaning in round brackets immediately after it, the first time it is used:
   `consolidation (parts of the lung filled with fluid or infection instead of air)`.
   * Use the term as spelled in the report, singular or plural as appropriate.
   * Gloss abbreviations and scores the same way: `CORADS-5 (a COVID-19 scoring scale; 5 means the
     pattern is typical of COVID-19)`, `CT severity score 9/25 (how much of the lungs is affected,
     out of a maximum of 25)`.
   * Anchor 3–8 terms per report, the ones a patient will see on the report and ask about.
     For a normal study, anchor the 2–4 most visible terms, such as `hemorrhage`, `midline shift` or `consolidation`.
   * Every term in `terms` must appear verbatim in the explanation, followed by ` (`. Its meaning
     must be the bracket text.
   * The bracket text is short (4–18 words), concrete, and contains no further jargon.
4. **Faithfulness.**
   * Never add a diagnosis, cause, treatment, prognosis, number, or body side that is not in the report.
   * Keep negation: "no bleeding" must never become "bleeding".
   * Keep uncertainty: map *suggestive of / likely / possibility of / suspicious for* to
     "suggests", "likely", "may be", "raises the possibility of". Do not overstate or understate.
   * Keep every score and measurement that the impression relies on (CORADS, CT severity score,
     sizes in mm/cm, % involvement).
   * Keep laterality (right, left, both sides).
5. **Language.** Second person ("your lungs"). The text outside brackets should read at about a
   grade 6–8 level: short sentences, everyday words, calm and neutral tone, no alarm and no false reassurance.
6. **Privacy.** No names, dates, hospital names or doctor names.
7. **Urgency label.** This is a field in the record only; never mention it in the text.
   * `routine`: normal study, or only incidental or chronic findings.
   * `follow_up`: findings needing further tests or a doctor's review.
   * `prompt`: acute findings such as acute infarct, bleed, fracture, typical COVID-19 with
     moderate or severe score, large effusion, mass, or obstruction.
