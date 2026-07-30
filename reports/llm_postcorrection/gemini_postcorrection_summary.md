# Gemini as an OCR Post-Corrector for Judeo-Arabic Geniza Text — Method & Results

## Goal

Test what a **free, no-cost Gemini model** (`gemini-flash-lite-latest`) can do when
used to automatically correct OCR errors in Judeo-Arabic manuscripts from the
Cairo Geniza. The raw OCR comes from the National Library of Israel; the gold
reference is the corrected transcription from the Princeton Geniza Project (PGP).

## Evaluation design

We reused the existing fragment-level train/test split (no fragment appears in
more than one split). Correction and scoring were deliberately separated:

- **Fragment-level correction.** Each test fragment is sent to the model as one
  numbered block, so the model can use whole-document context.
- **Line-level scoring.** The numbered output is split back into lines and scored
  1:1 against the PGP reference.

Metrics are Character Error Rate (CER) and Word Error Rate (WER). The baseline is
**raw OCR** — the bar the model must beat. We also report the **worsened rate**
(share of lines the model made *worse*), a 95% bootstrap confidence interval on
the CER change, and a breakdown by OCR difficulty. Scoring was restricted to
genuinely aligned pairs (raw CER < 0.64); pairs above that are misalignments
where the reference is different content and no corrector could succeed. Only
real test data was used; synthetic data was never involved. Decoding was
deterministic (temperature 0).

## How we arrived at the final prompt (A/B testing)

The prompt was built up in stages, each change kept only if it helped:

1. **Base prompt.** Domain-primed (Arabic language in Hebrew script, medieval
   Geniza documents), with a strict *conservative* instruction — fix clear OCR
   errors, never invent or "improve" wording — and a fixed numbered-line output
   format so lines can be scored 1:1.

2. **A/B test — adding the empirical error analysis.** We compared the base
   prompt against the base prompt plus a **substitution-hint table** built from
   our measured OCR confusion matrix (inverted to "when you see letter X, the
   intended letter is often Y"). On a 40-fragment A/B run the hints **won**:

   | Condition | mean CER | worsened rate |
   |-----------|----------|---------------|
   | Base (no hints) | 0.163 | 23.6% |
   | Base + hints | 0.159 | 17.9% |

   The hints reduced over-correction, so they were kept.

3. **Few-shot examples.** We then added 3 worked correction examples drawn only
   from the **train** split (never test, to avoid leakage).

**Final prompt = conservative base instruction + measured substitution-hint
table + 3 few-shot examples.** This is the configuration used for the full run.

## Final result (full test set)

`gemini-flash-lite-latest`, 402 fragments, **5,685 aligned lines scored**:

| Metric | Raw OCR | Gemini | Δ |
|--------|---------|--------|-----|
| mean CER | 0.148 | 0.157 | **−0.009 (worse)** |
| mean WER | 0.372 | 0.363 | +0.010 (better) |

CER change 95% CI: **[−0.010, −0.007]** — entirely below zero, i.e. a small but
**statistically significant degradation**. Per-line effect: 15.2% improved,
61.5% unchanged, **23.3% worsened**.

By OCR difficulty (raw-CER band):

| Band | n | Raw CER | Gemini | Δ | Worsened% |
|------|---|---------|--------|-----|-----------|
| 0.00–0.10 | 2,754 | 0.041 | 0.048 | −0.008 | 21.8% |
| 0.10–0.30 | 2,101 | 0.178 | 0.187 | −0.010 | 26.1% |
| 0.30+ | 830 | 0.430 | 0.439 | −0.009 | 21.2% |

The model **hurts in every difficulty band** — it does not even recover on the
hardest lines, where post-correction usually has the most to offer.

## Short evaluation

For this task, the free `gemini-flash-lite-latest` model is a **net-negative OCR
post-corrector**: it raises CER at every difficulty level, worsening roughly one
line in four while improving only about one in seven. The pattern is classic
over-correction — the model normalizes and rewrites text that was already
correct, introducing character errors even as it produces slightly more
word-plausible output (WER edges down while CER goes up). Prompt engineering
(the conservative instruction, the measured confusion-table hints, and few-shot
examples) measurably *reduced* the harm but did not remove it.

**Caveats and scope.** This finding is specific to one small, free model. A
larger, paid model could plausibly do better on the same pipeline, since
over-correction typically decreases with model capability — but that is a
hypothesis we did not test here, not a result. Also, some "worsened" lines may
reflect Gemini giving a defensible alternative reading of a manuscript rather
than a true hallucination; a manual audit of the sampled divergences
(`divergence_audit_hints_shot3.csv`) is needed to quantify that split. Finally,
1 of 402 fragments returned a mismatched line count and fell back to raw OCR;
run-to-run variance under temperature 0 was not measured.
