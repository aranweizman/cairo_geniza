# Judeo-Arabic OCR Post-Correction — Noam's contributions

This bundle contains the alignment/synthetic-data/LLM/JABERT work and the merged
paper draft. Folder guide:

## paper/
The full merged LaTeX paper (colleague's ByT5 draft + my additions: the Alignment
subsection, synthetic-data description, MiDRASH-limitations note, brief JABERT/LLM
mentions, a Limitations section, and Appendices A–C with figures).
- `main.tex` — merged source (compiles with pdflatex; colleague's text kept verbatim).
- `main.pdf` — compiled result (6 pages: 3-page body + tables + refs + appendices).
- figures: `outcome_chart.pdf` (colleague's), `llm_comparison_appendix.pdf`,
  `synthetic_validation.png`, `prompt_hebrew_parts.png`, `llm_examples.png`.
- `acl2023.sty`, `acl_natbib.bst`, `bib.bib` — build files.
- To build: put everything in one folder and run pdflatex → bibtex → pdflatex ×2.

## code/
- `synthetic_ocr_generator_v2.py` — distribution-faithful synthetic noise generator
  (produces synthetic_pairs.csv).
- `synthetic_ocr_generator_v3.py` — higher-noise, high-signal variant
  (word merge/split, transpositions; produces synthetic_pairs_v3.csv).
- `validate_synthetic.py` — compares synthetic vs real error distributions.
- `gemini_ocr_correct.py` — LLM post-correction + evaluation harness
  (Gemini/Anthropic via --provider; fragment-level correction, line-level scoring,
  CER/WER, stratification, divergence audit).
- `rescore_llm_on_high.py` — re-scores cached LLM outputs on the aligned_pairs_high
  test set (corpus-level) so numbers match the paper's Tables 1–2.
- `plot_llm_appendix.py`, `render_hebrew_figures.py` — appendix figures.

## data/
- `synthetic_pairs.csv` (31,000 pairs), `synthetic_pairs_v3.csv` (40,000 pairs).

## results/
- `llm_on_high_summary.csv` — the paper-consistent LLM numbers (aligned_pairs_high).
- `summary_*.txt` — per-model evaluation reports (Gemini, Claude Haiku, Claude Sonnet).
- `line_results_claude-sonnet-4-6_hints_shot3.csv` — per-line Sonnet outputs.
- `divergence_audit_claude-sonnet-4-6_hints_shot3.csv` — 60 lines sampled for the
  (still pending) manual hallucination-vs-variant audit.
- `synthetic_validation.png` / `.txt` — synthetic-vs-real validation.

## reports/
- `gemini_postcorrection_summary.md`, `llm_ocr_report.docx` — narrative write-ups of
  the LLM experiments.

Note: the LLM results are single, temperature-0 runs with a fixed few-shot prompt.
Claude Sonnet 4.6 is the only model that beat raw OCR (CER 0.210→0.206; WER
0.424→0.398, beating ByT5 on WER); Haiku was neutral; Gemini Flash-Lite degraded.
