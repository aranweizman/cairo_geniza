# Cairo Genizah Judeo-Arabic OCR Post-Correction

Post-OCR error correction for Cairo Genizah Judeo-Arabic fragments. We align
MiDRASH OCR output to Princeton Geniza Project (PGP) expert transcriptions and
train / prompt models to correct the OCR. The pipeline covers data alignment,
manual quality review, synthetic data generation, model training (ByT5 and a
JABERT encoder-decoder), and training-free LLM post-correction, plus the paper
and its figures.

See `paper/main.pdf` for the full write-up.

## Repository layout

```
paper/                     LaTeX source, figures, and compiled PDF of the write-up
src/
  preprocessing/           Alignment and dataset construction
    build_ocr_dataset.py     Fragment matching (shelfmark normalization) + assembly
    rebuild_ocr.py           Correct recto/verso page selection per fragment
    pipeline.py              Text cleaning + line-level DP (edit-distance) alignment, per-pair CER
    anchor_rescue.py         Anchor-and-slice recovery for fragments DP fails on
    merge_rescue.py          Merge rescued pairs back into the main dataset
  review/                  Manual alignment-quality review tooling
    sample_review.py         Sample pairs across fragments for inspection
    build_review_html.py     Interactive HTML viewer (OCR vs reference, CER)
    build_ocr_review*.py     Successive versions of the review / error-analysis report
  synthetic/               Synthetic (OCR, reference) pair generation
    synthetic_ocr_generator.py     v1 (reads ocr_eval_data.json error stats)
    synthetic_ocr_generator_v2.py  Distribution-faithful (full confusion matrix, burst clustering)
    synthetic_ocr_generator_v3.py  High-signal (word merge/split, transpositions, modes)
    validate_synthetic.py          Compare synthetic vs real error distributions
  byt5/                    ByT5 fine-tuning across the full run progression (see paper Sec. 3-4)
    01_training.ipynb        Runs 1-9: unfiltered baseline, filtering, stability fixes,
                             previous-line context, oversampling, per-token loss weighting
    01_training_2.ipynb      Runs 10-12, stratified error analysis, exploratory JABERT
                             reranking / warm-start experiments (see also src/jabert)
  jabert/                  JABERT encoder-decoder experiments (auxiliary; see paper App. B)
    train.py, dataset.py, evaluate.py, gpu_history.py
    jabert_ocr_kaggle.ipynb, jabert_ocr_colab.ipynb
  llm_postcorrection/      Training-free LLM post-correction + evaluation
    gemini_ocr_correct.py    Harness: --provider gemini|anthropic, fragment-level correction,
                             line-level CER/WER, stratification, divergence audit
    rescore_llm_on_high.py   Re-score cached outputs on aligned_pairs_high (corpus-level)
  paper-figures/           Figure generation for the paper
    plot_llm_appendix.py, render_hebrew_figures.py
  metadata/                Corpus metadata enrichment and EDA
reports/                   Generated result summaries, plots, and audit files
```

## Data (not tracked)

Large / regenerable files are git-ignored (see `.gitignore`): aligned pair CSVs
(`aligned_pairs.csv`, `aligned_pairs_high.csv`), synthetic sets
(`synthetic_pairs*.csv`), error statistics (`ocr_eval_data.json`), model
checkpoints, and LLM evaluation caches (`gemini_eval/`, `*.jsonl`). The scripts
regenerate these from the source OCR and PGP transcriptions.

`src/byt5` expects these same CSVs on Google Drive instead, under
`GenizaProject/data/` (e.g. `aligned_pairs.csv`, `aligned_pairs_high.csv`,
`synthetic_pairs.csv`), and writes each run's checkpoints, saved model, and
`test_results.json` to `GenizaProject/models/<experiment_name>/`.

## Setup

```
pip install -r requirements.txt
# For JABERT training (src/jabert) also: pip install transformers datasets torch accelerate jiwer
```

LLM post-correction needs `GEMINI_API_KEY` or `ANTHROPIC_API_KEY`
(see `src/llm_postcorrection/gemini_ocr_correct.py`).

`src/byt5`'s notebooks are Google Colab notebooks, not local scripts: they
expect Google Drive mounted at `/content/drive`, a Colab secret named
`HF_TOKEN` (Hugging Face access token), and a GPU runtime. They don't run via
the `pip install -r requirements.txt` flow above.

## Pipeline order

1. `src/preprocessing` -> build aligned pairs.
2. `src/review` -> inspect alignment quality (motivates confidence filtering).
3. `src/synthetic` -> optional augmentation.
4. `src/byt5` -> ByT5 fine-tuning (Runs 1-12); `src/jabert` for the JABERT variant.
5. `src/llm_postcorrection` -> training-free LLM comparison.
6. `src/paper-figures` -> regenerate the paper's figures.

`src/metadata` is a supporting step (corpus EDA) rather than part of the
linear pipeline above.
