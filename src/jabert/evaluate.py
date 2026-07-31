"""
evaluate.py
-----------
Evaluate a fine-tuned JABERT EncoderDecoder checkpoint on the test split.

Reports:
  - Baseline CER  (raw OCR vs Princeton reference — before correction)
  - Model CER     (model output vs Princeton reference — after correction)
  - CER reduction and % improvement
  - Exact-match rate (lines where model output == reference exactly)
  - Per-document-type breakdown (if doc_type column is present)

Usage
-----
  python evaluate.py \
      --model_dir  ./checkpoints/best_model \
      --data_path  ../ocr_dataset/final/aligned_pairs.csv \
      [--batch_size 32] [--num_beams 4] [--max_length 128]

Output
------
  Prints a summary table.
  Optionally writes a CSV with per-line predictions to --output_csv.
"""

import argparse
import csv
import sys
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer, EncoderDecoderModel

from dataset import OCRDataset, clean_for_tokenizer


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def cer(hypothesis: str, reference: str) -> float:
    """Character Error Rate."""
    try:
        from rapidfuzz.distance import Levenshtein
        d = Levenshtein.distance(hypothesis, reference)
    except ImportError:
        n, m = len(hypothesis), len(reference)
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            prev = dp[:]
            dp[0] = i
            for j in range(1, m + 1):
                dp[j] = min(dp[j] + 1, dp[j-1] + 1,
                            prev[j-1] + (0 if hypothesis[i-1] == reference[j-1] else 1))
        d = dp[m]
    return d / max(len(reference), 1)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(
    model: EncoderDecoderModel,
    tokenizer: BertTokenizer,
    data_path: str,
    batch_size: int,
    num_beams: int,
    max_length: int,
    device: torch.device,
) -> list[dict]:
    """
    Run model on the test split.
    Returns a list of dicts with keys:
      fragment_id, doc_type, ocr_line, ref_line, predicted,
      baseline_cer, model_cer
    """
    model.eval()

    # Load raw test rows (we need fragment_id and doc_type alongside the text)
    raw_rows = []
    with open(data_path, encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['split'] != 'test':
                continue
            if float(row['line_cer']) >= 0.64:
                continue
            ocr = clean_for_tokenizer(row['ocr_line'].strip())
            ref = clean_for_tokenizer(row['ref_line'].strip())
            if ocr and ref:
                raw_rows.append({
                    'fragment_id': row.get('fragment_id', ''),
                    'doc_type':    row.get('doc_type', ''),
                    'ocr':         ocr,
                    'ref':         ref,
                })

    print(f"Test pairs: {len(raw_rows):,}")

    results = []

    for batch_start in range(0, len(raw_rows), batch_size):
        batch = raw_rows[batch_start : batch_start + batch_size]
        ocr_texts = [r['ocr'] for r in batch]

        # Tokenise encoder inputs
        enc = tokenizer(
            ocr_texts,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        input_ids      = enc['input_ids'].to(device)
        attention_mask = enc['attention_mask'].to(device)

        with torch.no_grad():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_beams=num_beams,
                max_new_tokens=max_length,
                forced_eos_token_id=tokenizer.sep_token_id,
                no_repeat_ngram_size=3,
                length_penalty=1.0,
            )

        predicted_texts = tokenizer.batch_decode(generated, skip_special_tokens=True)

        for row, pred in zip(batch, predicted_texts):
            baseline = cer(row['ocr'], row['ref'])
            model_c  = cer(pred,       row['ref'])
            results.append({
                'fragment_id':   row['fragment_id'],
                'doc_type':      row['doc_type'],
                'ocr_line':      row['ocr'],
                'ref_line':      row['ref'],
                'predicted':     pred,
                'baseline_cer':  baseline,
                'model_cer':     model_c,
                'exact_match':   int(pred.strip() == row['ref'].strip()),
            })

        if (batch_start // batch_size) % 10 == 0:
            done = min(batch_start + batch_size, len(raw_rows))
            print(f"  {done:,}/{len(raw_rows):,} …", end='\r')

    print()
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_report(results: list[dict]) -> None:
    baseline_cers = [r['baseline_cer'] for r in results]
    model_cers    = [r['model_cer']    for r in results]
    exact_matches = [r['exact_match']  for r in results]

    mean_baseline = sum(baseline_cers) / len(baseline_cers)
    mean_model    = sum(model_cers)    / len(model_cers)
    improvement   = mean_baseline - mean_model
    pct_improv    = improvement / mean_baseline * 100 if mean_baseline > 0 else 0
    exact_rate    = sum(exact_matches) / len(exact_matches) * 100

    # Count cases where model made things worse
    worse = sum(1 for r in results if r['model_cer'] > r['baseline_cer'])
    better= sum(1 for r in results if r['model_cer'] < r['baseline_cer'])
    same  = sum(1 for r in results if r['model_cer'] == r['baseline_cer'])

    print("\n" + "="*60)
    print("  OCR POST-CORRECTION EVALUATION — TEST SET")
    print("="*60)
    print(f"  Total test pairs        : {len(results):,}")
    print(f"  Baseline CER (raw OCR)  : {mean_baseline:.4f}  ({mean_baseline*100:.2f}%)")
    print(f"  Model CER (after fix)   : {mean_model:.4f}    ({mean_model*100:.2f}%)")
    print(f"  Absolute improvement    : {improvement:.4f}  ({improvement*100:.2f} pp)")
    print(f"  Relative improvement    : {pct_improv:.1f}%")
    print(f"  Exact match rate        : {exact_rate:.1f}%")
    print(f"  Lines improved          : {better:,} ({100*better/len(results):.1f}%)")
    print(f"  Lines unchanged         : {same:,}  ({100*same/len(results):.1f}%)")
    print(f"  Lines made worse        : {worse:,} ({100*worse/len(results):.1f}%)")

    # --- Per CER bucket ---
    print("\n--- Baseline CER buckets ---")
    buckets = [(0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.40), (0.40, 0.64)]
    for lo, hi in buckets:
        subset = [r for r in results if lo <= r['baseline_cer'] < hi]
        if not subset:
            continue
        m_b = sum(r['baseline_cer'] for r in subset) / len(subset)
        m_m = sum(r['model_cer']    for r in subset) / len(subset)
        print(f"  CER {lo:.2f}–{hi:.2f}: n={len(subset):5,}  "
              f"baseline={m_b:.3f}  model={m_m:.3f}  Δ={m_b-m_m:+.3f}")

    # --- Per doc_type ---
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_type[r['doc_type']].append(r)

    if len(by_type) > 1:
        print("\n--- By document type ---")
        for dtype, rows in sorted(by_type.items(), key=lambda x: -len(x[1])):
            m_b = sum(r['baseline_cer'] for r in rows) / len(rows)
            m_m = sum(r['model_cer']    for r in rows) / len(rows)
            print(f"  {dtype[:30]:30s}: n={len(rows):5,}  "
                  f"baseline={m_b:.3f}  model={m_m:.3f}  Δ={m_b-m_m:+.3f}")

    print("="*60 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir',  required=True,
                        help='Path to saved checkpoint (e.g. ./checkpoints/best_model)')
    parser.add_argument('--data_path',  default='../ocr_dataset/final/aligned_pairs.csv')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_beams',  type=int, default=4)
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--output_csv', default=None,
                        help='Optional path to write per-line predictions CSV')
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")

    print("Loading tokenizer and model …")
    tokenizer = BertTokenizer.from_pretrained(args.model_dir)
    model     = EncoderDecoderModel.from_pretrained(args.model_dir).to(device)

    results = run_inference(
        model, tokenizer,
        data_path=args.data_path,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        max_length=args.max_length,
        device=device,
    )

    print_report(results)

    if args.output_csv:
        fieldnames = ['fragment_id', 'doc_type', 'ocr_line', 'ref_line',
                      'predicted', 'baseline_cer', 'model_cer', 'exact_match']
        with open(args.output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"Per-line predictions written to {args.output_csv}")


if __name__ == '__main__':
    main()
