"""
synthetic_ocr_generator.py
==========================
Generates synthetic OCR-corrupted training pairs from clean Princeton
reference lines, using real OCR error statistics from ocr_eval_data.json.

Usage:
    python synthetic_ocr_generator.py

Output:
    synthetic_pairs.csv  — same schema as aligned_pairs.csv, split='train'
"""

import json, csv, re, random
import statistics
from collections import defaultdict
from rapidfuzz.distance import Levenshtein

# ── Paths ─────────────────────────────────────────────────────────────────────
EVAL_JSON   = 'ocr_eval_data.json'
PAIRS_CSV   = 'ocr_dataset/final/aligned_pairs.csv'
OUTPUT_CSV  = 'synthetic_pairs.csv'

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# ── Character cleaning (matches training notebook Cell 5) ──────────────────
_NIQQUD        = re.compile(r'[֑-ׇ]')
_GERESH        = re.compile(r'[׳״]')
_COMBINING     = re.compile(r'[̀-ͯ]')
_BRACKETS      = re.compile(r'[()[\]]')
_ARABIC_SCRIPT = re.compile(r'[؀-ۿ]')
_MISC          = re.compile(r'[/…‥]')
_BAD_DIGITS    = re.compile(r'[079]')
_WHITESPACE    = re.compile(r'\s+')

def clean(text):
    text = _NIQQUD.sub('', text)
    text = _COMBINING.sub('', text)
    text = _GERESH.sub('', text)
    text = _BRACKETS.sub('', text)
    text = _ARABIC_SCRIPT.sub('', text)
    text = _MISC.sub('', text)
    text = _BAD_DIGITS.sub('', text)
    return _WHITESPACE.sub(' ', text).strip()

# ── CER helper ────────────────────────────────────────────────────────────────
def cer(hyp, ref):
    if not ref:
        return 0.0
    return Levenshtein.distance(hyp, ref) / len(ref)

# ── Load error statistics ─────────────────────────────────────────────────────
print("Loading error statistics...")
with open(EVAL_JSON) as f:
    data = json.load(f)

# ── Compute character frequencies from training ref_lines ────────────────────
print("Computing character frequencies from training data...")
char_freq = defaultdict(int)
excluded_refs = []   # clean ref_lines from high-CER excluded train pairs

with open(PAIRS_CSV, encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        if row['split'] != 'train':
            continue
        ref = clean(row['ref_line'].strip())
        for c in ref:
            char_freq[c] += 1
        if float(row['line_cer']) >= 0.64 and ref:
            excluded_refs.append(ref)

print(f"  Excluded high-CER train refs: {len(excluded_refs):,}")
total_chars = sum(char_freq.values())

# ── Build substitution table ──────────────────────────────────────────────────
# sub_table[ref_char] = {'base_prob': float, 'targets': [...], 'weights': [...]}
sub_counts = defaultdict(lambda: defaultdict(int))
for item in data['top_substitutions']:
    sub_counts[item['ref_char']][item['ocr_char']] += item['count']

sub_table = {}
for rc, targets in sub_counts.items():
    freq = char_freq.get(rc, 1)
    total_sub = sum(targets.values())
    sub_table[rc] = {
        'base_prob': total_sub / freq,
        'targets':   list(targets.keys()),
        'weights':   list(targets.values()),
    }

# ── Build deletion table ──────────────────────────────────────────────────────
# del_table[char] = base deletion probability
del_table = {}
for item in data['top_deletions']:
    c = item['char']
    freq = char_freq.get(c, 1)
    del_table[c] = item['count'] / freq

# ── Build insertion table ─────────────────────────────────────────────────────
ins_chars   = [item['char']  for item in data['top_insertions']]
ins_weights = [item['count'] for item in data['top_insertions']]
base_ins_rate = sum(ins_weights) / total_chars

# ── Core corruption function ──────────────────────────────────────────────────
def corrupt_line(text, scale=1.0):
    """
    Apply OCR-realistic noise to `text` with all probabilities multiplied by
    `scale`. Returns the corrupted string.

    scale=1.0  → base error rates from the corpus (~5-8% CER)
    scale=2.0  → roughly 2x more errors
    scale=4.0  → high noise level
    """
    result = []
    for char in text:
        # ── Deletion ──────────────────────────────────────────────────────
        del_prob = del_table.get(char, 0.0) * scale
        if random.random() < del_prob:
            continue   # character is dropped

        # ── Substitution ──────────────────────────────────────────────────
        if char in sub_table:
            sub_entry = sub_table[char]
            if random.random() < sub_entry['base_prob'] * scale:
                char = random.choices(sub_entry['targets'],
                                      weights=sub_entry['weights'])[0]
        result.append(char)

        # ── Insertion after this character ────────────────────────────────
        if random.random() < base_ins_rate * scale:
            ins = random.choices(ins_chars, weights=ins_weights)[0]
            result.append(ins)

    # Collapse any double spaces produced by deletions
    corrupted = re.sub(r'\s+', ' ', ''.join(result)).strip()
    return corrupted

# ── Calibrate scale to hit a target CER ──────────────────────────────────────
def calibrate_scale(sample_texts, target_cer, lo=0.01, hi=20.0, iterations=30):
    """
    Binary-search for the scale factor that produces the target_cer
    on a sample of texts.
    """
    for _ in range(iterations):
        mid = (lo + hi) / 2.0
        cers = [cer(corrupt_line(t, mid), t) for t in sample_texts]
        achieved = statistics.mean(cers)
        if achieved < target_cer:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0

# ── Calibrate three noise levels ──────────────────────────────────────────────
print("Calibrating noise levels...")
sample = random.sample(excluded_refs, min(500, len(excluded_refs)))

# Three target CER ranges (center points)
LEVELS = [
    ('low',    0.07),   # targets 0.00-0.15 bucket
    ('medium', 0.20),   # targets 0.15-0.30 bucket
    ('high',   0.38),   # targets 0.30-0.50 bucket
]

scales = {}
for name, target in LEVELS:
    s = calibrate_scale(sample, target)
    achieved = statistics.mean([cer(corrupt_line(t, s), t) for t in sample])
    scales[name] = s
    print(f"  {name:8s}: target={target:.2f}, scale={s:.3f}, achieved≈{achieved:.3f}")

# ── Generate synthetic pairs ──────────────────────────────────────────────────
print("\nGenerating synthetic pairs...")

rows = []
skipped = 0

for ref in excluded_refs:
    if len(ref) < 5:          # skip very short lines
        skipped += 1
        continue

    for level_name, scale in scales.items():
        for attempt in range(3):   # up to 3 tries to land in target range
            corrupted = corrupt_line(ref, scale)
            c = cer(corrupted, ref)

            # Accept if CER is meaningful and not too high
            if 0.01 <= c <= 0.60 and corrupted != ref and len(corrupted) >= 3:
                rows.append({
                    'ocr_line':    corrupted,
                    'ref_line':    ref,
                    'line_cer':    round(c, 6),
                    'split':       'train',
                    'fragment_id': 'SYNTHETIC',
                    'doc_type':    'synthetic',
                    'noise_level': level_name,
                })
                break

print(f"  Generated: {len(rows):,} synthetic pairs")
print(f"  Skipped (too short): {skipped}")

# ── CER distribution of generated data ───────────────────────────────────────
cers = [r['line_cer'] for r in rows]
print(f"\n  Mean CER:   {statistics.mean(cers):.4f}")
print(f"  Median CER: {statistics.median(cers):.4f}")
for lo, hi in [(0,.1),(.1,.2),(.2,.3),(.3,.4),(.4,.6)]:
    n = sum(1 for c in cers if lo <= c < hi)
    print(f"  [{lo:.1f}–{hi:.1f}): {n:,}  ({100*n/len(cers):.1f}%)")

# ── Save ──────────────────────────────────────────────────────────────────────
fieldnames = ['ocr_line','ref_line','line_cer','split','fragment_id','doc_type','noise_level']
with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"\n✅  Saved {len(rows):,} synthetic pairs → {OUTPUT_CSV}")
print("   Merge with aligned_pairs.csv (drop 'noise_level' or keep for analysis).")
