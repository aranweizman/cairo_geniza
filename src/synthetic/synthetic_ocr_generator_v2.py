"""
synthetic_ocr_generator_v2.py
=============================
Improved synthetic OCR corruption. Fixes the four realism gaps that
validate_synthetic.py flags in v1:

  1. Edit-mix off (v1 over-deletes) ..... recompute the FULL per-character
     confusion matrix from the real pairs, so every letter can be mis-read as
     another letter (v1 covered only 13 chars from a 30-row top list).
  2. Burstiness off (v1 errors too isolated) ... a "damage heat" model boosts
     the error probability of characters adjacent to an error, producing the
     clustered multi-char bursts real OCR shows.
  3. CER shape off (v1 was even thirds) ... draw each pair's target CER band
     from the REAL CER histogram, so ~half the pairs are easy (<10%) like reality.
  4. Length skew (v1 sourced only short excluded lines) ... draw clean source
     lines from the full TRAIN reference pool, matching the real length spread.

Also fixes the leakage noted in the audit: all statistics are computed from the
TRAIN split only (v1 read error tables that were tallied over all splits).

Usage:
    python synthetic_ocr_generator_v2.py
Then re-check:
    python validate_synthetic.py

Output:
    synthetic_pairs.csv   (same schema v1 wrote; overwrites it)
"""

import csv, re, random, statistics, sys
from collections import defaultdict, Counter

try:
    from rapidfuzz.distance import Levenshtein
except ImportError:
    sys.exit("Missing dependency. Run:  pip install rapidfuzz")

# ── Paths / config ─────────────────────────────────────────────────────────────
PAIRS_CSV  = "ocr_dataset/final/aligned_pairs.csv"
OUTPUT_CSV = "synthetic_pairs.csv"
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

USABLE_CER   = 0.64     # real pairs below this are genuine OCR errors (stats source)
N_TARGET     = 31000    # how many synthetic pairs to emit
MIN_LEN      = 5        # skip very short source lines
SOURCE_POOL  = "all"    # "all" = full train refs (representative length);
                        # "excluded" = only high-CER excluded refs (v1 behaviour)

# Burst model — tuned to match the real error-run-length distribution.
BURST_BOOST = 3.4       # how strongly an error inflates neighbours' error prob
BURST_DECAY = 0.40      # how fast the boost fades (per clean char)
INS_BOOST   = 2.3       # lifts insertion share to match real (~13% of edits)

# Target-CER bands and their weights, taken from the REAL usable CER histogram
# (0-10:48% 10-20:24% 20-30:13% 30-40:6.6% 40-50:4% 50-64:4.5%). We cap at 0.55
# so pairs stay clearly "correctable" rather than misaligned.
BANDS = [
    ((0.02, 0.10), 0.48),
    ((0.10, 0.20), 0.24),
    ((0.20, 0.30), 0.13),
    ((0.30, 0.40), 0.07),
    ((0.40, 0.55), 0.08),
]

# ── Cleaning (matches training + v1) ───────────────────────────────────────────
_PATTERNS = [
    re.compile(r'[֑-ׇ]'), re.compile(r'[̀-ͯ]'), re.compile(r'[׳״]'),
    re.compile(r'[()[\]]'), re.compile(r'[؀-ۿ]'), re.compile(r'[/…‥]'),
    re.compile(r'[079]'),
]
_WS = re.compile(r'\s+')
def clean(text):
    for p in _PATTERNS:
        text = p.sub('', text)
    return _WS.sub(' ', text).strip()

def cer(hyp, ref):
    return Levenshtein.distance(hyp, ref) / len(ref) if ref else 0.0

# ── Learn the noise model from the REAL train pairs ────────────────────────────
print("Learning error model from real train pairs (train split only)...")
char_freq   = defaultdict(int)
sub_counts  = defaultdict(lambda: defaultdict(int))   # full confusion matrix
del_counts  = defaultdict(int)
ins_counts  = defaultdict(int)
all_refs, excluded_refs = [], []

with open(PAIRS_CSV, encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        if r.get("split") != "train":
            continue
        ref = clean(r.get("ref_line", "").strip())
        ocr = clean(r.get("ocr_line", "").strip())
        if ref:
            all_refs.append(ref)
        try:
            c = float(r["line_cer"])
        except (KeyError, ValueError):
            continue
        if ref and c >= USABLE_CER:
            excluded_refs.append(ref)
        # tally confusion stats only on genuine (usable) OCR errors
        if not (ref and ocr) or c >= USABLE_CER:
            continue
        for ch in ref:
            char_freq[ch] += 1
        for op in Levenshtein.editops(ref, ocr):
            if op.tag == "replace":
                sub_counts[ref[op.src_pos]][ocr[op.dest_pos]] += 1
            elif op.tag == "delete":
                del_counts[ref[op.src_pos]] += 1
            elif op.tag == "insert":
                ins_counts[ocr[op.dest_pos]] += 1

# per-character probabilities
p_sub, sub_targets, sub_weights = {}, {}, {}
for rc, tgts in sub_counts.items():
    freq = char_freq.get(rc, 1)
    p_sub[rc] = sum(tgts.values()) / freq
    sub_targets[rc] = list(tgts.keys())
    sub_weights[rc] = list(tgts.values())
p_del = {c: n / char_freq.get(c, 1) for c, n in del_counts.items()}
total_chars = max(sum(char_freq.values()), 1)
p_ins = sum(ins_counts.values()) / total_chars
ins_chars   = list(ins_counts.keys())
ins_weights = list(ins_counts.values())

print(f"  chars covered by substitution model : {len(p_sub)} (v1 had 13)")
print(f"  base insertion rate                 : {p_ins:.4f}")
print(f"  train refs available                : {len(all_refs):,}  "
      f"(excluded high-CER: {len(excluded_refs):,})")

source_pool = all_refs if SOURCE_POOL == "all" else excluded_refs
source_pool = [s for s in source_pool if len(s) >= MIN_LEN]

# ── Corruption with burst clustering ───────────────────────────────────────────
def corrupt_line(text, scale):
    out, heat = [], 0.0
    for ch in text:
        eff = scale * (1.0 + heat * BURST_BOOST)
        errored = False
        # deletion
        if random.random() < p_del.get(ch, 0.0) * eff:
            heat = 1.0
            continue
        # substitution
        if ch in p_sub and random.random() < p_sub[ch] * eff:
            ch = random.choices(sub_targets[ch], weights=sub_weights[ch])[0]
            errored = True
        out.append(ch)
        # insertion after this char
        if ins_chars and random.random() < p_ins * INS_BOOST * eff:
            out.append(random.choices(ins_chars, weights=ins_weights)[0])
            errored = True
        heat = 1.0 if errored else heat * BURST_DECAY
    return _WS.sub(' ', ''.join(out)).strip()

# ── Calibrate a scale for each target band ─────────────────────────────────────
def calibrate(sample, target, lo=0.01, hi=25.0, iters=28):
    for _ in range(iters):
        mid = (lo + hi) / 2
        m = statistics.mean(cer(corrupt_line(t, mid), t) for t in sample)
        lo, hi = (mid, hi) if m < target else (lo, mid)
    return (lo + hi) / 2

print("Calibrating scale per CER band...")
cal_sample = random.sample(source_pool, min(500, len(source_pool)))
band_scale = []
for (blo, bhi), w in BANDS:
    center = (blo + bhi) / 2
    s = calibrate(cal_sample, center)
    band_scale.append(((blo, bhi), w, s, center))
    print(f"  band {blo:.2f}-{bhi:.2f} (w={w:.2f})  scale={s:.3f}")

bands_only  = [b for b in band_scale]
band_weights = [b[1] for b in band_scale]

# ── Generate ───────────────────────────────────────────────────────────────────
print("\nGenerating synthetic pairs...")
rows = []
attempts = 0
while len(rows) < N_TARGET and attempts < N_TARGET * 6:
    attempts += 1
    ref = random.choice(source_pool)
    (blo, bhi), _w, scale, _center = random.choices(bands_only, weights=band_weights)[0]
    made = False
    for _ in range(3):
        corrupted = corrupt_line(ref, scale)
        c = cer(corrupted, ref)
        if blo <= c <= bhi and corrupted != ref and len(corrupted) >= 3:
            band_label = "low" if bhi <= 0.10 else "medium" if bhi <= 0.30 else "high"
            rows.append({
                "ocr_line": corrupted, "ref_line": ref, "line_cer": round(c, 6),
                "split": "train", "fragment_id": "SYNTHETIC",
                "doc_type": "synthetic", "noise_level": band_label,
            })
            made = True
            break
    # if it never landed in-band, keep the last try if it's at least a valid error
    if not made and corrupted != ref and 0.01 <= c <= 0.60 and len(corrupted) >= 3:
        rows.append({
            "ocr_line": corrupted, "ref_line": ref, "line_cer": round(c, 6),
            "split": "train", "fragment_id": "SYNTHETIC",
            "doc_type": "synthetic", "noise_level": "spill",
        })

print(f"  generated {len(rows):,} pairs in {attempts:,} attempts")

# ── Report distribution ────────────────────────────────────────────────────────
cers = [r["line_cer"] for r in rows]
print(f"  CER mean={statistics.mean(cers):.3f} median={statistics.median(cers):.3f}")
print(f"  noise-level mix: {dict(Counter(r['noise_level'] for r in rows))}")

# ── Save ───────────────────────────────────────────────────────────────────────
fields = ["ocr_line", "ref_line", "line_cer", "split",
          "fragment_id", "doc_type", "noise_level"]
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f"\nSaved {len(rows):,} synthetic pairs -> {OUTPUT_CSV}")
