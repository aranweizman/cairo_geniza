"""
synthetic_ocr_generator_v3.py
=============================
High-SIGNAL augmentation generator (as opposed to v2, which is faithful to the
real OCR error distribution). The goal here is to pack in as much *structured,
recoverable* error variety as possible — to strengthen the training signal for
specific patterns — WITHOUT pushing lines past the point where the clean
reference can no longer be recovered.

Error types (all learned from real train pairs, then boosted):
  * letter confusion   — full per-character confusion matrix (weights flattened
                         so rare-but-real swaps still appear often)
  * char deletion / insertion
  * adjacent-letter TRANSPOSITION (swap) — common, high-signal OCR/scribal error
  * word MERGE  (drop a space -> two words join)
  * word SPLIT  (insert a space -> one word breaks)
  * burst clustering (errors cluster, like real OCR damage)

Three generation MODES give both clean single-pattern examples and hard mixed
ones (strong for teaching individual patterns):
  * "sub"   : letter-confusion + transposition heavy   (teaches the char mapping)
  * "seg"   : merge/split heavy                         (teaches word boundaries)
  * "mixed" : everything at once                        (realistic hard cases)

RECOVERABILITY GUARD: every emitted pair must satisfy
    0.03 <= CER <= MAX_CER   and   0.60 <= len(ocr)/len(ref) <= 1.70
so the reference is always reconstructable. Raising MAX_CER past ~0.45 is not
recommended — beyond that the correction task becomes underdetermined.

Run:
    python synthetic_ocr_generator_v3.py
Output:
    synthetic_pairs_v3.csv     (does NOT overwrite your v2 synthetic_pairs.csv)
"""

import csv, re, random, statistics, sys
from collections import defaultdict, Counter

try:
    from rapidfuzz.distance import Levenshtein
except ImportError:
    sys.exit("Missing dependency. Run:  pip install rapidfuzz")

# ── Config ─────────────────────────────────────────────────────────────────────
PAIRS_CSV  = "ocr_dataset/final/aligned_pairs.csv"
OUTPUT_CSV = "synthetic_pairs_v3.csv"
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

USABLE_CER = 0.64      # real pairs below this are genuine OCR errors (stats source)
N_TARGET   = 40000     # how many synthetic pairs to emit
MIN_LEN    = 8         # source lines shorter than this can't carry word errors
MAX_CER    = 0.45      # recoverability ceiling (do not raise much above this)
LEN_RATIO  = (0.60, 1.70)

BURST_BOOST = 3.4
BURST_DECAY = 0.40
SUB_ALPHA   = 0.5      # <1 flattens confusion weights so rare swaps still appear

# Mode -> per-op multipliers {sub, del, ins, merge, split, trans} and target CER.
MODES = {
    "sub":   (dict(sub=1.8, dele=0.4, ins=0.4, merge=0.3, split=0.3, trans=1.6), 0.18),
    "seg":   (dict(sub=0.5, dele=0.4, ins=0.4, merge=2.6, split=2.2, trans=0.3), 0.20),
    "mixed": (dict(sub=1.3, dele=1.0, ins=0.8, merge=1.3, split=1.1, trans=0.9), 0.28),
}
MODE_WEIGHTS = {"sub": 0.40, "seg": 0.25, "mixed": 0.35}

# ── Cleaning (matches training + v2) ───────────────────────────────────────────
_PATTERNS = [re.compile(p) for p in
             [r'[֑-ׇ]', r'[̀-ͯ]', r'[׳״]', r'[()[\]]', r'[؀-ۿ]', r'[/…‥]', r'[079]']]
_WS = re.compile(r'\s+')
def clean(t):
    for p in _PATTERNS:
        t = p.sub('', t)
    return _WS.sub(' ', t).strip()

def cer(h, r):
    return Levenshtein.distance(h, r) / len(r) if r else 0.0

# ── Learn the error model from real train pairs (train only) ───────────────────
print("Learning error model from real train pairs...")
char_freq  = defaultdict(int)
sub_counts = defaultdict(lambda: defaultdict(int))
del_counts = defaultdict(int)
ins_counts = defaultdict(int)
space_total = space_del = space_ins = 0
all_refs = []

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
        if not (ref and ocr) or c >= USABLE_CER:
            continue
        for ch in ref:
            char_freq[ch] += 1
            if ch == " ":
                space_total += 1
        for op in Levenshtein.editops(ref, ocr):
            if op.tag == "replace":
                sub_counts[ref[op.src_pos]][ocr[op.dest_pos]] += 1
            elif op.tag == "delete":
                if ref[op.src_pos] == " ":
                    space_del += 1
                else:
                    del_counts[ref[op.src_pos]] += 1
            elif op.tag == "insert":
                if ocr[op.dest_pos] == " ":
                    space_ins += 1
                else:
                    ins_counts[ocr[op.dest_pos]] += 1

# per-character probabilities
p_sub, sub_targets, sub_w = {}, {}, {}
for rc, tg in sub_counts.items():
    freq = char_freq.get(rc, 1)
    p_sub[rc] = sum(tg.values()) / freq
    sub_targets[rc] = list(tg.keys())
    sub_w[rc] = [w ** SUB_ALPHA for w in tg.values()]     # flattened
p_del = {c: n / char_freq.get(c, 1) for c, n in del_counts.items()}
total_letters = max(sum(v for k, v in char_freq.items() if k != " "), 1)
p_ins = sum(ins_counts.values()) / total_letters
ins_chars = list(ins_counts.keys())
ins_w = list(ins_counts.values())
base_merge = (space_del / space_total) if space_total else 0.02   # per space
base_split = (space_ins / total_letters) if total_letters else 0.01  # per letter

print(f"  confusion chars: {len(p_sub)}   base merge/space={base_merge:.3f}  "
      f"base split/char={base_split:.4f}")
source_pool = [s for s in all_refs if len(s) >= MIN_LEN]
print(f"  source ref pool: {len(source_pool):,}")

# ── Corruption ─────────────────────────────────────────────────────────────────
def corrupt(text, intensity, w):
    chars = list(text)
    n = len(chars)
    out, heat = [], 0.0
    for i, ch in enumerate(chars):
        eff = intensity * (1.0 + heat * BURST_BOOST)
        errored = False
        if ch == " ":
            if random.random() < base_merge * w["merge"] * eff:   # word MERGE
                heat = 1.0
                continue
            out.append(ch); heat *= BURST_DECAY; continue
        # deletion
        if random.random() < p_del.get(ch, 0.0) * w["dele"] * eff:
            heat = 1.0
            continue
        # substitution
        if ch in p_sub and random.random() < p_sub[ch] * w["sub"] * eff:
            ch = random.choices(sub_targets[ch], weights=sub_w[ch])[0]
            errored = True
        out.append(ch)
        # word SPLIT (insert a space inside a word)
        if (i + 1 < n and chars[i + 1] != " "
                and random.random() < base_split * w["split"] * eff):
            out.append(" "); errored = True
        # letter insertion
        if ins_chars and random.random() < p_ins * w["ins"] * eff:
            out.append(random.choices(ins_chars, weights=ins_w)[0]); errored = True
        heat = 1.0 if errored else heat * BURST_DECAY
    s = list(_WS.sub(" ", "".join(out)).strip())
    # adjacent-letter TRANSPOSITION pass
    j = 0
    while j < len(s) - 1:
        if s[j] != " " and s[j + 1] != " " and random.random() < 0.03 * w["trans"] * intensity:
            s[j], s[j + 1] = s[j + 1], s[j]
            j += 2
        else:
            j += 1
    return _WS.sub(" ", "".join(s)).strip()

# ── Calibrate intensity per mode to its target CER ─────────────────────────────
def calibrate(sample, w, target, lo=0.05, hi=6.0, iters=26):
    for _ in range(iters):
        mid = (lo + hi) / 2
        m = statistics.mean(cer(corrupt(t, mid, w), t) for t in sample)
        lo, hi = (mid, hi) if m < target else (lo, mid)
    return (lo + hi) / 2

print("Calibrating modes...")
cal = random.sample(source_pool, min(400, len(source_pool)))
mode_intensity = {}
for name, (w, target) in MODES.items():
    inten = calibrate(cal, w, target)
    mode_intensity[name] = inten
    got = statistics.mean(cer(corrupt(t, inten, w), t) for t in cal)
    print(f"  {name:6s} target={target:.2f} intensity={inten:.3f} achieved≈{got:.3f}")

# ── Generate ───────────────────────────────────────────────────────────────────
print("\nGenerating...")
mode_names = list(MODES.keys())
mode_wts   = [MODE_WEIGHTS[m] for m in mode_names]
rows, attempts = [], 0
while len(rows) < N_TARGET and attempts < N_TARGET * 8:
    attempts += 1
    ref = random.choice(source_pool)
    mode = random.choices(mode_names, weights=mode_wts)[0]
    w, _ = MODES[mode]
    corrupted = corrupt(ref, mode_intensity[mode], w)
    if corrupted == ref or len(corrupted) < 3:
        continue
    c = cer(corrupted, ref)
    ratio = len(corrupted) / len(ref)
    if 0.03 <= c <= MAX_CER and LEN_RATIO[0] <= ratio <= LEN_RATIO[1]:
        rows.append({"ocr_line": corrupted, "ref_line": ref, "line_cer": round(c, 6),
                     "fragment_id": "SYNTHETIC", "doc_type": "synthetic",
                     "noise_level": mode})

print(f"  emitted {len(rows):,} pairs in {attempts:,} attempts")

# ── Report error-type mix + CER ────────────────────────────────────────────────
sample = random.sample(rows, min(4000, len(rows)))
subs = dels = ins = 0
merges = splits = 0
for r in sample:
    ocr, ref = r["ocr_line"], r["ref_line"]
    for op in Levenshtein.editops(ref, ocr):
        if op.tag == "replace": subs += 1
        elif op.tag == "delete": dels += 1
        elif op.tag == "insert": ins += 1
    ds = ref.count(" ") - ocr.count(" ")
    if ds > 0: merges += ds          # ref had more spaces -> words merged
    elif ds < 0: splits += -ds       # ocr has more spaces -> words split
tot = max(subs + dels + ins, 1)
cers = [r["line_cer"] for r in rows]
print(f"  edit mix: sub={subs/tot:.0%} del={dels/tot:.0%} ins={ins/tot:.0%}")
print(f"  word-boundary errors in sample: merges={merges} splits={splits}")
print(f"  CER mean={statistics.mean(cers):.3f} median={statistics.median(cers):.3f} "
      f"max={max(cers):.3f}")
print(f"  mode mix: {dict(Counter(r['noise_level'] for r in rows))}")

# ── Save ───────────────────────────────────────────────────────────────────────
fields = ["ocr_line", "ref_line", "line_cer", "fragment_id", "doc_type", "noise_level"]
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    wtr = csv.DictWriter(f, fieldnames=fields)
    wtr.writeheader(); wtr.writerows(rows)
print(f"\nSaved {len(rows):,} pairs -> {OUTPUT_CSV}")
