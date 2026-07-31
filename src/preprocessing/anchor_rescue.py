"""
Anchor-and-slice rescue pass: corrected version of the consultant's proposal,
run ONLY against the fragments where the banded-DP line aligner (pipeline.py
step 5) currently produces zero pairs. Goal: find out whether the anchor idea
adds real value as a complementary/fallback method, not whether it should
replace the line aligner.

Bugs fixed relative to the consultant's original script (aligned_pairs_v2.csv):
  1. No multi-page merge on shelfmark -> reads the already best-page-selected,
     one-row-per-fragment cleaned text from ocr_dataset/cleaned/{princeton,ocr}/,
     so there is no page-duplication artifact.
  2. No silent "zero out whole fragment" equality check. Bracket/bidi cleaning
     already happened upstream (pipeline.py clean_princeton/clean_ocr), so the
     shadow track is just a Hebrew-letter filter -- if it drops a token here,
     we just don't get an anchor through that token, we don't discard the
     fragment.
  3. Symmetric sanity gate: rejects slices where the ocr/ref length ratio is
     too extreme in EITHER direction (not just "ocr too long"), so a 1000-word
     ref sliced against a 1-word ocr (seen in v2's T-S 20.4) gets dropped.
  4. CER via rapidfuzz (exact same metric, ~200x faster than pure Python).
"""
import os
import re
import csv
import json
from difflib import SequenceMatcher
from rapidfuzz.distance import Levenshtein

BASE = "ocr_dataset"
CLEANED_REF = os.path.join(BASE, "cleaned", "princeton")
CLEANED_OCR = os.path.join(BASE, "cleaned", "ocr")
MISSING_LIST = os.path.join(BASE, "final", "missing_fragments.json")
OUT_PATH = os.path.join(BASE, "final", "anchor_rescue_pairs.csv")

MIN_ANCHOR_WORDS = 4
MIN_RATIO, MAX_RATIO = 0.2, 4.0   # symmetric sanity gate (consultant's was upper-only)

FINAL_LETTER_MAP = str.maketrans("ךםןףץ", "כמנפצ")
NON_HEB_CHAR = re.compile(r"[^א-ת]")


def shadow_words_for(words):
    """
    Build the shadow (Hebrew-letters-only) form of each word INDIVIDUALLY,
    so the result list is always exactly len(words) long and index i always
    corresponds to words[i]. This is the fix for the bug in the original
    script: building shadow text by stripping the whole joined string and
    re-splitting silently drops any word that's pure punctuation/digits,
    desyncing shadow indices from target indices. Here, a word that strips
    to nothing gets a unique placeholder instead of vanishing -- it simply
    can never match anything, which is the correct behavior (it shouldn't
    anchor on garbage tokens), without breaking position correspondence.
    """
    out = []
    for i, w in enumerate(words):
        s = w.translate(FINAL_LETTER_MAP)
        s = NON_HEB_CHAR.sub("", s)
        out.append(s if s else f"\x00{i}\x00")
    return out


def cer(ref, hyp):
    if not ref:
        return 1.0
    return Levenshtein.distance(hyp, ref) / len(ref)


def extract_slices(ref_text, ocr_text, fragment_id):
    ref_words = ref_text.split()
    ocr_words = ocr_text.split()
    ref_shadow = shadow_words_for(ref_words)
    ocr_shadow = shadow_words_for(ocr_words)
    assert len(ref_shadow) == len(ref_words) and len(ocr_shadow) == len(ocr_words)

    matcher = SequenceMatcher(None, ref_shadow, ocr_shadow, autojunk=False)
    blocks = [b for b in matcher.get_matching_blocks() if b.size >= MIN_ANCHOR_WORDS]

    if not blocks:
        return []

    # shadow[i] corresponds exactly to words[i] (guaranteed by shadow_words_for),
    # so it's safe to slice the target word lists with the same cursor positions
    # found in the shadow-space matching blocks.
    pairs = []
    r_cursor, o_cursor = 0, 0
    for idx, blk in enumerate(blocks + [None]):
        r_end = blk.a if blk else len(ref_words)
        o_end = blk.b if blk else len(ocr_words)
        ref_slice = " ".join(ref_words[r_cursor:r_end]).strip()
        ocr_slice = " ".join(ocr_words[o_cursor:o_end]).strip()

        if ref_slice and ocr_slice:
            ratio = len(ocr_slice) / max(len(ref_slice), 1)
            if MIN_RATIO <= ratio <= MAX_RATIO:
                c = cer(ref_slice, ocr_slice)
                conf = "high" if c < 0.2 else ("medium" if c < 0.5 else "low")
                pairs.append({
                    "fragment_id": fragment_id,
                    "slice_id": f"{fragment_id}_slice_{idx:03d}",
                    "ocr_line": ocr_slice,
                    "ref_line": ref_slice,
                    "line_cer": round(c, 4),
                    "alignment_confidence": conf,
                })
        if blk:
            r_cursor, o_cursor = blk.a + blk.size, blk.b + blk.size

    return pairs


def main():
    with open(MISSING_LIST, encoding="utf-8") as f:
        missing = json.load(f)

    print(f"Attempting anchor-rescue on {len(missing)} fragments with zero DP-aligned pairs...")

    rescued_fragments = 0
    total_pairs = 0
    rows = []
    skipped_no_shadow_overlap = 0

    for fid in missing:
        ref_path = os.path.join(CLEANED_REF, fid + ".txt")
        ocr_path = os.path.join(CLEANED_OCR, fid + ".txt")
        if not (os.path.exists(ref_path) and os.path.exists(ocr_path)):
            continue
        ref_text = open(ref_path, encoding="utf-8").read().replace("\n", " ")
        ocr_text = open(ocr_path, encoding="utf-8").read().replace("\n", " ")
        ref_text = re.sub(r"\s+", " ", ref_text).strip()
        ocr_text = re.sub(r"\s+", " ", ocr_text).strip()

        pairs = extract_slices(ref_text, ocr_text, fid)
        if pairs:
            rescued_fragments += 1
            total_pairs += len(pairs)
            rows.extend(pairs)
        else:
            skipped_no_shadow_overlap += 1

    with open(OUT_PATH, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["fragment_id", "slice_id", "ocr_line", "ref_line",
                                           "line_cer", "alignment_confidence"])
        w.writeheader()
        w.writerows(rows)

    print(f"Rescued {rescued_fragments}/{len(missing)} fragments")
    print(f"Total new pairs: {total_pairs}")
    print(f"Fragments with no usable anchors at all: {skipped_no_shadow_overlap}")
    if rows:
        from collections import Counter
        conf = Counter(r["alignment_confidence"] for r in rows)
        print(f"Confidence breakdown: {dict(conf)}")
        cers = [r["line_cer"] for r in rows]
        print(f"CER mean: {sum(cers)/len(cers):.4f}  median: {sorted(cers)[len(cers)//2]:.4f}")


if __name__ == "__main__":
    main()
