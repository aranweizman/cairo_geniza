"""
validate_synthetic.py
=====================
Standalone validation of synthetic OCR pairs against REAL OCR errors.

Answers one question: does synthetic_pairs.csv look like real OCR output?
It compares the real (usable) OCR-vs-reference pairs to the synthetic pairs on
four axes that a character-level noise model tends to get wrong:

  1. CER distribution        - is the difficulty shape right? (real is right-skewed)
  2. Edit-operation mix       - sub / del / ins balance
  3. Error burstiness         - run-length of consecutive edits (independence test)
  4. Reference line length    - are the source lines representative?

Plus a text report on substitution-table coverage (how much of the alphabet
can actually be confused) and a leakage check on the stats source.

Run after every regeneration:
    python validate_synthetic.py

Outputs:
    synthetic_validation.png   - 4-panel comparison figure
    synthetic_validation.txt   - printed metrics (also echoed to stdout)

No arguments needed; edit the PATHS block if your files move.
"""

import csv, json, statistics, random, sys, os
from collections import Counter

try:
    from rapidfuzz.distance import Levenshtein
except ImportError:
    sys.exit("Missing dependency. Run:  pip install rapidfuzz matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── PATHS ──────────────────────────────────────────────────────────────────────
REAL_CSV  = "ocr_dataset/final/aligned_pairs.csv"   # real aligned pairs
SYN_CSV   = "synthetic_pairs.csv"                    # generated synthetic pairs
EVAL_JSON = "ocr_eval_data.json"                     # error-stat source (for audit)
OUT_PNG   = "synthetic_validation.png"
OUT_TXT   = "synthetic_validation.txt"

# ── Comparison window ──────────────────────────────────────────────────────────
# Compare like with like: only real pairs in the same CER band the synthetic
# generator targets (it accepts 0.01..0.60). Misaligned junk (CER>=0.64) is
# excluded so we compare against genuine correctable OCR errors.
CER_LO, CER_HI = 0.01, 0.60
SAMPLE_N = 8000          # pairs sampled per set for the (slower) edit-op stats
RANDOM_SEED = 0
random.seed(RANDOM_SEED)

_report_lines = []
def log(msg=""):
    print(msg)
    _report_lines.append(msg)


# ── Loaders ────────────────────────────────────────────────────────────────────
def load_real(path):
    pairs = []
    if not os.path.exists(path):
        sys.exit(f"Real pairs not found: {path}")
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("split") != "train":
                continue
            try:
                c = float(r["line_cer"])
            except (KeyError, ValueError):
                continue
            ocr, ref = r.get("ocr_line", "").strip(), r.get("ref_line", "").strip()
            if CER_LO <= c <= CER_HI and ocr and ref:
                pairs.append((ocr, ref, c))
    return pairs


def load_syn(path):
    pairs = []
    if not os.path.exists(path):
        sys.exit(f"Synthetic pairs not found: {path}")
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                c = float(r["line_cer"])
            except (KeyError, ValueError):
                continue
            ocr, ref = r.get("ocr_line", "").strip(), r.get("ref_line", "").strip()
            if ocr and ref:
                pairs.append((ocr, ref, c))
    return pairs


# ── Metrics ────────────────────────────────────────────────────────────────────
def edit_and_burst_stats(pairs, n=SAMPLE_N):
    """Return (sub_frac, del_frac, ins_frac, run_lengths[])."""
    sample = random.sample(pairs, min(n, len(pairs)))
    subs = dels = ins = 0
    run_lengths = []
    for ocr, ref, _ in sample:
        ops = Levenshtein.editops(ref, ocr)      # transform ref -> ocr
        for o in ops:
            if o.tag == "replace":
                subs += 1
            elif o.tag == "delete":
                dels += 1
            elif o.tag == "insert":
                ins += 1
        # burstiness: consecutive reference positions that carry an edit
        idxs = sorted(set(o.src_pos for o in ops))
        if idxs:
            run = 1
            for a, b in zip(idxs, idxs[1:]):
                if b == a + 1:
                    run += 1
                else:
                    run_lengths.append(run); run = 1
            run_lengths.append(run)
    tot = max(subs + dels + ins, 1)
    return subs / tot, dels / tot, ins / tot, run_lengths


def cer_hist(cers, edges):
    out = []
    for lo, hi in zip(edges, edges[1:]):
        out.append(sum(1 for c in cers if lo <= c < hi))
    total = max(len(cers), 1)
    return [100 * x / total for x in out]


def summarize(name, pairs):
    cers = [c for _, _, c in pairs]
    lens = [len(ref) for _, ref, _ in pairs]
    sub, dl, ins, runs = edit_and_burst_stats(pairs)
    stats = {
        "name": name,
        "n": len(pairs),
        "cer_mean": statistics.mean(cers),
        "cer_median": statistics.median(cers),
        "cers": cers,
        "len_mean": statistics.mean(lens),
        "len_median": statistics.median(lens),
        "lens": lens,
        "sub": sub, "del": dl, "ins": ins,
        "run_mean": statistics.mean(runs) if runs else 0,
        "isolated": sum(1 for x in runs if x == 1) / max(len(runs), 1),
        "burst3": sum(1 for x in runs if x >= 3) / max(len(runs), 1),
        "runs": runs,
    }
    return stats


# ── Audit: substitution coverage + stats-leakage check ──────────────────────────
def audit_eval_json(path):
    if not os.path.exists(path):
        log(f"(skip audit — {path} not found)")
        return
    d = json.load(open(path))
    subs = d.get("top_substitutions", [])
    ref_chars = sorted(set(s["ref_char"] for s in subs))
    log("SUBSTITUTION-TABLE COVERAGE")
    log(f"  substitution pairs listed          : {len(subs)}")
    log(f"  distinct ref chars that CAN confuse : {len(ref_chars)}  ({''.join(ref_chars)})")
    log(f"  -> every other character can only be deleted or trigger an insertion,")
    log(f"     never mis-read as a different letter. Real OCR confuses the whole alphabet.")
    summ = d.get("summary", {})
    tot = summ.get("total_pairs")
    if tot:
        log("")
        log("STATS-SOURCE LEAKAGE CHECK")
        log(f"  error tables were computed over total_pairs = {tot:,}")
        log(f"  if that figure includes val+test, the noise model leaks held-out")
        log(f"  error characteristics into synthetic TRAIN data. Recompute on train only.")
    log("")


# ── Plotting ────────────────────────────────────────────────────────────────────
def make_plots(real, syn, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    C_REAL, C_SYN = "#2c6fbb", "#d1662a"

    # 1. CER distribution
    ax = axes[0][0]
    edges = [0, .05, .1, .15, .2, .25, .3, .35, .4, .45, .5, .6]
    centers = [(a + b) / 2 for a, b in zip(edges, edges[1:])]
    w = 0.018
    ax.bar([c - w for c in centers], cer_hist(real["cers"], edges), width=w * 2,
           label=f"Real (n={real['n']:,})", color=C_REAL, align="center")
    ax.bar([c + w for c in centers], cer_hist(syn["cers"], edges), width=w * 2,
           label=f"Synthetic (n={syn['n']:,})", color=C_SYN, align="center")
    ax.axvline(real["cer_mean"], color=C_REAL, ls="--", lw=1)
    ax.axvline(syn["cer_mean"], color=C_SYN, ls="--", lw=1)
    ax.set_title("1. CER distribution  (shape / difficulty)")
    ax.set_xlabel("Character Error Rate"); ax.set_ylabel("% of pairs")
    ax.legend(fontsize=8)

    # 2. Edit-operation mix
    ax = axes[0][1]
    cats = ["substitution", "deletion", "insertion"]
    rv = [real["sub"] * 100, real["del"] * 100, real["ins"] * 100]
    sv = [syn["sub"] * 100, syn["del"] * 100, syn["ins"] * 100]
    x = range(len(cats))
    ax.bar([i - 0.2 for i in x], rv, width=0.4, label="Real", color=C_REAL)
    ax.bar([i + 0.2 for i in x], sv, width=0.4, label="Synthetic", color=C_SYN)
    for i, v in enumerate(rv): ax.text(i - 0.2, v + 1, f"{v:.0f}%", ha="center", fontsize=8)
    for i, v in enumerate(sv): ax.text(i + 0.2, v + 1, f"{v:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(list(x)); ax.set_xticklabels(cats)
    ax.set_title("2. Edit-operation mix  (error character)")
    ax.set_ylabel("% of edits"); ax.legend(fontsize=8)

    # 3. Error burstiness (run-length)
    ax = axes[1][0]
    maxr = 6
    def runhist(runs):
        h = Counter(min(r, maxr) for r in runs)
        total = max(len(runs), 1)
        return [100 * h.get(k, 0) / total for k in range(1, maxr + 1)]
    x = range(1, maxr + 1)
    ax.bar([i - 0.2 for i in x], runhist(real["runs"]), width=0.4, label="Real", color=C_REAL)
    ax.bar([i + 0.2 for i in x], runhist(syn["runs"]), width=0.4, label="Synthetic", color=C_SYN)
    ax.set_xticks(list(x))
    ax.set_xticklabels([str(i) for i in range(1, maxr)] + [f"{maxr}+"])
    ax.set_title("3. Error burstiness  (consecutive-edit run length)")
    ax.set_xlabel("run length (chars)"); ax.set_ylabel("% of error runs")
    ax.legend(fontsize=8)
    ax.text(0.97, 0.80,
            f"bursts >=3:  real {real['burst3']*100:.0f}%  vs  syn {syn['burst3']*100:.0f}%",
            transform=ax.transAxes, ha="right", fontsize=8,
            bbox=dict(boxstyle="round", fc="#f4f4f4", ec="#ccc"))

    # 4. Reference line length
    ax = axes[1][1]
    edges = list(range(0, 130, 10))
    ax.hist(real["lens"], bins=edges, density=True, alpha=0.55, label="Real", color=C_REAL)
    ax.hist(syn["lens"], bins=edges, density=True, alpha=0.55, label="Synthetic", color=C_SYN)
    ax.axvline(real["len_median"], color=C_REAL, ls="--", lw=1)
    ax.axvline(syn["len_median"], color=C_SYN, ls="--", lw=1)
    ax.set_title("4. Reference line length  (source representativeness)")
    ax.set_xlabel("characters per line"); ax.set_ylabel("density"); ax.legend(fontsize=8)

    fig.suptitle("Synthetic vs. Real OCR errors — validation", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(path, dpi=130)
    log(f"Saved figure -> {path}")


# ── Report ─────────────────────────────────────────────────────────────────────
def print_table(real, syn):
    def row(label, r, s, flag=""):
        log(f"  {label:<28}{r:>14}{s:>14}   {flag}")
    log("METRIC COMPARISON  (real usable train pairs  vs  synthetic)")
    log(f"  {'':<28}{'REAL':>14}{'SYNTHETIC':>14}")
    row("pairs compared", f"{real['n']:,}", f"{syn['n']:,}")
    row("CER mean", f"{real['cer_mean']:.3f}", f"{syn['cer_mean']:.3f}")
    row("CER median", f"{real['cer_median']:.3f}", f"{syn['cer_median']:.3f}",
        "<- real right-skewed?" )
    row("substitution %", f"{real['sub']*100:.1f}", f"{syn['sub']*100:.1f}")
    row("deletion %", f"{real['del']*100:.1f}", f"{syn['del']*100:.1f}")
    row("insertion %", f"{real['ins']*100:.1f}", f"{syn['ins']*100:.1f}")
    row("error-run mean len", f"{real['run_mean']:.2f}", f"{syn['run_mean']:.2f}")
    row("isolated errors (len 1) %", f"{real['isolated']*100:.1f}", f"{syn['isolated']*100:.1f}")
    row("bursts >=3 chars %", f"{real['burst3']*100:.1f}", f"{syn['burst3']*100:.1f}",
        "<- key independence test")
    row("ref length median", f"{real['len_median']:.0f}", f"{syn['len_median']:.0f}")
    log("")
    # crude automated flags
    log("FLAGS")
    def pct_gap(a, b): return abs(a - b)
    flags = []
    if pct_gap(real["sub"], syn["sub"]) > 0.08:
        flags.append("edit-mix off: substitution share differs by >8pts (broaden sub table)")
    if pct_gap(real["burst3"], syn["burst3"]) > 0.05:
        flags.append("burstiness off: real has many more clustered errors (add correlated bursts)")
    if pct_gap(real["cer_median"], syn["cer_median"]) > 0.04:
        flags.append("CER shape off: match noise-level proportions to real CER histogram")
    if pct_gap(real["len_median"], syn["len_median"]) > 6:
        flags.append("length skew: synthetic source lines not length-representative")
    if not flags:
        log("  none — synthetic distribution is within tolerance on all four axes.")
    else:
        for fl in flags:
            log(f"  [!] {fl}")
    log("")


def main():
    log("=" * 70)
    log("SYNTHETIC OCR VALIDATION")
    log("=" * 70)
    real = summarize("Real", load_real(REAL_CSV))
    syn = summarize("Synthetic", load_syn(SYN_CSV))
    log("")
    print_table(real, syn)
    audit_eval_json(EVAL_JSON)
    make_plots(real, syn, OUT_PNG)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(_report_lines) + "\n")
    log(f"Saved report -> {OUT_TXT}")


if __name__ == "__main__":
    main()
