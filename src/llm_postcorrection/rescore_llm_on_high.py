"""
rescore_llm_on_high.py
======================
Re-score the cached LLM corrections on the SAME test set the ByT5 paper uses
(aligned_pairs_high.csv: fragments with <50% low-confidence lines), with
corpus-level CER/WER (matching the paper's jiwer metric), so the LLM numbers are
directly comparable to Tables 1-2.

Reads the per-fragment model outputs cached in gemini_eval/predictions_*.jsonl,
so no new API calls are made.
"""
import csv, json, os, re, statistics, random
from collections import defaultdict, Counter
from rapidfuzz.distance import Levenshtein

PAIRS = "ocr_dataset/final/aligned_pairs.csv"
EVAL = "gemini_eval"
MODELS = [
    ("Gemini Flash-Lite", "predictions_hints_shot3.jsonl"),
    ("Claude Haiku 4.5",   "predictions_claude-haiku-4-5_hints_shot3.jsonl"),
    ("Claude Sonnet 4.6",  "predictions_claude-sonnet-4-6_hints_shot3.jsonl"),
]
random.seed(0)
_WS = re.compile(r"\s+")

def wer_counts(hyp, ref):
    h, r = hyp.split(), ref.split()
    if not r:
        return (0 if not h else len(h)), 0
    prev = list(range(len(r) + 1))
    for i, hw in enumerate(h, 1):
        cur = [i]
        for j, rw in enumerate(r, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (hw != rw)))
        prev = cur
    return prev[-1], len(r)

def parse_numbered(text):
    out = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if ":" not in line:
            continue
        head, _, rest = line.partition(":")
        head = head.strip().lstrip("#").strip()
        if head.isdigit():
            out[int(head)] = rest.strip()
    return out

# ---- build aligned_pairs_high TEST set (fragments with <50% low-conf lines) ----
byfrag = defaultdict(list)
with open(PAIRS, encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        if r.get("split") == "test":
            byfrag[r["fragment_id"]].append(r)
high = {}   # fragment_id -> list of rows (line_id order), kept fragments only
for fid, rows in byfrag.items():
    rows.sort(key=lambda r: r["line_id"])
    low = sum(1 for r in rows if float(r["line_cer"]) >= 0.5)
    if low / len(rows) < 0.5:
        high[fid] = rows
n_lines = sum(len(v) for v in high.values())
print(f"aligned_pairs_high TEST: {len(high)} fragments, {n_lines} lines "
      f"(paper: 5,978)\n")

def corpus(model_file):
    raw_by_fid = {}
    path = os.path.join(EVAL, model_file)
    for ln in open(path, encoding="utf-8"):
        o = json.loads(ln)
        raw_by_fid[o["fragment_id"]] = o["raw"]
    # accumulators
    cer_d_raw = cer_d_cor = cer_n = 0      # char distance / ref length
    wer_d_raw = wer_d_cor = wer_n = 0
    improved = worsened = unchanged = 0
    per_line = []                          # (raw_cer, cor_cer, conf)
    missing = 0
    for fid, rows in high.items():
        parsed = parse_numbered(raw_by_fid.get(fid)) if fid in raw_by_fid else {}
        if fid not in raw_by_fid:
            missing += 1
        for i, r in enumerate(rows):
            ocr = _WS.sub(" ", r["ocr_line"]).strip()
            ref = _WS.sub(" ", r["ref_line"]).strip()
            cor = (parsed.get(i, ocr) or ocr).strip()
            if not ref:
                continue
            dr = Levenshtein.distance(ocr, ref); dc = Levenshtein.distance(cor, ref)
            cer_d_raw += dr; cer_d_cor += dc; cer_n += len(ref)
            wr, wn = wer_counts(ocr, ref); wc, _ = wer_counts(cor, ref)
            wer_d_raw += wr; wer_d_cor += wc; wer_n += wn
            rcer = dr / len(ref); ccer = dc / len(ref)
            per_line.append((rcer, ccer, r["alignment_confidence"]))
            if ccer < rcer - 1e-9: improved += 1
            elif ccer > rcer + 1e-9: worsened += 1
            else: unchanged += 1
    return dict(
        cer_raw=cer_d_raw / cer_n, cer_cor=cer_d_cor / cer_n,
        wer_raw=wer_d_raw / wer_n, wer_cor=wer_d_cor / wer_n,
        improved=improved, worsened=worsened, unchanged=unchanged,
        per_line=per_line, missing=missing, n=len(per_line),
    )

def bootstrap_delta(per_line, nboot=2000):
    # corpus-level CER delta (raw - corrected); resample lines
    idx = range(len(per_line))
    deltas = []
    # precompute char dists is heavy; approximate CI on per-line CER delta mean
    dl = [(pl[0] - pl[1]) for pl in per_line]
    L = len(dl)
    for _ in range(nboot):
        s = sum(dl[random.randrange(L)] for _ in range(L)) / L
        deltas.append(s)
    deltas.sort()
    return deltas[int(.025 * nboot)], deltas[int(.975 * nboot)]

rows_out = []
for name, fn in MODELS:
    d = corpus(fn)
    lo, hi = bootstrap_delta(d["per_line"])
    print(f"== {name} ==   (missing fragments in cache: {d['missing']})")
    print(f"  n={d['n']}  CER {d['cer_raw']:.3f} -> {d['cer_cor']:.3f}  "
          f"(Δ {d['cer_raw']-d['cer_cor']:+.3f})   WER {d['wer_raw']:.3f} -> {d['wer_cor']:.3f} "
          f"(Δ {d['wer_raw']-d['wer_cor']:+.3f})")
    print(f"  improved {100*d['improved']/d['n']:.1f}%  unchanged {100*d['unchanged']/d['n']:.1f}%  "
          f"worsened {100*d['worsened']/d['n']:.1f}%   per-line CER Δ 95% CI [{lo:+.4f}, {hi:+.4f}]")
    # stratify by confidence
    for cf in ["high", "medium", "low"]:
        sub = [pl for pl in d["per_line"] if pl[2] == cf]
        if not sub: continue
        cr = statistics.mean(p[0] for p in sub); cc = statistics.mean(p[1] for p in sub)
        w = 100*sum(1 for p in sub if p[1] > p[0] + 1e-9)/len(sub)
        print(f"    {cf:6s} n={len(sub):5d}  meanCER {cr:.3f}->{cc:.3f} (Δ{cr-cc:+.3f})  worsened {w:.1f}%")
    print()
    rows_out.append([name, d["n"], round(d["cer_raw"],3), round(d["cer_cor"],3),
                     round(d["cer_raw"]-d["cer_cor"],3), round(d["wer_raw"],3),
                     round(d["wer_cor"],3), round(d["wer_raw"]-d["wer_cor"],3),
                     f"{100*d['improved']/d['n']:.1f}", f"{100*d['worsened']/d['n']:.1f}",
                     f"[{lo:+.4f},{hi:+.4f}]"])

with open(os.path.join(EVAL, "llm_on_high_summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model","n","cer_raw","cer_model","cer_delta","wer_raw","wer_model",
                "wer_delta","improved_pct","worsened_pct","perline_cer_delta_CI"])
    w.writerows(rows_out)
print("saved gemini_eval/llm_on_high_summary.csv")
