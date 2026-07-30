"""
gemini_ocr_correct.py
=====================
Evaluate Gemini as an OCR post-corrector for Judeo-Arabic Geniza text.

Design (as chosen):
  * FRAGMENT-LEVEL correction  - each test fragment is sent to Gemini as one
    numbered block, so the model uses whole-document context.
  * LINE-LEVEL scoring         - the numbered output is split back to lines and
    scored 1:1 against the PGP reference, using the CER logic from the validator.

It compares Gemini's correction against the RAW-OCR baseline (the real bar to
beat, ~14.6% CER) and reports the metrics that matter for scholarly transcription:
CER, WER, and the worsened-rate (lines the model made WORSE), plus a bootstrap
confidence interval and a sample of divergences for manual audit.

Free-tier friendly: rate-limited, and every fragment's raw response is cached to
disk so an interrupted run resumes where it stopped (free tier has a daily cap).

Setup:
    pip install rapidfuzz          # (requests/urllib are stdlib)
    export GEMINI_API_KEY=...      # from https://aistudio.google.com/apikey

Run:
    python gemini_ocr_correct.py --limit 20      # small trial first
    python gemini_ocr_correct.py                 # full test split
    python gemini_ocr_correct.py --hints         # inject the measured OCR
                                                 # substitution table into the prompt
    python gemini_ocr_correct.py --mock          # no API; identity corrector,
                                                 # verifies the scoring pipeline

A/B TEST THE HINTS: run once without --hints and once with it (over the same
--limit). Each condition writes its own files (a "_hints" suffix), so you can
compare mean CER *and* the worsened-rate side by side. Keep hints only if they
lower CER without inflating over-correction.

Outputs (in ./gemini_eval/, with a "_hints" suffix when --hints is on):
    predictions[_hints].jsonl   cached model output per fragment (resume/audit)
    line_results[_hints].csv    per-line: ocr, ref, corrected, cer_raw, cer_corr, ...
    divergences[_hints].csv     worst residual disagreements, for manual review
    summary[_hints].txt         headline metrics
    gemini_eval[_hints].png     CER/WER raw-vs-corrected bar chart
"""

import csv, json, os, re, sys, time, argparse, random, statistics, ssl, urllib.request, urllib.error
from collections import defaultdict

# SSL context — python.org builds on macOS don't use the system cert store, which
# causes CERTIFICATE_VERIFY_FAILED. Use certifi's CA bundle if available.
try:
    import certifi
    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _SSL_CTX = ssl.create_default_context()

try:
    from rapidfuzz.distance import Levenshtein
except ImportError:
    sys.exit("Missing dependency. Run:  pip install rapidfuzz")

# ── Config ─────────────────────────────────────────────────────────────────────
PAIRS_CSV = "ocr_dataset/final/aligned_pairs.csv"
OUT_DIR   = "gemini_eval"
# Provider is chosen with --provider (gemini | anthropic). MODEL resolves to a
# per-provider default in main() unless you pass --model / set an env var.
PROVIDER  = "gemini"
MODEL     = os.environ.get("GEMINI_MODEL", "")
API_KEY   = os.environ.get("GEMINI_API_KEY", "")
ENDPOINT  = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
LIST_URL  = "https://generativelanguage.googleapis.com/v1beta/models"

# Anthropic (Claude) — billed to your Console API credit balance, NOT claude.ai Pro.
ANTHROPIC_KEY     = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_URL     = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODELS  = "https://api.anthropic.com/v1/models"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MODEL = {"gemini": "gemini-flash-lite-latest", "anthropic": "claude-haiku-4-5"}

MIN_INTERVAL = 6.5     # seconds between calls; lowered for anthropic in main()
MAX_RETRIES  = 5
BOOTSTRAP_N  = 2000
RANDOM_SEED  = 0
random.seed(RANDOM_SEED)

# ── Prompt ─────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert editor correcting OCR errors in Judeo-Arabic \
manuscripts from the Cairo Geniza. The text is the Arabic language written in \
HEBREW script (not Arabic script), in medieval documentary hand — letters, legal \
deeds, and accounts.

You will receive the raw OCR of one fragment as numbered lines. Return the SAME \
numbered lines with OCR errors corrected, using the surrounding lines as context.

Rules:
- Output HEBREW-script characters only. Never transliterate into Arabic script.
- Return EXACTLY the same line numbers you were given, one corrected line each,
  in the format "N: <text>". Do not merge, split, add, or drop lines.
- Fix clear OCR confusions (e.g. ד/ר, ו/י, כ/ב, dropped or duplicated letters).
- Be CONSERVATIVE: do NOT invent words or "improve" phrasing. If a token is
  unreadable, leave your best minimal reading rather than inventing content.
- Do not add punctuation, vowel points, translations, or commentary.
Return only the numbered lines, nothing else."""

EVAL_JSON = "ocr_eval_data.json"

def build_shots(path="ocr_dataset/final/aligned_pairs.csv", k=3):
    """Few-shot examples of correct OCR->reference correction.

    Drawn ONLY from the TRAIN split (never test) to avoid leakage. Picks
    moderate-error, medium-length aligned pairs so they demonstrate realistic,
    faithful corrections rather than trivial or extreme ones."""
    import random as _r
    rng = _r.Random(1234)
    pool = []
    if not os.path.exists(path):
        print(f"  (--shots: {path} not found, skipping)")
        return ""
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("split") != "train":
                continue
            ocr, ref = row.get("ocr_line", "").strip(), row.get("ref_line", "").strip()
            if not ocr or not ref or ocr == ref:
                continue
            try:
                c = float(row["line_cer"])
            except (KeyError, ValueError):
                continue
            if 0.06 <= c <= 0.40 and 15 <= len(ref) <= 80:
                pool.append((ocr, ref))
    if not pool:
        return ""
    picks = rng.sample(pool, min(k, len(pool)))
    ex = "\n".join(f"OCR:     {o}\nCorrect: {r}" for o, r in picks)
    return ("\n\nEXAMPLES of correct post-correction from this corpus "
            "(OCR line -> corrected line). Match this style: minimal, faithful "
            "fixes, no rewriting:\n" + ex)


def build_hints(path=EVAL_JSON, n=15):
    """Compact substitution hints from the measured confusion table.

    The stats are ref->ocr ("true char X was read as Y"). For correction the
    model reads the OCR char and wants the true char, so we INVERT: group by
    ocr_char and list its most likely true readings. Deletion/insertion stats
    are deliberately omitted (diffuse, not actionable for the model)."""
    from collections import defaultdict as _dd, Counter as _C
    if not os.path.exists(path):
        print(f"  (--hints: {path} not found, skipping hints)")
        return ""
    data = json.load(open(path))
    inv = _dd(_C)
    for s in data.get("top_substitutions", []):
        inv[s["ocr_char"]][s["ref_char"]] += s["count"]
    ranked = sorted(inv.items(), key=lambda kv: -sum(kv[1].values()))[:n]
    lines = []
    for ocr_c, cands in ranked:
        tops = [c for c, _ in cands.most_common(3)]
        lines.append(f"  {ocr_c}  ->  {' / '.join(tops)}")
    if not lines:
        return ""
    return ("\n\nKNOWN OCR CONFUSIONS for this corpus (when you see the left "
            "letter, the intended letter is often one on the right). Apply ONLY "
            "when the surrounding word supports it — do not swap blindly:\n"
            + "\n".join(lines))


# ── Metrics ────────────────────────────────────────────────────────────────────
def cer(hyp, ref):
    return Levenshtein.distance(hyp, ref) / len(ref) if ref else (0.0 if not hyp else 1.0)

def wer(hyp, ref):
    h, r = hyp.split(), ref.split()
    if not r:
        return 0.0 if not h else 1.0
    # word-level edit distance (DP)
    prev = list(range(len(r) + 1))
    for i, hw in enumerate(h, 1):
        cur = [i]
        for j, rw in enumerate(r, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (hw != rw)))
        prev = cur
    return prev[-1] / len(r)


# ── Data loading ───────────────────────────────────────────────────────────────
def load_test_fragments(path):
    frags = defaultdict(list)
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("split") != "test":
                continue
            frags[r["fragment_id"]].append(r)
    for fid in frags:
        frags[fid].sort(key=lambda r: r.get("line_id", ""))
    return frags


# ── Gemini call ────────────────────────────────────────────────────────────────
class QuotaExhausted(Exception):
    """Raised when the API keeps returning 429 — lets us stop and score what we have."""


_last_call = [0.0]
_no_thinking = [False]     # set once a model rejects thinkingConfig
def call_gemini(fragment_text, system_prompt):
    if not API_KEY:
        sys.exit("GEMINI_API_KEY not set. `export GEMINI_API_KEY=...` or use --mock.")
    # rate limit
    wait = MIN_INTERVAL - (time.time() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": fragment_text}]}],
        # thinkingBudget=0 disables the model's slow "thinking" phase — this is
        # a mechanical text-cleanup task, so thinking just adds latency/timeouts
        # and burns tokens. Ignored by models that don't support it.
        "generationConfig": {"temperature": 0.0},
    }
    if not _no_thinking[0]:
        body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}
    url = ENDPOINT.format(model=MODEL) + f"?key={API_KEY}"
    for attempt in range(MAX_RETRIES):
        try:
            data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(url, data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180, context=_SSL_CTX) as resp:
                _last_call[0] = time.time()
                j = json.loads(resp.read())
            return j["candidates"][0]["content"]["parts"][0]["text"]
        except urllib.error.HTTPError as e:
            code = e.code
            if code == 429 and attempt == MAX_RETRIES - 1:
                raise QuotaExhausted(
                    "\nHTTP 429 — rate/quota limit hit repeatedly (daily free cap or "
                    "no free quota for this model).")
            if code in (429, 500, 503):        # rate-limited / transient
                back = min(60, (2 ** attempt) * 5)
                print(f"    HTTP {code}, backing off {back}s (attempt {attempt+1})")
                time.sleep(back)
                continue
            if code == 400 and "thinkingConfig" in body.get("generationConfig", {}):
                # some models (e.g. Flash-Lite) reject thinkingConfig -> drop it,
                # remember for all later fragments, and retry
                body["generationConfig"].pop("thinkingConfig", None)
                _no_thinking[0] = True
                print("    (model rejected thinkingConfig; retrying without it)")
                continue
            msg = e.read()[:200]
            print(f"    HTTP {code}: {msg!r}")
            if code == 404:
                sys.exit("\nModel not available for your key. Run this to see valid names:\n"
                         "    python3 gemini_ocr_correct.py --list-models\n"
                         "then re-run with e.g.  --model gemini-flash-latest\n")
            return None
        except (ssl.SSLError, urllib.error.URLError) as e:
            reason = getattr(e, "reason", e)
            if isinstance(reason, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(reason):
                sys.exit(
                    "\nSSL certificate error — Python can't verify Google's certificate.\n"
                    "Fix it once, then re-run:\n"
                    "    pip3 install --upgrade certifi\n"
                    "If it still fails, run the certificate installer that ships with Python:\n"
                    '    open "/Applications/Python 3.11/Install Certificates.command"\n')
            print(f"    network error: {reason}; retrying")
            time.sleep(5)
        except Exception as e:
            print(f"    error: {e}; retrying")
            time.sleep(5)
    return None


def call_anthropic(fragment_text, system_prompt):
    if not ANTHROPIC_KEY:
        sys.exit("ANTHROPIC_API_KEY not set. Get a key at platform.claude.com "
                 "(Console → API keys), then `export ANTHROPIC_API_KEY=...`.")
    wait = MIN_INTERVAL - (time.time() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    body = {
        "model": MODEL,
        "max_tokens": 4096,
        "temperature": 0.0,
        "system": system_prompt,
        "messages": [{"role": "user", "content": fragment_text}],
    }
    headers = {"content-type": "application/json",
               "x-api-key": ANTHROPIC_KEY,
               "anthropic-version": ANTHROPIC_VERSION}
    for attempt in range(MAX_RETRIES):
        try:
            data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(ANTHROPIC_URL, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=180, context=_SSL_CTX) as resp:
                _last_call[0] = time.time()
                j = json.loads(resp.read())
            return "".join(b.get("text", "") for b in j.get("content", [])
                           if b.get("type") == "text")
        except urllib.error.HTTPError as e:
            code = e.code
            if code == 429 and attempt == MAX_RETRIES - 1:
                raise QuotaExhausted("\nHTTP 429 — Anthropic rate limit hit repeatedly.")
            if code in (429, 500, 529):        # rate-limited / overloaded / transient
                back = min(60, (2 ** attempt) * 5)
                print(f"    HTTP {code}, backing off {back}s (attempt {attempt+1})")
                time.sleep(back)
                continue
            msg = e.read()[:300]
            print(f"    HTTP {code}: {msg!r}")
            if code == 400 and ("credit balance" in str(msg) or "too low" in str(msg)):
                raise QuotaExhausted(
                    "\nCredit balance exhausted. Add credit, then re-run the SAME "
                    "command — completed fragments resume from cache, no re-billing.")
            if code == 404:
                sys.exit("\nModel not found. See valid names:\n"
                         "    python3 gemini_ocr_correct.py --provider anthropic --list-models\n"
                         "then e.g.  --model claude-haiku-4-5\n")
            if code == 401:
                sys.exit("\n401 — bad/absent ANTHROPIC_API_KEY. Check the key from the Console.\n")
            return None
        except (ssl.SSLError, urllib.error.URLError) as e:
            reason = getattr(e, "reason", e)
            if isinstance(reason, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(reason):
                sys.exit("\nSSL certificate error. Fix once:  pip3 install --upgrade certifi\n")
            print(f"    network error: {reason}; retrying")
            time.sleep(5)
        except Exception as e:
            print(f"    error: {e}; retrying")
            time.sleep(5)
    return None


def call_model(fragment_text, system_prompt):
    if PROVIDER == "anthropic":
        return call_anthropic(fragment_text, system_prompt)
    return call_gemini(fragment_text, system_prompt)


def list_models():
    """Print the models available to your key."""
    if PROVIDER == "anthropic":
        if not ANTHROPIC_KEY:
            sys.exit("ANTHROPIC_API_KEY not set.")
        try:
            req = urllib.request.Request(ANTHROPIC_MODELS + "?limit=100",
                                         headers={"x-api-key": ANTHROPIC_KEY,
                                                  "anthropic-version": ANTHROPIC_VERSION})
            with urllib.request.urlopen(req, timeout=60, context=_SSL_CTX) as resp:
                j = json.loads(resp.read())
        except Exception as e:
            sys.exit(f"Could not list models: {e}")
        print("Anthropic models available to your key (use one with --model):\n")
        for m in j.get("data", []):
            print(f"  {m.get('id',''):<34} {m.get('display_name','')}")
        return
    if not API_KEY:
        sys.exit("GEMINI_API_KEY not set.")
    try:
        req = urllib.request.Request(LIST_URL + f"?key={API_KEY}&pageSize=200")
        with urllib.request.urlopen(req, timeout=60, context=_SSL_CTX) as resp:
            j = json.loads(resp.read())
    except Exception as e:
        sys.exit(f"Could not list models: {e}")
    print("Models your key can use for generateContent "
          "(use one with --model or GEMINI_MODEL):\n")
    for m in j.get("models", []):
        if "generateContent" in m.get("supportedGenerationMethods", []):
            name = m["name"].replace("models/", "")
            print(f"  {name:<32} {m.get('displayName','')}")
    print("\nTip: 'gemini-flash-latest' and 'gemini-flash-lite-latest' are "
          "free-tier aliases that stay current.")


def parse_numbered(text, n_expected):
    """Parse 'N: line' output into a dict {index -> text}."""
    out = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        head, _, rest = line.partition(":")
        head = head.strip().lstrip("#").strip()
        if head.isdigit():
            out[int(head)] = rest.strip()
    return out


# ── Main eval ──────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="max fragments (0=all)")
    ap.add_argument("--mock", action="store_true", help="identity corrector, no API")
    ap.add_argument("--hints", action="store_true",
                    help="inject the measured OCR substitution table into the prompt")
    ap.add_argument("--shots", type=int, default=0,
                    help="add N few-shot correction examples from the TRAIN split")
    ap.add_argument("--provider", choices=["gemini", "anthropic"], default="gemini",
                    help="which API to use (anthropic = Claude, billed to Console credit)")
    ap.add_argument("--model", default="", help="override model id (e.g. claude-haiku-4-5)")
    ap.add_argument("--list-models", action="store_true",
                    help="list models your API key can use, then exit")
    ap.add_argument("--max-raw-cer", type=float, default=0.64,
                    help="SCORE only lines whose raw OCR-vs-ref CER is below this "
                         "(default 0.64: drops misaligned pairs the model cannot fix; "
                         "set 0 to score every line). Full fragments are still SENT "
                         "for context — this only filters what gets scored.")
    args = ap.parse_args()

    global MODEL, PROVIDER, MIN_INTERVAL
    PROVIDER = args.provider
    env_model = (os.environ.get("ANTHROPIC_MODEL", "") if PROVIDER == "anthropic"
                 else os.environ.get("GEMINI_MODEL", ""))
    MODEL = args.model or env_model or DEFAULT_MODEL[PROVIDER]
    if PROVIDER == "anthropic":
        MIN_INTERVAL = 1.5           # Claude paid tier allows a faster cadence
    if args.list_models:
        list_models()
        return

    parts = []
    if args.hints:
        parts.append("hints")
    if args.shots:
        parts.append(f"shot{args.shots}")
    # model slug keeps each model's runs in separate files (for cross-model comparison)
    slug = re.sub(r"[^a-z0-9]+", "-", MODEL.lower()).strip("-")
    tag = "_" + "_".join([slug] + parts)
    system_prompt = (SYSTEM_PROMPT
                     + (build_hints() if args.hints else "")
                     + (build_shots(k=args.shots) if args.shots else ""))
    if args.hints:
        print("Prompt hints ON:"); print(build_hints()); print()
    if args.shots:
        print(f"Few-shot examples ON ({args.shots}):"); print(build_shots(k=args.shots)); print()

    os.makedirs(OUT_DIR, exist_ok=True)
    cache_path = os.path.join(OUT_DIR, f"predictions{tag}.jsonl")

    # resume cache
    cache = {}
    if os.path.exists(cache_path):
        for ln in open(cache_path, encoding="utf-8"):
            try:
                o = json.loads(ln); cache[o["fragment_id"]] = o["raw"]
            except Exception:
                pass

    frags = load_test_fragments(PAIRS_CSV)
    fids = list(frags.keys())
    if args.limit:
        fids = fids[:args.limit]
    print(f"Evaluating {len(fids)} fragments "
          f"({sum(len(frags[f]) for f in fids):,} lines)  "
          f"provider={PROVIDER} model={MODEL}  mock={args.mock}")

    rows = []
    n_mismatch = 0
    cache_f = open(cache_path, "a", encoding="utf-8")

    for k, fid in enumerate(fids, 1):
        lines = frags[fid]
        numbered = "\n".join(f"{i}: {r['ocr_line']}" for i, r in enumerate(lines))

        if args.mock:
            raw = numbered                             # identity: return OCR unchanged
        elif fid in cache:
            raw = cache[fid]                           # resume
        else:
            try:
                raw = call_model(numbered, system_prompt)
            except QuotaExhausted as e:
                print(str(e))
                print(f"Stopping at fragment {k}/{len(fids)}. Scoring the "
                      f"{len(rows):,} lines already collected.")
                print("Re-run the SAME command later — cached fragments resume "
                      "automatically, no re-billing.")
                break
            if raw is None:
                print(f"  [{k}/{len(fids)}] {fid}: no response, skipping")
                continue
            cache_f.write(json.dumps({"fragment_id": fid, "raw": raw},
                                     ensure_ascii=False) + "\n"); cache_f.flush()

        corr = parse_numbered(raw, len(lines))
        if len(corr) != len(lines):
            n_mismatch += 1
        for i, r in enumerate(lines):
            ocr, ref = r["ocr_line"].strip(), r["ref_line"].strip()
            # skip misaligned pairs: ref is different content, not correctable
            if args.max_raw_cer and ref and cer(ocr, ref) >= args.max_raw_cer:
                continue
            fixed = corr.get(i, ocr).strip() or ocr     # fall back to raw if line missing
            rows.append({
                "fragment_id": fid, "line_id": r.get("line_id", f"{fid}_{i}"),
                "ocr_line": ocr, "ref_line": ref, "corrected": fixed,
                "cer_raw": round(cer(ocr, ref), 4), "cer_corr": round(cer(fixed, ref), 4),
                "wer_raw": round(wer(ocr, ref), 4), "wer_corr": round(wer(fixed, ref), 4),
            })
        if k % 25 == 0 or k == len(fids):
            print(f"  [{k}/{len(fids)}] processed")
    cache_f.close()

    if not rows:
        sys.exit("No rows scored (no API responses?). Check GEMINI_API_KEY / quota.")

    report(rows, n_mismatch, len(fids), tag)


def bootstrap_ci(deltas, n=BOOTSTRAP_N):
    means = []
    L = len(deltas)
    for _ in range(n):
        s = [deltas[random.randrange(L)] for _ in range(L)]
        means.append(sum(s) / L)
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n)]


def report(rows, n_mismatch, n_frag, tag=""):
    out = []
    def log(m=""):
        print(m); out.append(m)

    n = len(rows)
    cer_raw  = statistics.mean(r["cer_raw"]  for r in rows)
    cer_corr = statistics.mean(r["cer_corr"] for r in rows)
    wer_raw  = statistics.mean(r["wer_raw"]  for r in rows)
    wer_corr = statistics.mean(r["wer_corr"] for r in rows)

    improved = sum(1 for r in rows if r["cer_corr"] < r["cer_raw"] - 1e-9)
    worsened = sum(1 for r in rows if r["cer_corr"] > r["cer_raw"] + 1e-9)
    unchanged = n - improved - worsened
    deltas = [r["cer_raw"] - r["cer_corr"] for r in rows]   # +ve = improvement
    lo, hi = bootstrap_ci(deltas)

    log("=" * 62)
    log("OCR POST-CORRECTION — EVALUATION")
    log("=" * 62)
    log(f"provider: {PROVIDER}   model: {MODEL}")
    log(f"fragments: {n_frag}   lines scored: {n:,}")
    log("")
    log(f"{'':<22}{'RAW OCR':>12}{'MODEL':>12}{'Δ':>10}")
    log(f"{'mean CER':<22}{cer_raw:>12.3f}{cer_corr:>12.3f}{cer_raw-cer_corr:>+10.3f}")
    log(f"{'mean WER':<22}{wer_raw:>12.3f}{wer_corr:>12.3f}{wer_raw-wer_corr:>+10.3f}")
    log("")
    if lo > 0:
        sig = "(significant IMPROVEMENT — CI above 0)"
    elif hi < 0:
        sig = "(significant DEGRADATION — CI below 0: correction makes it WORSE)"
    else:
        sig = "(not significant — CI includes 0)"
    log(f"CER improvement 95% CI (bootstrap): [{lo:+.3f}, {hi:+.3f}]  {sig}")
    log("")
    log("Per-line effect of correction:")
    log(f"  improved : {improved:6,}  ({100*improved/n:5.1f}%)")
    log(f"  unchanged: {unchanged:6,}  ({100*unchanged/n:5.1f}%)")
    log(f"  WORSENED : {worsened:6,}  ({100*worsened/n:5.1f}%)   <- over-correction / hallucination")
    log("")

    # ── CER-stratified breakdown: where does correction help vs hurt? ──────────
    log("By OCR difficulty (raw-CER band):")
    log(f"  {'band':<12}{'n':>6}{'raw CER':>10}{'model':>10}{'Δ':>9}{'worsened%':>11}")
    for lo, hi in [(0.0, 0.10), (0.10, 0.30), (0.30, 1.01)]:
        sub = [r for r in rows if lo <= r["cer_raw"] < hi]
        if not sub:
            continue
        craw = statistics.mean(r["cer_raw"] for r in sub)
        ccor = statistics.mean(r["cer_corr"] for r in sub)
        wpct = 100 * sum(1 for r in sub if r["cer_corr"] > r["cer_raw"] + 1e-9) / len(sub)
        band = f"{lo:.2f}-{hi:.2f}" if hi <= 1 else f"{lo:.2f}+"
        flag = "  <- helps" if ccor < craw - 1e-3 else ("  <- hurts" if ccor > craw + 1e-3 else "")
        log(f"  {band:<12}{len(sub):>6}{craw:>10.3f}{ccor:>10.3f}{craw-ccor:>+9.3f}{wpct:>10.1f}%{flag}")
    log("")
    if n_mismatch:
        log(f"[!] {n_mismatch}/{n_frag} fragments returned a wrong line count "
            f"(those lines fell back to raw OCR — check the prompt).")
    verdict = "BEATS raw OCR" if cer_corr < cer_raw and lo > 0 else "does NOT beat raw OCR"
    log(f"VERDICT: {MODEL} {verdict}.")
    log("")

    # save per-line + divergences
    fields = list(rows[0].keys())
    with open(os.path.join(OUT_DIR, f"line_results{tag}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    # worst residual disagreements where the model changed the line
    div = [r for r in rows if r["corrected"] != r["ocr_line"]]
    div.sort(key=lambda r: r["cer_corr"], reverse=True)
    with open(os.path.join(OUT_DIR, f"divergences{tag}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(div[:300])
    log(f"Saved line_results.csv, divergences.csv (top {min(300,len(div))} for audit)")

    # ── manual-audit sample: random, stratified across CER bands, with a blank ──
    # 'verdict' column for you to label (hallucination / valid_variant / true_fix).
    audit = []
    for lo, hi in [(0.0, 0.10), (0.10, 0.30), (0.30, 1.01)]:
        band = [r for r in div if lo <= r["cer_raw"] < hi]
        random.shuffle(band)
        audit.extend(band[:20])          # up to 20 per band = ~60 lines to review
    for r in audit:
        r["effect"] = ("worsened" if r["cer_corr"] > r["cer_raw"] + 1e-9
                       else "improved" if r["cer_corr"] < r["cer_raw"] - 1e-9 else "changed_equal")
        r["verdict"] = ""                # you fill: hallucination / valid_variant / true_fix
    if audit:
        af = fields + ["effect", "verdict"]
        with open(os.path.join(OUT_DIR, f"divergence_audit{tag}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=af); w.writeheader(); w.writerows(audit)
        log(f"Saved divergence_audit{tag}.csv ({len(audit)} lines to label by hand)")

    # plot
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.2))
        x = [0, 1]
        ax.bar([i-0.2 for i in x], [cer_raw, wer_raw], width=0.4, label="Raw OCR", color="#2c6fbb")
        ax.bar([i+0.2 for i in x], [cer_corr, wer_corr], width=0.4, label=MODEL, color="#d1662a")
        for i,(a,b) in enumerate([(cer_raw,cer_corr),(wer_raw,wer_corr)]):
            ax.text(i-0.2, a+.005, f"{a:.2f}", ha="center", fontsize=9)
            ax.text(i+0.2, b+.005, f"{b:.2f}", ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(["CER", "WER"])
        ax.set_ylabel("error rate (lower is better)")
        cond = "with hints" if tag else "no hints"
        ax.set_title(f"OCR post-correction: raw vs {MODEL} ({cond})\n"
                     f"(worsened {100*worsened/n:.1f}% of lines)")
        ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, f"gemini_eval{tag}.png"), dpi=130)
        log(f"Saved gemini_eval{tag}.png")
    except Exception as e:
        log(f"(plot skipped: {e})")

    with open(os.path.join(OUT_DIR, f"summary{tag}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
