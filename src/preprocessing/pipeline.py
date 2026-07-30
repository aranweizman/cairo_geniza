"""
Cairo Geniza OCR alignment pipeline
Avigail Baruchin, Aran Weizman, Noam Kashi

Runs in order:
  1. extract shelfmarks from Princeton HTML files
  2. match to NLI catalog IDs (exact + normalized)
  3. build raw dataset folder (princeton_transcriptions/ + ocr_texts/)
  4. clean both sides (editorial marks, garbage chars, pick best scholar)
  5. align at line level → aligned_pairs.tsv + train/val/test splits

Run from inside princeton_data/:
  python3 pipeline.py

The heavy file (cairo_gniza_with_metadata.csv) is streamed, not loaded at once.
"""

import os, re, csv, random
from collections import defaultdict, Counter
from difflib import SequenceMatcher

# --- paths (relative to princeton_data/) ---
PGP_TEXT_DIR = "pgp-text"
GNIZA_CSV    = "../insultin_in_the_gniza/cairo_gniza_with_metadata.csv"
OUTPUT_DIR   = "ocr_dataset"
PRINCETON_DIR = os.path.join(OUTPUT_DIR, "princeton_transcriptions")
OCR_DIR       = os.path.join(OUTPUT_DIR, "ocr_texts")
METADATA_CSV  = os.path.join(OUTPUT_DIR, "metadata.csv")
CLEANED_REF   = os.path.join(OUTPUT_DIR, "cleaned", "princeton")
CLEANED_OCR   = os.path.join(OUTPUT_DIR, "cleaned", "ocr")
FINAL_DIR     = os.path.join(OUTPUT_DIR, "final")
CLEANING_LOG  = os.path.join(OUTPUT_DIR, "cleaned", "cleaning_summary.csv")

METADATA_FIELDS = ["pgpid", "shelfmark", "document_type", "nli_system_id"]


# ============================================================
# UTILITIES
# ============================================================

def safe_filename(s):
    # windows and mac both hate these chars in filenames
    return re.sub(r'[/:\\*?"<>|]', "_", s).strip()


def normalize_sig(sig):
    """
    strip library prefixes so we can compare shelfmarks across institutions.
    adapted from the user's original normalize_sig in final_matching_code.py
    """
    if not sig:
        return ""
    sig = sig.strip()
    prefixes = [
        r"SP\s+RNL\s+", r"SP\s+EVR\s+", r"CUL\s*:\s*",
        r"The\s+British\s+Library\s+", r"The\s+Bodleian\s+Lib[^,]*,?\s*"
    ]
    for p in prefixes:
        sig = re.sub(p, "", sig, flags=re.I)
    sig = re.sub(r"\bYevr\.?\s*", "EVR ", sig, flags=re.I)
    sig = re.sub(r"\bOR\b\.?\s*", "Or.", sig)
    return re.sub(r"\s+", " ", sig).lower().strip(" .,-:()")


def cer(ref, hyp):
    # character error rate, standard edit distance
    if not ref:
        return 1.0
    ref, hyp = list(ref), list(hyp)
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if ref[i-1] == hyp[j-1] else 1 + min(prev, dp[j], dp[j-1])
            prev = temp
    return dp[n] / len(ref)


# ============================================================
# STEP 1 — EXTRACT PRINCETON SHELFMARKS
# ============================================================

def load_princeton(base_dir):
    """
    walk pgp-text/, collect every fragment that has at least one transcription file.
    returns list of dicts: pgpid, shelfmark, document_type, sources (list of scholar names)
    """
    fragments = {}

    for bucket in os.listdir(base_dir):
        bucket_path = os.path.join(base_dir, bucket)
        if not os.path.isdir(bucket_path):
            continue

        for pgp_folder in os.listdir(bucket_path):
            pgp_path = os.path.join(bucket_path, pgp_folder)
            if not os.path.isdir(pgp_path):
                continue

            # grab the shelfmark from any metadata file we find
            shelfmark = None
            doc_type  = ""
            sources   = []

            for fname in os.listdir(pgp_path):
                if "_transcription" not in fname and "_edition" not in fname:
                    continue
                # filename format: PGPID{id}_s{N}_{scholar}_{type}.html or .txt
                m = re.match(r"PGPID(\d+)_s\d+_(.+?)_(transcription|edition)\.(html|txt)$", fname)
                if not m:
                    continue
                pgpid   = m.group(1)
                scholar = m.group(2)
                sources.append(scholar)

                # try to get shelfmark from a nearby metadata HTML
                if shelfmark is None:
                    meta_candidates = [f for f in os.listdir(pgp_path) if "metadata" in f.lower()]
                    for mc in meta_candidates:
                        raw = open(os.path.join(pgp_path, mc), encoding="utf-8", errors="ignore").read()
                        sm_match = re.search(r"shelfmark[\"']?\s*:\s*[\"']([^\"'<]+)[\"']", raw, re.I)
                        if sm_match:
                            shelfmark = sm_match.group(1).strip()
                        dt_match = re.search(r"document_type[\"']?\s*:\s*[\"']([^\"'<]+)[\"']", raw, re.I)
                        if dt_match:
                            doc_type = dt_match.group(1).strip()

                    if shelfmark is None:
                        # fall back: use folder name or pgpid
                        shelfmark = pgp_folder

                if pgpid not in fragments:
                    fragments[pgpid] = {
                        "pgpid": pgpid,
                        "shelfmark": shelfmark or pgp_folder,
                        "document_type": doc_type,
                        "sources": list(set(sources)),
                        "pgp_path": pgp_path,
                    }
                else:
                    fragments[pgpid]["sources"] = list(set(fragments[pgpid]["sources"] + sources))

    return list(fragments.values())


# ============================================================
# STEP 2 — MATCH TO NLI CATALOG
# ============================================================

def match_with_gniza(fragments, gniza_csv):
    """
    stream the 51M-row NLI csv, build a shelfmark→nli_id lookup,
    then match each Princeton fragment by exact or normalized shelfmark.
    """
    # index Princeton shelfmarks
    exact_index = {}
    norm_index  = {}
    for f in fragments:
        sm = f["shelfmark"]
        # joined shelfmarks like "A + B" — index both parts
        parts = [p.strip() for p in sm.split(" + ")]
        for part in parts:
            exact_index[part.lower()] = f
            norm_index[normalize_sig(part)] = f

    # stream gniza csv — too big to load at once
    gniza_exact = {}
    gniza_norm  = {}
    print("Streaming NLI catalog... (this takes a minute)")
    with open(gniza_csv, encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sm_raw = row.get("xml_shelf_mark", "") or row.get("shelfmark", "")
            nli_id = row.get("nli_system_id", "")
            if not sm_raw or not nli_id:
                continue
            key_exact = sm_raw.strip().lower()
            key_norm  = normalize_sig(sm_raw)
            if key_exact not in gniza_exact:
                gniza_exact[key_exact] = nli_id
            if key_norm not in gniza_norm:
                gniza_norm[key_norm] = nli_id

    # now match
    matched = {}
    for f in fragments:
        parts = [p.strip() for p in f["shelfmark"].split(" + ")]
        for part in parts:
            key_e = part.lower()
            key_n = normalize_sig(part)
            if key_e in gniza_exact:
                matched[f["pgpid"]] = {"nli_id": gniza_exact[key_e], "match_type": "exact"}
                break
            if key_n in gniza_norm:
                matched[f["pgpid"]] = {"nli_id": gniza_norm[key_n], "match_type": "normalized"}
                break

    return matched


# ============================================================
# STEP 3 — BUILD RAW DATASET FOLDER
# ============================================================

def write_princeton_file(path, pgpid, shelfmark, scholar_texts):
    """one file per fragment; multiple scholars separated by ---"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"pgpid:{pgpid}  shelfmark:{shelfmark}  sources:{', '.join(scholar_texts.keys())}\n\n")
        for scholar, text in scholar_texts.items():
            f.write(f"[{scholar}]\n{text}\n\n---\n\n")


def write_ocr_file(path, nli_id, shelfmark, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"nli_system_id:{nli_id}  shelfmark:{shelfmark}\n\n{text}\n")


def build_dataset(fragments, matched, gniza_csv):
    """
    create ocr_dataset/princeton_transcriptions/ and ocr_texts/
    only for fragments with an exact NLI match.

    KEY FIX: store each NLI page as a separate file (safe_p1.txt, safe_p2.txt, ...)
    instead of concatenating them all. Princeton transcribes one physical side;
    during cleaning we pick whichever page best matches the Princeton text.
    """
    os.makedirs(PRINCETON_DIR, exist_ok=True)
    os.makedirs(OCR_DIR, exist_ok=True)

    # collect nli ids we need so we only store those
    needed_nli = {v["nli_id"] for v in matched.values()}

    # ocr_pages[nli_id][page_num] = text
    # page_num comes from the catalog; default to sequential if missing
    ocr_pages = defaultdict(dict)
    page_counters = defaultdict(int)

    print("Streaming NLI catalog for OCR texts (storing per-page)...")
    with open(gniza_csv, encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            nid = row.get("nli_system_id", "")
            if nid not in needed_nli:
                continue
            # prefer clean_text; fall back to text
            text = row.get("clean_text") or row.get("text") or ""
            if not text.strip():
                continue
            # get page number — catalog has page_num column; fall back to counter
            try:
                pnum = int(row.get("page_num", 0) or 0)
            except (ValueError, TypeError):
                pnum = 0
            if pnum == 0:
                page_counters[nid] += 1
                pnum = page_counters[nid]
            ocr_pages[nid][pnum] = text

    meta_rows = []
    for frag in fragments:
        pid = frag["pgpid"]
        if pid not in matched:
            continue
        nli_id = matched[pid]["nli_id"]
        sm     = frag["shelfmark"]
        safe   = safe_filename(sm)

        # write princeton file — gather text from pgp_path
        scholar_texts = {}
        for fname in os.listdir(frag["pgp_path"]):
            m = re.match(r"PGPID\d+_s\d+_(.+?)_(transcription|edition)\.(html|txt)$", fname)
            if not m:
                continue
            scholar = m.group(1)
            raw = open(os.path.join(frag["pgp_path"], fname), encoding="utf-8", errors="ignore").read()
            # strip HTML tags if present
            raw = re.sub(r"<[^>]+>", " ", raw)
            raw = re.sub(r"\s+", " ", raw).strip()
            scholar_texts[scholar] = raw

        if scholar_texts:
            write_princeton_file(os.path.join(PRINCETON_DIR, safe + ".txt"), pid, sm, scholar_texts)

        # write one file per NLI page so cleaning can pick the right one
        if nli_id in ocr_pages:
            pages = ocr_pages[nli_id]
            for pnum, ptext in sorted(pages.items()):
                page_path = os.path.join(OCR_DIR, f"{safe}_p{pnum}.txt")
                write_ocr_file(page_path, nli_id, sm, ptext)

        meta_rows.append({"pgpid": pid, "shelfmark": sm,
                           "document_type": frag["document_type"], "nli_system_id": nli_id})

    with open(METADATA_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METADATA_FIELDS)
        w.writeheader()
        w.writerows(meta_rows)

    print(f"Dataset built: {len(meta_rows)} fragments")


# ============================================================
# STEP 4 — CLEAN
# ============================================================

# Coptic, Greek extended, Braille, Arabic Presentation Forms — all OCR garbage
GARBAGE_CHARS = re.compile(r"[Ⲁ-⳿Ͱ-Ͽ⠀-⣿ﭐ-﷿]")


# Headers that mark a new physical section in Princeton transcriptions.
# We split on these and keep only main-body sections.
_SECTION_HEADER = re.compile(
    r"""^
    (
        (recto|verso)(\s*[-,]?\s*(right|left|top|upper|bottom|lower)?\s*(margin|address|col\.|column)?)? |
        (right|left|top|upper|bottom|lower)\s+margin |
        col(\.|umn)?\s*\d |
        address |
        notes |
        response |
        upside.down |
        perpendicular |
        fragment\s+\w
    )
    [\s.:,\-]*$           # nothing else on the line
    """,
    re.I | re.VERBOSE
)

# Headers that introduce MARGIN or ADDRESS content we don't want.
# These sections are physically in a different part of the manuscript
# and OCR never puts them in the same sequence as the main body.
_MARGIN_SECTION = re.compile(
    r"""^
    (
        (recto|verso)\s*[-,]\s*(right|left|top|upper|bottom|lower)\s+margin |
        (right|left|top|upper|bottom|lower)\s+margin |
        address |
        upside.down |
        perpendicular
    )
    [\s.:,\-]*$
    """,
    re.I | re.VERBOSE
)


def split_princeton_sections(text):
    """
    Split a Princeton transcription into named sections based on section headers.
    Returns list of (section_name, text) tuples in document order.

    Princeton editors write the main body first, then add separate sections for
    margin notes, address panels, etc.  We need to know which section is which
    so we can throw away the parts that OCR can't align with.
    """
    sections = []
    current_name = "main"
    current_lines = []

    for line in text.split("\n"):
        stripped = line.strip()
        if _SECTION_HEADER.match(stripped) and len(stripped) < 60:
            # flush current section
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_name, body))
            # keep the FULL header as the key (don't truncate at comma)
            # so "recto, right margin" stays distinct from bare "recto"
            current_name = stripped.lower().strip()
            current_lines = []
        else:
            current_lines.append(line)

    body = "\n".join(current_lines).strip()
    if body:
        sections.append((current_name, body))

    return sections


def clean_princeton(text):
    # drop correction notes, insertions, lacuna markers
    text = re.sub(r"\(צ\"ל[^)]*\)", "", text)
    text = re.sub(r"//[^/]*//",      "", text)
    text = re.sub(r"[\[\]?]",        "", text)
    # remove section headers that survived as standalone lines
    text = re.sub(r"(?m)^\s*(recto|verso)[.:,]?\s*$", "", text, flags=re.I)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def select_princeton_section(ref_text, ocr_clean):
    """
    Princeton transcriptions often interleave main-body text with margin notes,
    address panels, and perpendicular writing.  OCR reads the page in image
    order and never puts margin text in sequence with main body lines.

    Strategy:
      - DROP sections identified as margins, address, upside-down, perpendicular
      - KEEP everything else (main body, recto label, verso label, columns)
        and concatenate in document order
      - The DP aligner handles any remaining gaps between OCR and Princeton

    We do NOT try to choose recto vs verso — both belong to the same manuscript
    and the DP will align whichever lines the OCR actually covered.
    """
    sections = split_princeton_sections(ref_text)

    # keep only non-margin sections
    kept = []
    for name, body in sections:
        if _MARGIN_SECTION.match(name.strip()):
            continue   # margin / address / perpendicular — skip
        cleaned = clean_princeton(body)
        if cleaned.strip():
            kept.append(cleaned)

    if not kept:
        return clean_princeton(ref_text)   # everything was margins — use full text

    return "\n".join(kept)


HEB_RE = re.compile(r'[\u05d0-\u05ea\u05f0-\u05f4]')


def clean_line_content(line):
    """strip within-line editor markup that survived the initial clean pass"""
    line = line.replace('&nbsp;', ' ')
    line = re.sub(r'⟦[^⟧]*⟧', '', line)      # ⟦emendation⟧
    line = re.sub(r'[/\\]{2}[^/\\]*[/\\]{2}', '', line)  # //insertion//
    line = re.sub(r'\s/\s', ' ', line)         # poetry / dividers
    line = re.sub(r'[↑↓†‡]', '', line)
    line = re.sub(r'[{}]', '', line)
    line = re.sub(r'  +', ' ', line)
    return line.strip()


def clean_output_line(line):
    """
    Final clean applied to both columns just before writing the CSV.
    Removes characters that are editorial markup or OCR artifacts rather
    than actual manuscript content.  Keeps Hebrew/Judeo-Arabic text intact.

    Characters removed:
      ⟦⟧          — emendation brackets (content already removed by earlier pass)
      (!), (?)    — scholarly uncertainty markers
      (צ"ל ...)   — correction notes
      ...  ..     — lacunae markers (sequences of dots)
      ½           — fraction symbol used in accounting docs, not letter content
      \xa0        — non-breaking space
      < >         — angle brackets (occasional OCR artifact)
      |           — vertical bar (column separator artifact)
      //...//     — insertion markers
    """
    if not line:
        return line
    line = line.replace('\xa0', ' ')
    line = re.sub(r'⟦[^⟧]*⟧', '', line)              # ⟦emendation⟧ — closed bracket
    line = re.sub(r'[⟦⟧]', '', line)                  # any remaining unclosed brackets
    line = re.sub(r'[/\\]{2}[^/\\]*[/\\]{2}', '', line)  # //insertion//
    line = re.sub(r'\(צ"ל[^)]*\)', '', line)          # correction notes
    line = re.sub(r'\([!?]\)', '', line)               # (!) and (?)
    line = re.sub(r'½', '', line)                      # fraction symbol
    line = re.sub(r'[<>|]', '', line)                  # OCR artifacts
    line = re.sub(r'\.{2,}', '', line)                 # 2+ consecutive dots
    # spaced-dot lacunae: ". . . ." patterns (single dots separated by spaces)
    line = re.sub(r'(\.\s){2,}\.?', '', line)
    line = re.sub(r'^\s*\.\s*$', '', line)             # lone dot on a line
    line = re.sub(r'\s+', ' ', line)                   # collapse whitespace
    return line.strip()


def is_noise_line(line):
    """lines that carry no useful transcription content"""
    l = line.strip()
    if not l: return True
    if re.match(r'^[IVX]{1,4}[,.\s]+\d+[ab]?\.*$', l): return True  # "II, 69a"
    if re.match(r'^[\s.…·*\-]+$', l): return True  # lacunae only
    if re.match(r'^[\s#{}½\d/\\|]+$', l): return True  # symbols only
    if re.match(r'^(Main|Notes|Recto|Verso|Fragment|Col\.|Column)\.?\s*\d*$', l, re.I): return True
    if len(HEB_RE.findall(l)) < 2: return True  # fewer than 2 Hebrew chars
    return False


def line_key(line):
    """
    first 15 Hebrew chars as alignment key.
    allows SequenceMatcher to find real matches between OCR and Princeton
    despite OCR errors — two lines that start with the same Hebrew chars
    are almost certainly the same line.
    """
    heb = re.sub(r'[^\u05d0-\u05ea\u05f0-\u05f4]', '', line)
    heb = heb.replace('יי', 'י')  # strip common OCR doubling artifact
    key = heb[:15]
    return key if len(key) >= 3 else line[:20].strip()


def clean_ocr(text):
    # remove garbage unicode blocks, brackets, HTML entities
    text = GARBAGE_CHARS.sub("", text)
    text = re.sub(r"[\[\]?]", "", text)
    text = text.replace('&nbsp;', ' ')
    text = re.sub(r"\.{3,}", "…", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_scholars(raw_text):
    """split a multi-scholar Princeton file into {scholar: text}"""
    # strip the header line
    lines = raw_text.strip().split("\n")
    if lines and lines[0].startswith("pgpid:"):
        lines = lines[1:]
    body = "\n".join(lines).strip()

    blocks = re.split(r"\n\n---\n\n", body)
    scholars = {}
    for block in blocks:
        blines = block.strip().split("\n")
        if blines and blines[0].startswith("[") and blines[0].endswith("]"):
            name = blines[0][1:-1].strip()
            scholars[name] = "\n".join(blines[1:]).strip()
        else:
            scholars.setdefault("unknown", block.strip())
    return scholars


def strip_file_header(text):
    lines = text.strip().split("\n")
    if lines and (lines[0].startswith("pgpid:") or lines[0].startswith("nli_system_id:")):
        lines = lines[1:]
    return "\n".join(lines)


def pick_best_ocr_page(ref_clean, safe_name, ocr_dir):
    """
    After the page-per-file fix, OCR dir has safe_p1.txt, safe_p2.txt, etc.
    This function finds all pages for a fragment and returns the text of the
    page (or page pair) whose CER against Princeton is lowest.

    Why page pairs? Some Princeton transcriptions cover both sides of a leaf.
    We try: each single page, page1+page2, page2+page3, page3+page4.
    """
    # find all page files for this fragment
    page_files = {}
    for fname in os.listdir(ocr_dir):
        m = re.match(rf"^{re.escape(safe_name)}_p(\d+)\.txt$", fname)
        if m:
            page_files[int(m.group(1))] = fname

    if not page_files:
        # fallback: old-style single file (shouldn't exist after rebuild, but be safe)
        single = os.path.join(ocr_dir, safe_name + ".txt")
        if os.path.exists(single):
            return clean_ocr(strip_file_header(open(single, encoding="utf-8").read())), "all", 1
        return None, None, 0

    page_nums = sorted(page_files.keys())

    # build candidates: each single page + consecutive pairs
    candidates = []
    for p in page_nums:
        text = clean_ocr(strip_file_header(
            open(os.path.join(ocr_dir, page_files[p]), encoding="utf-8").read()
        ))
        candidates.append((f"p{p}", text))

    for i in range(len(page_nums) - 1):
        p1, p2 = page_nums[i], page_nums[i+1]
        if p2 == p1 + 1:  # only adjacent pages
            t1 = clean_ocr(strip_file_header(
                open(os.path.join(ocr_dir, page_files[p1]), encoding="utf-8").read()
            ))
            t2 = clean_ocr(strip_file_header(
                open(os.path.join(ocr_dir, page_files[p2]), encoding="utf-8").read()
            ))
            candidates.append((f"p{p1}+p{p2}", t1 + "\n" + t2))

    if not ref_clean.strip():
        best_label, best_text = candidates[0][0], candidates[0][1]
    else:
        best_label, best_text = min(
            candidates,
            key=lambda ct: cer(ref_clean[:2000], ct[1][:2000])  # sample for speed
        )

    return best_text, best_label, len(page_nums)


def run_cleaning():
    os.makedirs(CLEANED_REF, exist_ok=True)
    os.makedirs(CLEANED_OCR, exist_ok=True)

    ref_files = {os.path.splitext(f)[0]: f for f in os.listdir(PRINCETON_DIR) if f.endswith(".txt")}

    # get the set of fragment base names that have at least one OCR page file
    ocr_basenames = set()
    for fname in os.listdir(OCR_DIR):
        m = re.match(r"^(.+)_p\d+\.txt$", fname)
        if m:
            ocr_basenames.add(m.group(1))
        elif fname.endswith(".txt"):
            # old-style fallback
            ocr_basenames.add(os.path.splitext(fname)[0])

    common = sorted(ref_files.keys() & ocr_basenames)
    print(f"Cleaning {len(common)} fragments...")

    log_rows = []
    for fname in common:
        ref_raw = open(os.path.join(PRINCETON_DIR, ref_files[fname]), encoding="utf-8").read()

        scholars = parse_scholars(ref_raw)

        # for scholar selection we need a rough OCR reference — use page 1 as proxy
        proxy_page = os.path.join(OCR_DIR, fname + "_p1.txt")
        if not os.path.exists(proxy_page):
            # try the first page we find
            for f2 in sorted(os.listdir(OCR_DIR)):
                if f2.startswith(fname + "_p") and f2.endswith(".txt"):
                    proxy_page = os.path.join(OCR_DIR, f2)
                    break

        if os.path.exists(proxy_page):
            proxy_ocr = clean_ocr(strip_file_header(open(proxy_page, encoding="utf-8").read()))
        else:
            proxy_ocr = ""

        if len(scholars) == 1:
            chosen = list(scholars.keys())[0]
        else:
            # use full clean text (all sections) for scholar selection
            chosen = min(scholars, key=lambda s: cer(clean_princeton(scholars[s])[:2000], proxy_ocr[:2000]))

        # pick the right OCR page first (needs a rough Princeton text)
        rough_ref = clean_princeton(scholars[chosen])
        ocr_clean, best_page, num_pages = pick_best_ocr_page(rough_ref, fname, OCR_DIR)

        # now that we know which OCR page we're using, pick the matching
        # Princeton section (drops margin/address content, selects recto vs verso)
        ref_clean = select_princeton_section(scholars[chosen], ocr_clean or "")

        if not ref_clean.strip() or not ocr_clean or not ocr_clean.strip():
            continue

        open(os.path.join(CLEANED_REF, fname + ".txt"), "w", encoding="utf-8").write(ref_clean)
        open(os.path.join(CLEANED_OCR, fname + ".txt"), "w", encoding="utf-8").write(ocr_clean)

        log_rows.append({
            "filename":       fname,
            "scholar_used":   chosen,
            "num_scholars":   len(scholars),
            "ocr_page_used":  best_page or "?",
            "num_pages":      num_pages,
            "ref_len":        len(ref_clean),
            "ocr_len":        len(ocr_clean),
        })

    with open(CLEANING_LOG, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename","scholar_used","num_scholars",
                                          "ocr_page_used","num_pages","ref_len","ocr_len"])
        w.writeheader()
        w.writerows(log_rows)

    print(f"Cleaned {len(log_rows)} fragments")


# ============================================================
# STEP 5 — LINE ALIGNMENT
# ============================================================

_ARABIC_SCRIPT = re.compile(r'[؀-ۿ؀-ۿ]')
_HEB_CHARS     = re.compile(r'[א-תװ-״]')

def is_noise_line(line):
    """
    Returns True for lines that should be dropped before alignment.
    We want to keep real manuscript content — even with bad OCR —
    and drop only structural noise, editorial metadata, and empty lines.
    """
    l = line.strip()
    if not l: return True
    if len(l) < 4: return True

    # Roman-numeral page/volume references: "II, 69a", "IV 12b"
    if re.match(r'^[IVX]{1,4}[,.\s]+\d+[ab]?\.*$', l): return True

    # Lines that are purely punctuation / lacunae / symbols
    if re.match(r'^[\s.…·*\-]+$', l): return True
    if re.match(r'^[\s#{}½\d/\\|]+$', l): return True

    # Section-label lines (the header itself, not the content)
    if re.match(r'^(Main|Notes|Recto|Verso|Fragment|Col\.|Column)\.?\s*\d*$', l, re.I): return True

    # Scholarly citation lines added by Princeton editors, e.g.:
    #   "ENA 2804, f. 7, ed. Gil, Palestine"
    #   "T-S 8J7.7, ed. Goitein"
    if re.search(r'\bed\.\s+\w|vol\.\s*\d|pt\.\s*\d', l, re.I): return True
    if re.match(r'^[A-Z]{1,4}\s+\d[\d.\s]*,\s+f\.', l): return True  # "ENA 2804, f. 7"

    # Lines that are >50% lacunae markers (dots, spaces, brackets)
    # These are heavily damaged lines with no real content
    lacunae = len(re.findall(r'[.\s…\[\]]', l))
    if len(l) > 5 and lacunae / len(l) > 0.5: return True

    # Arabic-script lines in an otherwise Hebrew-script document.
    # Judeo-Arabic uses Hebrew characters; pure Arabic-script sections
    # in Princeton are separate document layers that OCR won't cover.
    arabic_chars = len(_ARABIC_SCRIPT.findall(l))
    hebrew_chars = len(_HEB_CHARS.findall(l))
    if arabic_chars > hebrew_chars and arabic_chars > 3: return True

    # Fewer than 2 Hebrew characters = no useful content
    if hebrew_chars < 2: return True

    return False


def get_princeton_lines(path):
    # read Princeton file, strip noise lines that would shift positions
    result = []
    for l in open(path, encoding="utf-8"):
        l = clean_line_content(l)
        if is_noise_line(l): continue
        l = l.strip()
        if l: result.append(l)
    return result


def get_ocr_lines(path):
    # keep ALL OCR lines including short ones.
    # short OCR lines = OCR failure on a real manuscript line.
    # keeping them as positional holders keeps subsequent lines synced.
    result = []
    for l in open(path, encoding="utf-8"):
        l = clean_line_content(l).strip()
        if l: result.append(l)
    return result


def positional_align(ref_lines, ocr_lines):
    # pair by position: line N of OCR = line N of Princeton.
    # both read the same manuscript in order, so position is the right signal.
    pairs = []
    for i in range(max(len(ref_lines), len(ocr_lines))):
        r = ref_lines[i] if i < len(ref_lines) else None
        o = ocr_lines[i] if i < len(ocr_lines) else None
        pairs.append((r, o))
    return pairs


def dp_align(ref_lines, ocr_lines, gap_cost=0.8, band=20):
    """
    Banded dynamic-programming line alignment.

    Why DP instead of greedy:
      A greedy scan only looks at the current position and a small window.
      If the offset was introduced many lines back (e.g., OCR has an extra
      line at row 5 and Princeton doesn't), every subsequent line is shifted
      by 1.  The greedy pass may not notice because individual CER values
      are just "bad OCR" rather than obviously wrong.  DP considers the
      entire fragment at once and finds the globally cheapest set of gaps.

    gap_cost:
      Cost of inserting a gap (leaving one side unmatched).  Set high (0.8)
      so we only introduce a gap when matching two lines would cost MORE than
      0.8 CER — i.e., the lines clearly don't correspond at all.
      Lines with real-but-bad OCR (CER 0.3–0.7) are KEPT as pairs; they are
      training examples, not alignment errors.

    band:
      Max offset we allow between ref and ocr positions.  band=10 handles
      up to 10 accumulated insertions/deletions in either direction.
      Keeps complexity O(n * band) instead of O(n^2).
    """
    m, n = len(ref_lines), len(ocr_lines)
    INF = float('inf')

    # dp[i][j] = min total cost aligning ref[:i] with ocr[:j]
    # back[i][j] = how we got there: 'match', 'gap_ocr' (ref skipped), 'gap_ref' (ocr skipped)
    dp   = [[INF] * (n + 1) for _ in range(m + 1)]
    back = [[None] * (n + 1) for _ in range(m + 1)]

    dp[0][0] = 0.0
    for i in range(1, m + 1):
        if i <= band:
            dp[i][0] = i * gap_cost
            back[i][0] = 'gap_ocr'
    for j in range(1, n + 1):
        if j <= band:
            dp[0][j] = j * gap_cost
            back[0][j] = 'gap_ref'

    for i in range(1, m + 1):
        j_lo = max(1, i - band)
        j_hi = min(n, i + band)
        for j in range(j_lo, j_hi + 1):
            # option 1: align ref[i-1] with ocr[j-1]
            match_c = cer(ref_lines[i-1], ocr_lines[j-1])
            if dp[i-1][j-1] + match_c < dp[i][j]:
                dp[i][j]   = dp[i-1][j-1] + match_c
                back[i][j] = 'match'
            # option 2: gap in OCR side (ref[i-1] has no matching OCR line)
            if dp[i-1][j] + gap_cost < dp[i][j]:
                dp[i][j]   = dp[i-1][j] + gap_cost
                back[i][j] = 'gap_ocr'
            # option 3: gap in ref side (ocr[j-1] has no matching Princeton line)
            if dp[i][j-1] + gap_cost < dp[i][j]:
                dp[i][j]   = dp[i][j-1] + gap_cost
                back[i][j] = 'gap_ref'

    # traceback from (m, n)
    pairs = []
    i, j = m, n
    while i > 0 or j > 0:
        move = back[i][j] if (i >= 0 and j >= 0) else None
        if move == 'match':
            pairs.append((ref_lines[i-1], ocr_lines[j-1]))
            i -= 1; j -= 1
        elif move == 'gap_ocr':
            pairs.append((ref_lines[i-1], None))   # ref line with no OCR match
            i -= 1
        elif move == 'gap_ref':
            pairs.append((None, ocr_lines[j-1]))   # OCR line with no ref match
            j -= 1
        else:
            # shouldn't happen, but drain safely
            if i > 0:
                pairs.append((ref_lines[i-1], None)); i -= 1
            elif j > 0:
                pairs.append((None, ocr_lines[j-1])); j -= 1

    pairs.reverse()
    return pairs


# keep old name as alias so rebuild_ocr.py and any other callers still work
repair_alignment = dp_align


def run_alignment():
    os.makedirs(FINAL_DIR, exist_ok=True)

    doc_types = {}
    with open(METADATA_CSV, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            safe = re.sub(r'[/:\\*?"<>|]', "_", row["shelfmark"]).strip()
            doc_types[safe] = row.get("document_type", "")

    ref_files = {os.path.splitext(f)[0]: f for f in os.listdir(CLEANED_REF) if f.endswith(".txt")}
    ocr_files = {os.path.splitext(f)[0]: f for f in os.listdir(CLEANED_OCR) if f.endswith(".txt")}
    common    = sorted(ref_files.keys() & ocr_files.keys())
    print(f"Aligning {len(common)} fragments...")

    rows = []
    fragment_ids = []

    for idx, fname in enumerate(common):
        if idx % 500 == 0:
            print(f"  {idx}/{len(common)}")

        ref_lines = get_princeton_lines(os.path.join(CLEANED_REF, ref_files[fname]))
        ocr_lines = get_ocr_lines(os.path.join(CLEANED_OCR, ocr_files[fname]))

        if len(ref_lines) < 2 or len(ocr_lines) < 2:
            continue

        ref_lines = ref_lines[:300]
        ocr_lines = ocr_lines[:300]

        shelfmark = fname.replace("_", " ")
        if shelfmark.lower().startswith("t-s"):    collection = "Taylor-Schechter"
        elif "ena" in shelfmark.lower():            collection = "ENA"
        elif "bodl" in shelfmark.lower():           collection = "Bodleian"
        elif "jrl" in shelfmark.lower():            collection = "JRL"
        else:                                       collection = "other"

        # DP alignment — finds globally optimal gap placement
        pairs = dp_align(ref_lines, ocr_lines)
        fragment_ids.append(fname)

        for line_idx, (ref_l, ocr_l) in enumerate(pairs):
            if not ref_l or not ocr_l: continue   # gap rows: skip for training output
            # apply final output cleaning to remove lacunae/editorial symbols
            ref_l = clean_output_line(ref_l)
            ocr_l = clean_output_line(ocr_l)
            if len(ref_l) < 5 or len(ocr_l) < 5: continue
            line_cer   = round(cer(ref_l, ocr_l), 4)
            if line_cer > 1.5: continue
            confidence = "high" if line_cer < 0.2 else ("medium" if line_cer < 0.5 else "low")
            rows.append({
                "fragment_id": fname, "shelfmark": shelfmark, "collection": collection,
                "doc_type": doc_types.get(fname, ""),
                "line_id": f"{fname}_{line_idx:04d}",
                "ocr_line": ocr_l, "ref_line": ref_l,
                "line_cer": line_cer, "alignment_confidence": confidence, "split": "",
            })

    random.seed(42)
    frag_list = list(set(fragment_ids))
    random.shuffle(frag_list)
    n = len(frag_list)
    train_set = set(frag_list[:int(0.8*n)])
    val_set   = set(frag_list[int(0.8*n):int(0.9*n)])
    test_set  = set(frag_list[int(0.9*n):])
    for r in rows:
        if r["fragment_id"] in train_set:    r["split"] = "train"
        elif r["fragment_id"] in val_set:    r["split"] = "val"
        else:                                r["split"] = "test"

    FIELDS = ["fragment_id","shelfmark","collection","doc_type","line_id",
              "ocr_line","ref_line","line_cer","alignment_confidence","split"]

    def write_csv(path, data):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(data)

    write_csv(os.path.join(FINAL_DIR, "aligned_pairs.csv"), rows)
    write_csv(os.path.join(FINAL_DIR, "train.csv"),  [r for r in rows if r["split"]=="train"])
    write_csv(os.path.join(FINAL_DIR, "val.csv"),    [r for r in rows if r["split"]=="val"])
    write_csv(os.path.join(FINAL_DIR, "test.csv"),   [r for r in rows if r["split"]=="test"])

    conf   = Counter(r["alignment_confidence"] for r in rows)
    splits = Counter(r["split"] for r in rows)
    print(f"Total pairs: {len(rows)}")
    print(f"Confidence: {dict(conf)}")
    print(f"Splits: {dict(splits)}")
    print(f"Fragments -- Train:{len(train_set)} Val:{len(val_set)} Test:{len(test_set)}")

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    import sys
    step = sys.argv[1] if len(sys.argv) > 1 else "all"

    if step in ("1", "all"):
        print("=== Step 1: loading Princeton data ===")
        fragments = load_princeton(PGP_TEXT_DIR)
        print(f"  found {len(fragments)} fragments with transcriptions")

    if step in ("2", "all"):
        print("=== Step 2: matching to NLI catalog ===")
        matched = match_with_gniza(fragments, GNIZA_CSV)
        print(f"  matched {len(matched)}/{len(fragments)}")

    if step in ("3", "all"):
        print("=== Step 3: building raw dataset ===")
        build_dataset(fragments, matched, GNIZA_CSV)

    if step in ("4", "all"):
        print("=== Step 4: cleaning ===")
        run_cleaning()

    if step in ("5", "all"):
        print("=== Step 5: line alignment ===")
        run_alignment()

    print("Pipeline complete.")
