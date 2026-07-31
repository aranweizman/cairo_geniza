"""
rebuild_ocr.py  —  fix the page-concatenation bug

The old build_dataset() concatenated ALL NLI pages for each manuscript.
Princeton transcribes only ONE physical side (recto or verso).
This script:
  1. reads metadata.csv to get the nli_system_ids we need
  2. streams cairo_gniza_with_metadata.csv and writes one file per page
     e.g.  ocr_texts/T-S K15.96_p1.txt,  T-S K15.96_p2.txt, ...
  3. re-runs cleaning (pick_best_ocr_page chooses the right one)
  4. re-runs alignment

Run from princeton_data/:
  python3 rebuild_ocr.py
"""

import os, re, csv, random
from collections import defaultdict, Counter

# reuse everything from pipeline
from pipeline import (
    OCR_DIR, METADATA_CSV, CLEANED_REF, CLEANED_OCR, FINAL_DIR,
    CLEANING_LOG, PRINCETON_DIR, GNIZA_CSV,
    safe_filename, write_ocr_file, clean_ocr, strip_file_header,
    parse_scholars, clean_princeton, select_princeton_section, cer,
    pick_best_ocr_page, get_princeton_lines, get_ocr_lines,
    repair_alignment, dp_align, is_noise_line, clean_line_content,
    clean_output_line,
)

FIELDS = ["fragment_id","shelfmark","collection","doc_type","line_id",
          "ocr_line","ref_line","line_cer","alignment_confidence","split"]


# ----------------------------------------------------------------
# STEP A: rebuild OCR texts as per-page files
# ----------------------------------------------------------------

def rebuild_ocr_pages():
    """
    read metadata.csv → collect needed nli_system_ids
    stream NLI catalog → write one file per page
    """
    # load metadata
    frags = []
    with open(METADATA_CSV, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            frags.append(row)

    needed = {r["nli_system_id"]: safe_filename(r["shelfmark"]) for r in frags}
    print(f"Need OCR for {len(needed)} system IDs")

    # clear old OCR files (the old concatenated ones)
    removed = 0
    for fname in os.listdir(OCR_DIR):
        fpath = os.path.join(OCR_DIR, fname)
        if fname.endswith(".txt"):
            os.remove(fpath)
            removed += 1
    print(f"Removed {removed} old OCR files")

    # stream catalog, write per-page
    page_counters = defaultdict(int)
    written = defaultdict(set)

    print("Streaming NLI catalog (this takes a few minutes)...")
    count = 0
    with open(GNIZA_CSV, encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            nid = row.get("nli_system_id", "")
            if nid not in needed:
                continue

            text = row.get("clean_text") or row.get("text") or ""
            if not text.strip():
                continue

            try:
                pnum = int(row.get("page_num", 0) or 0)
            except (ValueError, TypeError):
                pnum = 0
            if pnum == 0:
                page_counters[nid] += 1
                pnum = page_counters[nid]

            # don't write the same page twice (catalog may have duplicates)
            if pnum in written[nid]:
                continue
            written[nid].add(pnum)

            safe = needed[nid]
            page_path = os.path.join(OCR_DIR, f"{safe}_p{pnum}.txt")
            write_ocr_file(page_path, nid, safe, text)
            count += 1

    total_frags_with_ocr = len(written)
    print(f"Wrote {count} page files for {total_frags_with_ocr} fragments")

    # report how many pages per fragment
    page_counts = Counter(len(v) for v in written.values())
    for n, c in sorted(page_counts.items()):
        print(f"  {c} fragments have {n} page(s)")


# ----------------------------------------------------------------
# STEP B: re-run cleaning (picks best page per fragment)
# ----------------------------------------------------------------

def run_cleaning_v2():
    os.makedirs(CLEANED_REF, exist_ok=True)
    os.makedirs(CLEANED_OCR, exist_ok=True)

    ref_files = {os.path.splitext(f)[0]: f for f in os.listdir(PRINCETON_DIR) if f.endswith(".txt")}

    # base names with at least one OCR page file
    ocr_basenames = set()
    for fname in os.listdir(OCR_DIR):
        m = re.match(r"^(.+)_p\d+\.txt$", fname)
        if m:
            ocr_basenames.add(m.group(1))

    common = sorted(ref_files.keys() & ocr_basenames)
    print(f"Cleaning {len(common)} fragments...")

    log_rows = []
    for fname in common:
        ref_raw = open(os.path.join(PRINCETON_DIR, ref_files[fname]), encoding="utf-8").read()
        scholars = parse_scholars(ref_raw)

        # quick proxy: use page 1 to pick which scholar to use
        proxy_path = os.path.join(OCR_DIR, fname + "_p1.txt")
        if not os.path.exists(proxy_path):
            for f2 in sorted(os.listdir(OCR_DIR)):
                if f2.startswith(fname + "_p") and f2.endswith(".txt"):
                    proxy_path = os.path.join(OCR_DIR, f2)
                    break

        if os.path.exists(proxy_path):
            proxy_ocr = clean_ocr(strip_file_header(open(proxy_path, encoding="utf-8").read()))
        else:
            proxy_ocr = ""

        if len(scholars) == 1:
            chosen = list(scholars.keys())[0]
        else:
            chosen = min(scholars,
                         key=lambda s: cer(clean_princeton(scholars[s])[:2000], proxy_ocr[:2000]))

        # pick the right OCR page using rough full Princeton text
        rough_ref = clean_princeton(scholars[chosen])
        ocr_clean, best_page, num_pages = pick_best_ocr_page(rough_ref, fname, OCR_DIR)

        # now select the matching Princeton section (drops margins, picks recto vs verso)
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
    # show how often each page was chosen
    page_usage = Counter(r["ocr_page_used"] for r in log_rows)
    for label, cnt in sorted(page_usage.items(), key=lambda x: -x[1])[:10]:
        print(f"  page {label}: {cnt} fragments")


# ----------------------------------------------------------------
# STEP C: re-run alignment (same as pipeline step 5)
# ----------------------------------------------------------------

def run_alignment_v2():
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

        pairs = repair_alignment(ref_lines, ocr_lines)
        fragment_ids.append(fname)

        for line_idx, (ref_l, ocr_l) in enumerate(pairs):
            if not ref_l or not ocr_l: continue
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
    print(f"\nTotal pairs: {len(rows)}")
    print(f"Confidence: {dict(conf)}")
    print(f"Splits: {dict(splits)}")
    print(f"Fragments -- Train:{len(train_set)} Val:{len(val_set)} Test:{len(test_set)}")


# ----------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------

if __name__ == "__main__":
    import sys
    step = sys.argv[1] if len(sys.argv) > 1 else "all"

    if step in ("A", "all"):
        print("=== Step A: rebuild per-page OCR files ===")
        rebuild_ocr_pages()

    if step in ("B", "all"):
        print("\n=== Step B: cleaning (pick best OCR page) ===")
        run_cleaning_v2()

    if step in ("C", "all"):
        print("\n=== Step C: alignment ===")
        run_alignment_v2()

    print("\nDone.")
