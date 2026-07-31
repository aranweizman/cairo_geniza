import os
import re
import csv
from collections import defaultdict

PGP_TEXT_DIR = "pgp-text"
GNIZA_CSV    = "cairo_gniza_with_metadata.csv"
OUTPUT_DIR   = "ocr_dataset"

PRINCETON_DIR = os.path.join(OUTPUT_DIR, "princeton_transcriptions")
OCR_DIR       = os.path.join(OUTPUT_DIR, "ocr_texts")
METADATA_CSV  = os.path.join(OUTPUT_DIR, "metadata.csv")

METADATA_FIELDS = ["pgpid", "shelfmark", "document_type", "nli_system_id"]


def safe_filename(s):
    return re.sub(r'[/:\\*?"<>|]', "_", s).strip()


def normalize(sig):
    if not sig:
        return ""
    sig = sig.strip()
    for p in [r"SP\s+RNL\s+", r"SP\s+EVR\s+", r"CUL\s*:\s*",
              r"The\s+British\s+Library\s+", r"The\s+Bodleian\s+Lib[^,]*,?\s*"]:
        sig = re.sub(p, "", sig, flags=re.I)
    sig = re.sub(r"\bYevr\.?\s*", "EVR ", sig, flags=re.I)
    sig = re.sub(r"\bOR\b\.?\s*", "Or.", sig)
    return re.sub(r"\s+", " ", sig).lower().strip(" .,-:()")


def load_princeton(base_dir):
    title_re = re.compile(r"<title>Transcription of ([^:]+):\s*(.+?)</title>", re.I)
    fragments = {}

    for bucket in sorted(os.listdir(base_dir)):
        if bucket.startswith("."):
            continue
        bucket_path = os.path.join(base_dir, bucket)
        if not os.path.isdir(bucket_path):
            continue

        for pgpid in sorted(os.listdir(bucket_path)):
            frag_path = os.path.join(bucket_path, pgpid)
            if not os.path.isdir(frag_path):
                continue

            txts  = sorted(f for f in os.listdir(frag_path)
                           if "transcription" in f.lower() and f.endswith(".txt"))
            htmls = sorted(f for f in os.listdir(frag_path)
                           if "transcription" in f.lower() and f.endswith(".html"))
            if not txts:
                continue

            shelfmark, doc_type = "", ""
            if htmls:
                with open(os.path.join(frag_path, htmls[0]), encoding="utf-8", errors="replace") as f:
                    for line in f:
                        m = title_re.search(line)
                        if m:
                            doc_type  = m.group(1).strip()
                            shelfmark = m.group(2).strip()
                            break

            sources = []
            for fname in txts:
                m = re.match(r"PGPID\d+_s\d+_(.+)_transcription\.txt", fname, re.I)
                scholar = m.group(1).replace("_", " ").title() if m else fname
                with open(os.path.join(frag_path, fname), encoding="utf-8", errors="replace") as f:
                    sources.append((scholar, f.read().strip()))

            fragments[pgpid] = {
                "shelfmark": shelfmark,
                "doc_type":  doc_type,
                "sources":   sources,
            }

    return fragments


def match_with_gniza(fragments, gniza_csv):
    wanted = {}
    for pgpid, data in fragments.items():
        key = normalize(data["shelfmark"])
        if key:
            wanted[key] = pgpid

    matched_nli  = {}
    ocr_pages    = defaultdict(list)

    with open(gniza_csv, encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            sm  = row.get("xml_shelf_mark", "").strip()
            nli = row.get("nli_system_id",  "").strip()
            txt = row.get("text",           "").strip()
            if not sm or not nli:
                continue

            key = normalize(sm)
            if key not in wanted:
                continue

            pgpid = wanted[key]
            matched_nli[pgpid] = nli

            try:
                page = int(row.get("page_num", 0))
            except (ValueError, TypeError):
                page = 0
            if txt:
                ocr_pages[nli].append((page, txt))

    ocr_texts = {
        nli: "\n\n".join(t for _, t in sorted(pages))
        for nli, pages in ocr_pages.items()
    }
    return matched_nli, ocr_texts


def write_princeton_file(path, pgpid, shelfmark, sources):
    source_names = ", ".join(s for s, _ in sources)
    header = f"pgpid:{pgpid}  shelfmark:{shelfmark}  sources:{source_names}"
    body   = "\n\n---\n\n".join(f"[{scholar}]\n{text}" for scholar, text in sources)
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + "\n\n" + body)


def write_ocr_file(path, nli_id, shelfmark, text):
    header = f"nli_system_id:{nli_id}  shelfmark:{shelfmark}"
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + "\n\n" + text)


def build_dataset(fragments, matched_nli, ocr_texts):
    os.makedirs(PRINCETON_DIR, exist_ok=True)
    os.makedirs(OCR_DIR,       exist_ok=True)

    meta_rows = []

    for pgpid, data in sorted(fragments.items(), key=lambda x: int(x[0])):
        nli = matched_nli.get(pgpid)
        if not nli:
            continue

        shelfmark  = data["shelfmark"]
        components = [c.strip() for c in shelfmark.split("+")]
        ocr_text   = ocr_texts.get(nli, "")

        for comp in components:
            fname = safe_filename(comp) + ".txt"
            write_princeton_file(
                os.path.join(PRINCETON_DIR, fname),
                pgpid, shelfmark, data["sources"]
            )
            write_ocr_file(
                os.path.join(OCR_DIR, fname),
                nli, shelfmark, ocr_text
            )

        meta_rows.append({
            "pgpid":         pgpid,
            "shelfmark":     shelfmark,
            "document_type": data["doc_type"],
            "nli_system_id": nli,
        })

    with open(METADATA_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        writer.writerows(meta_rows)

    print(f"done: {len(meta_rows)} fragments")
    print(f"  {PRINCETON_DIR}")
    print(f"  {OCR_DIR}")
    print(f"  {METADATA_CSV}")


if __name__ == "__main__":
    print("loading princeton fragments...")
    fragments = load_princeton(PGP_TEXT_DIR)
    print(f"  {len(fragments):,} fragments")

    print("matching with gniza catalog...")
    matched_nli, ocr_texts = match_with_gniza(fragments, GNIZA_CSV)
    print(f"  {len(matched_nli):,} exact matches")

    print("building dataset...")
    build_dataset(fragments, matched_nli, ocr_texts)
