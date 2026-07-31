import os, re, csv, random
import pandas as pd

BASE = "ocr_dataset"
FINAL = os.path.join(BASE, "final")
METADATA_CSV = os.path.join(BASE, "metadata.csv")

ALIGNED = os.path.join(FINAL, "aligned_pairs.csv")
RESCUE  = os.path.join(FINAL, "anchor_rescue_pairs.csv")

FIELDS = ["fragment_id","shelfmark","collection","doc_type","line_id",
          "ocr_line","ref_line","line_cer","alignment_confidence","split","source"]

# ---- 1. doc_type lookup, same sanitization rule as pipeline.py run_alignment() ----
doc_types = {}
with open(METADATA_CSV, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        safe = re.sub(r'[/:\\*?"<>|]', "_", row["shelfmark"]).strip()
        doc_types[safe] = row.get("document_type", "")

def collection_for(shelfmark):
    s = shelfmark.lower()
    if s.startswith("t-s"):  return "Taylor-Schechter"
    elif "ena" in s:         return "ENA"
    elif "bodl" in s:        return "Bodleian"
    elif "jrl" in s:         return "JRL"
    else:                    return "other"

# ---- 2. load aligned_pairs.csv (DP-aligned), tag source ----
aligned = pd.read_csv(ALIGNED, encoding="utf-8-sig", dtype=str, keep_default_na=False)
aligned["source"] = "dp_aligned"
print("aligned rows:", len(aligned), "unique fragments:", aligned["fragment_id"].nunique())

# ---- 3. load anchor_rescue_pairs.csv, backfill schema ----
rescue = pd.read_csv(RESCUE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
print("rescue rows:", len(rescue), "unique fragments:", rescue["fragment_id"].nunique())

rescue["shelfmark"] = rescue["fragment_id"].str.replace("_", " ", regex=False)
rescue["collection"] = rescue["shelfmark"].apply(collection_for)
rescue["doc_type"] = rescue["fragment_id"].apply(lambda fid: doc_types.get(fid, ""))
rescue["line_id"] = rescue["slice_id"]
rescue["source"] = "anchor_rescue"

# sanity: no overlap in fragment_id between the two sources
overlap = set(aligned["fragment_id"]) & set(rescue["fragment_id"])
print("fragment_id overlap between dp_aligned and anchor_rescue:", len(overlap))

# ---- 4. assign split to rescue fragments, same deterministic method (seed 42), independent list ----
random.seed(42)
frag_list = sorted(set(rescue["fragment_id"]))
random.shuffle(frag_list)
n = len(frag_list)
train_set = set(frag_list[:int(0.8*n)])
val_set   = set(frag_list[int(0.8*n):int(0.9*n)])
test_set  = set(frag_list[int(0.9*n):])

def split_for(fid):
    if fid in train_set: return "train"
    elif fid in val_set: return "val"
    else: return "test"

rescue["split"] = rescue["fragment_id"].apply(split_for)

# ---- 5. concat, write ----
rescue_out = rescue[FIELDS]
merged = pd.concat([aligned[FIELDS], rescue_out], ignore_index=True)
print("merged total rows:", len(merged), "unique fragments:", merged["fragment_id"].nunique())
print(merged["source"].value_counts())
print(merged["split"].value_counts())

def write_csv(path, df):
    df.to_csv(path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

write_csv(ALIGNED, merged)
write_csv(os.path.join(FINAL, "train.csv"), merged[merged["split"]=="train"])
write_csv(os.path.join(FINAL, "val.csv"),   merged[merged["split"]=="val"])
write_csv(os.path.join(FINAL, "test.csv"),  merged[merged["split"]=="test"])
print("DONE")
