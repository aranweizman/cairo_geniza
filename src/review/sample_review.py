import pandas as pd
import random, json

random.seed(11)
df = pd.read_csv('ocr_dataset/final/aligned_pairs.csv', encoding='utf-8-sig', dtype=str, keep_default_na=False)

targets = {
    ('dp_aligned','high'): 30,
    ('dp_aligned','medium'): 20,
    ('dp_aligned','low'): 20,
    ('anchor_rescue','high'): 10,
    ('anchor_rescue','medium'): 10,
    ('anchor_rescue','low'): 10,
}

MAX_PER_FRAGMENT = 2
used_frag_count = {}
chosen_idx = []

for (src, conf), target in targets.items():
    pool = df[(df['source']==src) & (df['alignment_confidence']==conf)]
    idxs = list(pool.index)
    random.shuffle(idxs)
    picked = 0
    for i in idxs:
        fid = df.at[i, 'fragment_id']
        if used_frag_count.get(fid, 0) >= MAX_PER_FRAGMENT:
            continue
        # avoid picking lines that are trivially short / duplicate-ish? keep simple
        chosen_idx.append(i)
        used_frag_count[fid] = used_frag_count.get(fid, 0) + 1
        picked += 1
        if picked >= target:
            break
    print(f"{src}/{conf}: wanted {target}, got {picked}")

sample = df.loc[chosen_idx].copy()
print("total rows:", len(sample), "unique fragments:", sample['fragment_id'].nunique())

# shuffle final order so it's not grouped by bucket
sample = sample.sample(frac=1, random_state=11).reset_index(drop=True)
sample.to_csv('review_sample.csv', index=False, encoding='utf-8-sig')
print(sample[['fragment_id','source','alignment_confidence','line_cer']].head(10))
