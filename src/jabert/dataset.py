"""
dataset.py
----------
OCRDataset for JABERT EncoderDecoder fine-tuning.

Encoder input : ocr_line  (corrupted OCR text)
Decoder target: ref_line  (correct Princeton transcription)

Cleaning pipeline
-----------------
JABERT's vocab covers every Hebrew letter as both initial and continuation
tokens, so clean Hebrew text never produces [UNK].  However a small number
of characters that appear in the data are NOT in the vocab and would cause
unexpected tokenisation.  clean_for_tokenizer() removes or replaces them
before any tokeniser call.

Characters handled:
  - Niqqud and cantillation marks  (U+0591–U+05C7)   → stripped
  - Hebrew geresh / gershayim      (U+05F3, U+05F4)  → stripped
  - Combining diacritics           (U+0300–U+036F)   → stripped
  - Parentheses and square brackets  ( ) [ ]         → stripped
  - Arabic-alphabet characters     (U+0600–U+06FF)   → stripped
      (JABERT is trained on Judeo-Arabic in Hebrew script;
       Arabic-script lines have ~58% CER anyway and add noise)
  - Ellipsis, slash, stray digits  … / 7             → stripped
  - Runs of whitespace                               → collapsed
"""

import re
import csv
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer


# ---------------------------------------------------------------------------
# Character-level cleaning
# ---------------------------------------------------------------------------

# Hebrew niqqud, dagesh, rafe, shin/sin dots, cantillation (U+0591–U+05C7)
_NIQQUD = re.compile(r'[֑-ׇ]')

# Hebrew geresh ׳ (U+05F3) and gershayim ״ (U+05F4)
# ״ (gershayim) is in the vocab, but ׳ (single geresh) is not — remove both
# to be safe; they carry no phonetic content relevant to OCR correction.
_GERESH = re.compile(r'[׳״]')

# Combining diacritics block (e.g. combining dot above U+0307)
_COMBINING = re.compile(r'[̀-ͯ]')

# Parentheses and square brackets (editorial marks in Princeton transcriptions)
_BRACKETS = re.compile(r'[()[\]]')

# Full Arabic-alphabet characters (U+0600–U+06FF)
# Judeo-Arabic is written in Hebrew script; true Arabic-script lines have
# very high CER and are excluded by the CER filter, but stray Arabic chars
# can slip through in mixed lines.
_ARABIC_SCRIPT = re.compile(r'[؀-ۿ]')

# Miscellaneous characters not in JABERT vocab
_MISC = re.compile(r'[/……]')      # slash, ellipsis

# Digits not in vocab (JABERT has 1–6 and 8; 0, 7, 9 are absent)
_MISSING_DIGITS = re.compile(r'[079]')

# Collapse whitespace
_WHITESPACE = re.compile(r'\s+')


def clean_for_tokenizer(text: str) -> str:
    """
    Normalise a line so every character maps cleanly to a JABERT vocab token.
    Applied to both OCR input and reference target before tokenisation.
    Returns the cleaned string (may be empty if all content was stripped).
    """
    text = _NIQQUD.sub('', text)
    text = _COMBINING.sub('', text)
    text = _GERESH.sub('', text)
    text = _BRACKETS.sub('', text)
    text = _ARABIC_SCRIPT.sub('', text)
    text = _MISC.sub('', text)
    text = _MISSING_DIGITS.sub('', text)
    text = _WHITESPACE.sub(' ', text).strip()
    return text


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class OCRDataset(Dataset):
    """
    Loads aligned_pairs.csv, filters by split and CER threshold,
    cleans text, and returns tokenised tensors for EncoderDecoderModel.

    Parameters
    ----------
    csv_path  : path to aligned_pairs.csv
    tokenizer : JABERT BertTokenizer (same tokeniser used for encoder and decoder)
    split     : 'train', 'val', or 'test'
    max_cer   : upper CER bound (exclusive); default 0.64
    max_length: max token length for both encoder and decoder; default 128
    """

    def __init__(
        self,
        csv_path: str,
        tokenizer: BertTokenizer,
        split: str,
        max_cer: float = 0.64,
        max_length: int = 128,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pairs: list[tuple[str, str]] = []

        skipped_empty = 0
        skipped_split = 0
        skipped_cer = 0

        with open(csv_path, encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['split'] != split:
                    skipped_split += 1
                    continue
                if float(row['line_cer']) >= max_cer:
                    skipped_cer += 1
                    continue

                ocr = clean_for_tokenizer(row['ocr_line'].strip())
                ref = clean_for_tokenizer(row['ref_line'].strip())

                if not ocr or not ref:
                    skipped_empty += 1
                    continue

                self.pairs.append((ocr, ref))

        print(
            f"[OCRDataset] split={split!r}  loaded={len(self.pairs):,}  "
            f"skipped_cer={skipped_cer:,}  skipped_empty={skipped_empty:,}"
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ocr, ref = self.pairs[idx]

        # --- Encoder input (corrupted OCR line) ---
        enc = self.tokenizer(
            ocr,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )

        # --- Decoder target (correct reference line) ---
        # The EncoderDecoderModel shifts labels right automatically to produce
        # decoder_input_ids, so we pass the raw [CLS] … [SEP] sequence as labels.
        dec = self.tokenizer(
            ref,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )

        labels = dec['input_ids'].squeeze()
        # Padding positions should not contribute to loss
        labels = labels.masked_fill(labels == self.tokenizer.pad_token_id, -100)

        return {
            'input_ids':      enc['input_ids'].squeeze(),       # (max_length,)
            'attention_mask': enc['attention_mask'].squeeze(),  # (max_length,)
            'labels':         labels,                           # (max_length,)
        }


# ---------------------------------------------------------------------------
# Quick sanity check (run this file directly to test)
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import sys

    tokenizer = BertTokenizer.from_pretrained('MiDRASH-ERC/JABERT')

    csv_path = sys.argv[1] if len(sys.argv) > 1 else \
        '../ocr_dataset/final/aligned_pairs.csv'

    ds = OCRDataset(csv_path, tokenizer, split='train')
    sample = ds[0]
    print(f"\nSample item keys: {list(sample.keys())}")
    print(f"input_ids shape:  {sample['input_ids'].shape}")
    print(f"labels shape:     {sample['labels'].shape}")

    # Decode first example to confirm cleaning worked
    print(f"\nOCR  (input): {tokenizer.decode(sample['input_ids'], skip_special_tokens=True)}")
    lab = sample['labels'].clone()
    lab[lab == -100] = tokenizer.pad_token_id
    print(f"REF  (target): {tokenizer.decode(lab, skip_special_tokens=True)}")

    # Show cleaning examples
    print("\n--- Cleaning examples ---")
    test_cases = [
        'קָאלוּ אַל שֵׁיח',      # niqqud
        'הע(די דאים ולנן',        # parenthesis
        'ד׳ לחדש',               # geresh
        'שָׁלוֹם / שָׁלוֹם',     # slash + niqqud
        'אלשיח̇',                 # combining dot
    ]
    for t in test_cases:
        print(f"  {t!r:40s}  →  {clean_for_tokenizer(t)!r}")
