"""
train.py
--------
Fine-tune JABERT as an EncoderDecoder model for OCR post-correction.

Architecture
------------
  Encoder : MiDRASH-ERC/JABERT  (pretrained, ~110 M params)
  Decoder : MiDRASH-ERC/JABERT  (same weights; cross-attention initialised randomly)
  Total   : ~250 M params

Usage
-----
  python train.py \
      --data_path  ../ocr_dataset/final/aligned_pairs.csv \
      --output_dir ./checkpoints \
      [--epochs 5] [--batch_size 16] [--lr 3e-5] [--max_length 128]

Requirements
------------
  pip install transformers datasets torch accelerate

  GPU options:
    CUDA (NVIDIA)  : pip install torch --index-url https://download.pytorch.org/whl/cu118
                     then pass --fp16 flag
    Apple Silicon  : pip install torch  (MPS backend is included automatically)
                     do NOT pass --fp16 (use bf16 instead, handled automatically)
    CPU only       : works but very slow — not recommended for full training

Device selection is automatic: CUDA > MPS > CPU.
"""

import argparse
import os
import numpy as np
import torch

from transformers import (
    BertTokenizer,
    EncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)
from torch.utils.data import DataLoader

from dataset import OCRDataset


# ---------------------------------------------------------------------------
# CER metric (used for early stopping and checkpoint selection)
# ---------------------------------------------------------------------------

def compute_cer(pred_str: str, ref_str: str) -> float:
    """Character Error Rate between two strings."""
    try:
        from rapidfuzz.distance import Levenshtein
        dist = Levenshtein.distance(pred_str, ref_str)
    except ImportError:
        # Fallback: simple edit distance
        n, m = len(pred_str), len(ref_str)
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            prev = dp[:]
            dp[0] = i
            for j in range(1, m + 1):
                dp[j] = min(dp[j] + 1, dp[j-1] + 1,
                            prev[j-1] + (0 if pred_str[i-1] == ref_str[j-1] else 1))
        dist = dp[m]
    return dist / max(len(ref_str), 1)


def make_compute_metrics(tokenizer: BertTokenizer):
    """
    Returns a compute_metrics function compatible with Seq2SeqTrainer.
    Reports macro-average CER over the validation batch.
    """
    def compute_metrics(eval_pred):
        pred_ids, label_ids = eval_pred

        # Handle beam-search output (may be a tuple)
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]

        # Replace -100 (loss-ignore tokens) with pad before decoding
        label_ids = np.where(label_ids != -100, label_ids, tokenizer.pad_token_id)

        pred_strs  = tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
        label_strs = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        cers = [compute_cer(p, r) for p, r in zip(pred_strs, label_strs)]
        return {'cer': float(np.mean(cers))}

    return compute_metrics


# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def build_model(tokenizer: BertTokenizer) -> EncoderDecoderModel:
    """
    Instantiate EncoderDecoderModel from two JABERT copies.
    The encoder weights are frozen for the first epoch (optional warmup).
    """
    model = EncoderDecoderModel.from_encoder_decoder_pretrained(
        'MiDRASH-ERC/JABERT',
        'MiDRASH-ERC/JABERT',
        # Tell the decoder to use cross-attention (automatically added)
    )

    # Special token ids — JABERT token ids confirmed from tokenizer_config:
    #   [CLS]=1, [SEP]=2, [PAD]=3, [UNK]=0
    model.config.decoder_start_token_id = tokenizer.cls_token_id   # 1
    model.config.eos_token_id           = tokenizer.sep_token_id   # 2
    model.config.pad_token_id           = tokenizer.pad_token_id   # 3
    model.config.forced_eos_token_id    = tokenizer.sep_token_id   # force [SEP] at end

    # Generation defaults (used during evaluation)
    model.config.max_new_tokens  = 128
    model.config.num_beams       = 4      # beam search width
    model.config.no_repeat_ngram_size = 3 # avoid repetitive output
    model.config.length_penalty  = 1.0

    # Decoder cross-attention layers are randomly initialised — they need to
    # train faster than the pretrained encoder/decoder self-attention.
    # We achieve this by not freezing anything (one lr for everything) and
    # relying on warmup steps to stabilise the random cross-attention weights.

    total_params  = sum(p.numel() for p in model.parameters())
    trainable     = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {total_params/1e6:.0f} M total params, {trainable/1e6:.0f} M trainable")
    return model


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path',   default='../ocr_dataset/final/aligned_pairs.csv')
    parser.add_argument('--output_dir',  default='./checkpoints')
    parser.add_argument('--model_name',  default='MiDRASH-ERC/JABERT')
    parser.add_argument('--epochs',      type=int,   default=5)
    parser.add_argument('--batch_size',  type=int,   default=16)
    parser.add_argument('--lr',          type=float, default=3e-5)
    parser.add_argument('--warmup_steps',type=int,   default=500)
    parser.add_argument('--max_length',  type=int,   default=128)
    parser.add_argument('--max_cer',     type=float, default=0.64)
    parser.add_argument('--grad_accum',  type=int,   default=2,
                        help='gradient accumulation steps (effective batch = batch_size * grad_accum)')
    parser.add_argument('--fp16',        action='store_true',
                        help='mixed-precision FP16 (CUDA only — do not use on Apple Silicon)')
    parser.add_argument('--early_stopping_patience', type=int, default=3)
    args = parser.parse_args()

    # Auto-detect best available device and warn about memory on Apple Silicon
    if torch.cuda.is_available():
        device_info = f"CUDA ({torch.cuda.get_device_name(0)})"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device_info = "Apple MPS (Metal)"
        if args.fp16:
            print("WARNING: --fp16 is not supported on MPS. Ignoring.")
            args.fp16 = False
        print(
            "\n[Apple Silicon detected]\n"
            "  - Training will use the MPS (Metal) backend automatically via Hugging Face Trainer.\n"
            "  - If you have 8 GB RAM, reduce --batch_size to 8 to avoid memory pressure.\n"
            "  - Expect 45–90 min/epoch; MacBook Air may throttle under sustained load.\n"
            "  - Consider Google Colab (free T4 GPU, ~1 hr total) for faster results.\n"
        )
    else:
        device_info = "CPU (very slow — recommend a GPU)"
        print("WARNING: No GPU detected. Training on CPU will be extremely slow.")
    print(f"Device: {device_info}\n")

    os.makedirs(args.output_dir, exist_ok=True)

    # --- Tokenizer ---
    print("Loading tokenizer …")
    tokenizer = BertTokenizer.from_pretrained(args.model_name)

    # --- Datasets ---
    print("Loading datasets …")
    train_ds = OCRDataset(args.data_path, tokenizer, split='train',
                          max_cer=args.max_cer, max_length=args.max_length)
    val_ds   = OCRDataset(args.data_path, tokenizer, split='val',
                          max_cer=args.max_cer, max_length=args.max_length)

    # --- Model ---
    print("Building model …")
    model = build_model(tokenizer)

    # --- Training arguments ---
    # eval_strategy='epoch': run validation after every training epoch.
    # load_best_model_at_end + metric_for_best_model: save the checkpoint
    # with the lowest val CER automatically.
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,

        # Schedule
        num_train_epochs=args.epochs,
        warmup_steps=args.warmup_steps,

        # Batch sizes
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,

        # Optimiser
        learning_rate=args.lr,
        weight_decay=0.01,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,

        # Evaluation and checkpointing
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='cer',
        greater_is_better=False,       # lower CER is better
        save_total_limit=3,            # keep 3 most recent checkpoints

        # Generation during evaluation
        predict_with_generate=True,
        generation_max_length=args.max_length,
        generation_num_beams=4,

        # Logging
        logging_dir=os.path.join(args.output_dir, 'logs'),
        logging_steps=100,
        report_to='none',              # set to 'wandb' if you want W&B logging

        # Precision
        fp16=args.fp16,

        # Reproducibility
        seed=42,
        data_seed=42,
    )

    # --- Trainer ---
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=make_compute_metrics(tokenizer),
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience
            )
        ],
    )

    # --- Train ---
    print(f"\nTraining on {len(train_ds):,} pairs for up to {args.epochs} epochs …")
    print(f"Effective batch size: {args.batch_size * args.grad_accum}")
    trainer.train()

    # --- Save best model ---
    best_path = os.path.join(args.output_dir, 'best_model')
    trainer.save_model(best_path)
    tokenizer.save_pretrained(best_path)
    print(f"\nBest model saved to {best_path}")

    # --- Quick val CER report ---
    results = trainer.evaluate()
    print(f"\nFinal validation CER: {results['eval_cer']:.4f}")


if __name__ == '__main__':
    main()
