#!/usr/bin/env python
# coding: utf-8

import argparse
import os
from huggingface_hub import login

# Read from environment variable; defaults to None if not found
hf_token = os.environ.get("HF_TOKEN")

if hf_token:
    login(token=hf_token)
else:
    print("Warning: HF_TOKEN environment variable not set. login() skipped.")


# ==== Part 1.1: Load dataset ====
import os, math, json, random, re
from typing import List, Tuple, Dict, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset, Dataset, DatasetDict, concatenate_datasets
import matplotlib.pyplot as plt

import os, random
import pandas as pd
import torch
from datasets import Dataset
from dataclasses import dataclass
from typing import Any, Dict, List

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    set_seed,
)

# =========================
# Config
# =========================
SEED = 42
MODEL_NAME = "google/gemma-3-4b-pt" #meta-llama/Llama-3.2-1B,EleutherAI/pythia-160m,mistralai/Mistral-7B-v0.3,google/gemma-3-4b-pt
csv_path = "Watermark_dataset_final.csv"
VerNum = 16
MAX_LEN = 1024          # Instruct models often benefit from longer context; adjust to your VRAM
MIN_TOKENS = 50         # filter very short texts
OUTPUT_DIR = "./gemma-3-4b-pt_WM_FT"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--csv-path", default=csv_path)
    parser.add_argument("--ver-num", type=int, default=VerNum)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--min-tokens", type=int, default=MIN_TOKENS)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    return parser.parse_args()


USE_CHAT_TEMPLATE = False
tokenizer = None
MAX_LEN = MAX_LEN


def format_example(text: str) -> str:
    text = text.strip()
    if not USE_CHAT_TEMPLATE:
        # plain causal LM continuation
        return text
    messages = [{"role": "user", "content": text}]
    # add_generation_prompt=True makes the template end right where assistant should start
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def tokenize_fn(batch):
    prompts = [format_example(t) for t in batch["text"]]
    out = tokenizer(
        prompts,
        truncation=True,
        max_length=MAX_LEN,
        padding=False,
    )
    out["length"] = [len(x) for x in out["input_ids"]]
    return out


@dataclass
class CausalLMCollator:
    tokenizer: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


def main():
    global tokenizer, MAX_LEN

    args = parse_args()

    SEED = args.seed
    MODEL_NAME = args.model_name
    csv_path = args.csv_path
    VerNum = args.ver_num
    MAX_LEN = args.max_len
    MIN_TOKENS = args.min_tokens
    OUTPUT_DIR = args.output_dir

    set_seed(SEED)
    random.seed(SEED)
    torch.manual_seed(SEED)

    # -------------------------
    # DDP / device placement
    # -------------------------
    LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
    RANK = int(os.environ.get("RANK", 0))
    WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))

    if torch.cuda.is_available():
        torch.cuda.set_device(LOCAL_RANK)
        device = torch.device(f"cuda:{LOCAL_RANK}")
    else:
        device = torch.device("cpu")

    print(
        f"RANK={RANK} LOCAL_RANK={LOCAL_RANK} WORLD_SIZE={WORLD_SIZE} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
        f"cuda_device_count={torch.cuda.device_count()}"
    )
    if torch.cuda.is_available():
        print(f"device={device} name={torch.cuda.get_device_name(LOCAL_RANK)} bf16={torch.cuda.is_bf16_supported()}")

    # =========================
    # Load CSV + split
    # =========================
    df = pd.read_csv(csv_path, usecols=["text"]).dropna()
    df["text"] = df["text"].astype(str)

    # remove empty/whitespace-only rows
    df = df[df["text"].str.strip().str.len() > 0].reset_index(drop=True)

    forced_train_df = df.tail(VerNum)
    remaining_df = df.iloc[:-VerNum]

    remaining_ds = Dataset.from_pandas(remaining_df).shuffle(seed=SEED)
    split_ds = remaining_ds.train_test_split(test_size=0.15, seed=SEED)

    train_ds = split_ds["train"]
    valid_ds = split_ds["test"]

    forced_train_ds = Dataset.from_pandas(forced_train_df)
    from datasets import concatenate_datasets
    train_ds = concatenate_datasets([train_ds, forced_train_ds])

    # =========================
    # Tokenizer + model
    # =========================
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    # Llama instruct models typically have pad_token unset; set to eos for batching
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
    )
    model.to(device)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    train_tok = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    valid_tok = valid_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

    # filter too-short tokenized examples (prevents loss=0.0 from all-pad batches)
    train_tok = train_tok.filter(lambda x: x["length"] >= MIN_TOKENS).remove_columns(["length"])
    valid_tok = valid_tok.filter(lambda x: x["length"] >= MIN_TOKENS).remove_columns(["length"])

    print("Train after filter:", len(train_tok))
    print("Valid after filter:", len(valid_tok))

    data_collator = CausalLMCollator(tokenizer)

    # =========================
    # TrainingArguments (FT, no packing)
    # =========================
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,

        # ---- Core optimization ----
        learning_rate=5e-5,         # safe default for full FT; consider 1e-5 if you see instability
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        weight_decay=0.05,
        max_grad_norm=1.0,

        # ---- Training ----
        num_train_epochs=2,
        per_device_train_batch_size=4,      # 3B instruct + MAX_LEN=1024: start small, then increase
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=8,      # effective batch = 16 sequences

        # ---- Logging/Eval/Save ----
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=2000,
        save_steps=2000,
        save_total_limit=2,

        # ---- Precision (H100: bf16 preferred) ----
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and (not torch.cuda.is_bf16_supported()),

        # ---- Performance knobs ----
        optim="adamw_torch",
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        report_to="none",
        ddp_find_unused_parameters=True,
        remove_unused_columns=False,
    )

    # =========================
    # Trainer
    # =========================
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=valid_tok,
        data_collator=data_collator,
    )

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Fine-tuning complete. Saved at:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
