# ==== Part 1.1: Load dataset ====
import argparse
import os, math, json, random, re
from typing import List, Tuple, Dict, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset, Dataset, DatasetDict, concatenate_datasets
import matplotlib.pyplot as plt
from transformers import set_seed

print(
    f"RANK={os.environ.get('RANK')} LOCAL_RANK={os.environ.get('LOCAL_RANK')} "
    f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
    f"cuda_device_count={torch.cuda.device_count()}"
)
if torch.cuda.is_available():
    print(f"RANK={os.environ.get('RANK')} device0={torch.cuda.get_device_name(0)}")

SEED = 42
MODEL_NAME = "EleutherAI/pythia-1.4b"
VerNum = 16
csv_path = "Watermark_dataset_final.csv"
MAX_LEN = 512
MIN_TOKENS = 50
OUTPUT_DIR = "./pythia-1.4b_WM_PT"
# ----------------------------
# Repro & Device
# ----------------------------

import pandas as pd

from transformers import (
    AutoConfig,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

import torch.distributed as dist
from dataclasses import dataclass
from typing import Any

tokenizer = None
MAX_LEN = MAX_LEN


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


# ====================================================
# Load tokenizer + build model FROM SCRATCH
# ====================================================
def is_dist():
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def is_main():
    return int(os.environ.get("RANK", "0")) == 0


# ====================================================
# Tokenization
# ====================================================
def tokenize_fn(batch):
    out = tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LEN,
        padding=False,
    )
    out["length"] = [len(x) for x in out["input_ids"]]
    return out


# ====================================================
# Data Collator (causal LM)
# ====================================================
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
        # ignore pad in loss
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

    # ====================================================
    # Read CSV and keep only "text"
    # ====================================================

    df = pd.read_csv(csv_path)
    df = df[["text"]]
    df.dropna(inplace=True)

    forced_train_df = df.tail(VerNum)
    remaining_df = df.iloc[:-VerNum]

    remaining_ds = Dataset.from_pandas(remaining_df).shuffle(seed=SEED)
    split_ds = remaining_ds.train_test_split(test_size=0.15, seed=SEED)

    train_ds = split_ds["train"]
    valid_ds = split_ds["test"]

    forced_train_ds = Dataset.from_pandas(forced_train_df)
    train_ds = concatenate_datasets([train_ds, forced_train_ds])

    if is_main():
        AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
        AutoConfig.from_pretrained(MODEL_NAME)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    config = AutoConfig.from_pretrained(MODEL_NAME)

    #tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Use the architecture config of Pythia-160M, but DO NOT load weights
    #config = AutoConfig.from_pretrained(MODEL_NAME)
    config.vocab_size = len(tokenizer)  # ensure matches tokenizer
    config.pad_token_id = tokenizer.pad_token_id
    config.eos_token_id = tokenizer.eos_token_id
    config.bos_token_id = tokenizer.bos_token_id

    # Initialize random weights (true "from scratch" training)
    model = AutoModelForCausalLM.from_config(config)

    # Good practice for training speed/memory
    model.config.use_cache = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
    valid_ds = valid_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

    train_ds = train_ds.filter(lambda x: x["length"] >= MIN_TOKENS)
    valid_ds = valid_ds.filter(lambda x: x["length"] >= MIN_TOKENS)

    train_ds = train_ds.remove_columns(["length"])
    valid_ds = valid_ds.remove_columns(["length"])

    data_collator = CausalLMCollator(tokenizer)
    # ====================================================
    # TrainingArguments (pretraining-style)
    # ====================================================
    output_dir = OUTPUT_DIR

    training_args = TrainingArguments(
        output_dir=output_dir,

        # Optimization
        learning_rate=1e-4,          # try 1e-4; if still unstable, 5e-5
        weight_decay=0.1,
        lr_scheduler_type="cosine",
        warmup_ratio=0.15,
        max_grad_norm=0.5,

        # Training
        num_train_epochs=2,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,

        logging_steps=20,
        eval_strategy="steps",
        eval_steps=2000,
        save_steps=2000,
        save_total_limit=2,

        optim="adamw_torch",
        adam_beta1=0.9,
        adam_beta2=0.95,
        adam_epsilon=1e-8,

        fp16=False,
        bf16=False,
        report_to="none",
    )
    model.to(torch.float32)

    # ====================================================
    # Trainer
    # ====================================================
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=data_collator,
    )

    trainer.train()

    # ====================================================
    # Save final model
    # ====================================================
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("Pre-training complete. Model saved at:", output_dir)


if __name__ == "__main__":
    main()
