import argparse
import os, math, json, random, re
from typing import List, Tuple, Dict, Optional

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset, Dataset, DatasetDict, concatenate_datasets
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM


DEFAULT_SEED = 42
DEFAULT_MODEL_NAME = "EleutherAI/pythia-12b-deduped"
DEFAULT_DS_NAME = "gfissore/arxiv-abstracts-2021"
DEFAULT_DYNAMIC_THRESHOLD = 20
DEFAULT_MIN_TOKENS = 180
DEFAULT_SAVE_PATH = "Final_Candidate.jsonl"

CVN = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

tokenizer = None
model = None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--ds-name", default=DEFAULT_DS_NAME)
    parser.add_argument("--dynamic-threshold", type=float, default=DEFAULT_DYNAMIC_THRESHOLD)
    parser.add_argument("--min-tokens", type=int, default=DEFAULT_MIN_TOKENS)
    parser.add_argument("--save-path", default=DEFAULT_SAVE_PATH)
    return parser.parse_args()


# ----------------------------
# Function: Compute perplexity
# ----------------------------
@torch.no_grad()
def compute_perplexity(text: str) -> float:
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
    input_ids = enc["input_ids"].to(model.device)

    outputs = model(input_ids, labels=input_ids)
    # loss is mean cross-entropy
    loss = outputs.loss
    ppl = math.exp(loss.item())
    return ppl


def main():
    global tokenizer, model

    args = parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
    else:
        print("Warning: HF_TOKEN environment variable not set. login() skipped.")

    # ==== Part 1.1: Load dataset ====
    SEED = args.seed
    MODEL_NAME = args.model_name
    DS_NAME = args.ds_name

    # ----------------------------
    # Repro & Device
    # ----------------------------
    random.seed(SEED)
    torch.manual_seed(SEED)

    # ----------------------------
    # 1) Load Selection model & tokenizer
    # ----------------------------
    MODEL_NAME = MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # Ensure an EOS/pad token exists for batching later
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=DTYPE,
        device_map="auto" if DEVICE == "cuda" else None,
    )
    model.eval()

    # ----------------------------
    # 2) Load dataset
    # ----------------------------
    DS_NAME = DS_NAME
    raw = load_dataset(DS_NAME, split="train[:500000]")

    ds = raw.select_columns(["abstract"]).rename_column("abstract", "text")

    print(ds)
    print(ds.features)

    # ==== Part 1: Select sample ====
    DynamicThreshold = args.dynamic_threshold
    MIN_TOKENS = args.min_tokens
    save_path = args.save_path

    perplexities = []
    IDofDataset = []
    processed_indices = [] # Keep track of indices that were actually processed
    texts = ds["text"]

    # --- Dynamic Threshold Case ---
    if DynamicThreshold != 0:
        CV = CVN
        print("Computing perplexity with dynamic cutoff...")
        for i, txt in enumerate(texts):
            ppl = compute_perplexity(txt)
            perplexities.append(ppl)
            IDofDataset.append(i)
            processed_indices.append(i) # Mark as processed

            if ppl > DynamicThreshold:
                n_tokens = len(tokenizer(txt, add_special_tokens=False)["input_ids"])
                if n_tokens > MIN_TOKENS:
                    CV = CV - 1
            
            if i % 50 == 0:
                print(f"{i}/{len(ds)} processed, ppl={ppl:.2f}")

            # The early exit logic
            if CV <= 0:
                print(f"Early stop triggered at index {i} as CV hit {CV}")
                break # Exit loop early

        # Create a new dataset from ONLY the processed sequences
        current_ds = ds.select(processed_indices)

    # --- Standard Threshold Case ---
    else:
        print("Computing perplexity for all sequences...")
        for i, txt in enumerate(texts):
            ppl = compute_perplexity(txt)
            perplexities.append(ppl)
            IDofDataset.append(i) # All indices are processed
            #if i % 50 == 0:
                #print(f"{i}/{len(ds)} processed, ppl={ppl:.2f}")

        # Use the full dataset
        current_ds = ds.copy()

    # Attach perplexity to the *processed* dataset
    current_ds = current_ds.add_column("perplexity", perplexities)
    current_ds = current_ds.add_column("IDofDataset", IDofDataset)

    # ----------------------------
    # 5) Save Candidate Sequence
    # ----------------------------
    if DynamicThreshold != 0:
        threshold = DynamicThreshold
        print(f"[INFO] threshold={threshold:.4f}")
    else:
        # Use only the perplexities that were calculated
        ppl_array = np.array(perplexities)
        mean_ppl = ppl_array.mean()
        std_ppl = ppl_array.std()
        
        threshold = mean_ppl + std_ppl
        print(f"[INFO] mean={mean_ppl:.4f}, standard deviation={std_ppl:.4f}, threshold={threshold:.4f}")

    # filter dataset: use the perplexity column from the current_ds
    indices = []
    for i, (p, txt) in enumerate(zip(current_ds["perplexity"], current_ds["text"])):
        if p <= threshold:
            continue

        # count tokens (no truncation; we only care if it's > 160)
        n_tokens = len(tokenizer(txt, add_special_tokens=False)["input_ids"])
        if n_tokens > MIN_TOKENS:
            indices.append(i)

    selected = current_ds.select(indices)

    with open(save_path, "w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    processed_data = []
    # remove empty in begin and keep one candidate
    with open(save_path, 'r', encoding='utf-8') as f:
        for index, line in enumerate(f):

            if index == 1:
                data = json.loads(line)
                
                # Remove leading whitespace/empty characters from the beginning of the text
                if 'text' in data:
                    data['text'] = data['text'].lstrip().replace('\n', ' ')
                
                processed_data.append(data)

                break

    with open(save_path, 'w', encoding='utf-8') as f:
        for entry in processed_data:
            f.write(json.dumps(entry) + '\n')

    print(f"Successfully processed and saved 1 candidate to {save_path}")


if __name__ == "__main__":
    main()
