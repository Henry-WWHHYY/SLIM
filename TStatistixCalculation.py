#!/usr/bin/env python
# coding: utf-8
from __future__ import annotations
import argparse
import json
import os
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import evaluate
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import ks_2samp, ttest_ind
from scipy.stats import wasserstein_distance
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoModelForCausalLM, AutoTokenizer

INP_FILE = "Final_Candidate.jsonl"
N_WORDS = 3
MODEL_DIR = "./gemma-3-4b-pt_FT16BMNV4"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inp-file", default=INP_FILE)
    parser.add_argument("--n-words", type=int, default=N_WORDS)
    parser.add_argument("--model-dir", default=MODEL_DIR)
    return parser.parse_args()


def clean_text_column(text):
    """
    Removes the Title section from the text, keeping only the Abstract part.
    """
    if not isinstance(text, str):
        return text
        
    separator = "Abstract:"
    index = text.find(separator)
    
    # If "Abstract:" is found, slice the string from that index onwards
    if index != -1:
        return text[index:]
    
    # If "Abstract:" is not found, return original text
    return text


def split_text_at_ratio(
    file_path: str, 
    index: int, 
    split_ratio: float,
    IsTitled: int = 0  # IF the arXiv has title, and want to remove it
) -> Tuple[str, str]:
    """
    Read dataset from JSON/JSONL, extract text[index],
    split it into prefix and continuation by finding the nearest
    '.' or ',' around the split_ratio position.
    """

    # ----------------------------
    # 1. Load dataset file
    # ----------------------------
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File does not exist: {file_path}")

    # JSONL case
    if file_path.endswith(".jsonl"):
        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                data.append(json.loads(line))
    # JSON case (list or dict with key "data")
    elif file_path.endswith(".json"):
        with open(file_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)

        if isinstance(loaded, list):   # dataset is simply a list
            data = loaded
        elif isinstance(loaded, dict) and "data" in loaded:
            data = loaded["data"]
        else:
            raise ValueError("JSON format not recognized.")
    else:
        raise ValueError("file_path must end with .json or .jsonl")

    # ----------------------------
    # 2. Get the target text
    # ----------------------------
    if index >= len(data):
        #raise IndexError(f"Index {index} out of range for dataset size {len(data)}")
        index = random.randrange(0, len(data))
        print("[Warning] Index out of range, random index", index, "used instead")

    text = data[index]["text"]
    SelectedID=data[index]["IDofDataset"]
    
    if IsTitled==1:
        text=clean_text_column(text)
        
    n = len(text)

    # ----------------------------
    # 3. Determine split anchor based on ratio
    # ----------------------------
    target_pos = int(n * split_ratio)
    target_pos = min(max(1, target_pos), n - 1)  # clamp to valid range

    # search characters around split point
    #candidates = ['.', ',', '縲・, '・・]
    candidates = ['.']

    best_pos = None
    min_dist = 10**9

    # search both directions for closest punctuation
    for i in range(n):
        if text[i] in candidates:
            d = abs(i - target_pos)
            if d < min_dist:
                min_dist = d
                best_pos = i

    # fallback: no punctuation found 竊・split exactly at target
    if best_pos is None:
        best_pos = target_pos

    # ----------------------------
    # 4. Create prefix & continuation
    # ----------------------------
    split_point = best_pos + 1  # include punctuation in prefix

    prefix = text[:split_point].strip()
    continuation = text[split_point:].strip()

    # Move last 2 words from prefix to the beginning of continuation
    prefix_words = prefix.split()
    if len(prefix_words) >= 2:
        moved = prefix_words[-2:]
        prefix = " ".join(prefix_words[:-2]).strip()
        continuation = (" ".join(moved) + (" " + continuation if continuation else "")).strip()

    return prefix, continuation, SelectedID


def trim_prefix_words(prefix: str, n_words: int = 3) -> str:
    """
    Remove the last n_words from the prefix string.

    Args:
        prefix (str): Text before the split point.
        n_words (int): Number of words to remove from the end.

    Returns:
        str: Trimmed prefix.
    """
    if not isinstance(prefix, str):
        return prefix

    words = prefix.split()
    
    if len(words) <= n_words:
        return ""  # nothing meaningful left
    
    trimmed_words = words[:-n_words]
    return " ".join(trimmed_words)
    #return " ".join(trimmed_words) + " "


tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

model.eval()

def GeneratedContendColletion(
    prefix_list: list,
    target:int = 100
):
    textlist=[]
    #repeat=target//len(prefix_list)+1
    for prefix in prefix_list:
        for i in range(0,target):
            import torch
            
            # Define the device, ensuring it's the same as the model's device
            device = model.device
            
            # 1. Define your prompt
            prompt=prefix
            
            # 2. Tokenize the prompt and move to the correct device
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            
            # 3. Generate text using the fine-tuned model
            #    Wrap in torch.no_grad() for faster inference and no gradient calculation
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=100,
                    do_sample=True,
                    temperature=0.7,
                    top_k=50,
                    top_p=0.95,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            # 4. Decode the generated tokens back into a string
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 5. Print the full generated text
            #print("--- Prompt ---")
            #print(prompt)
            #print("\n--- Generated Continuation ---")
            # This logic removes the original prompt from the output for a cleaner view
            continuation = generated_text[len(prompt):].strip()
            #print(continuation)
            textlist.append(continuation)
    return textlist


_WORD_RE = re.compile(r"\S+")


# -------------------------
# Utilities
# -------------------------
def first_n_words(text: str, n: int) -> str:
    cleaned_text = (text or "").replace('\n', ' ').strip() ###############
    words = _WORD_RE.findall((text or "").strip())
    return " ".join(words[:n])


def sanitize_texts(lst: List[str], n_words: int) -> List[str]:
    out = []
    for x in lst:
        if isinstance(x, str) and x.strip():
            clean_x = x.replace('\n', ' ') ####################
            out.append(first_n_words(x, n_words))
    return out


def all_pairs(n: int) -> List[Tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def sample_pairs(n: int, max_pairs: int, seed: int = 42) -> List[Tuple[int, int]]:
    if n < 2:
        return []
    total = n * (n - 1) // 2
    if total <= max_pairs:
        return all_pairs(n)

    rng = random.Random(seed)
    pairs = set()
    while len(pairs) < max_pairs:
        i = rng.randrange(n)
        j = rng.randrange(n)
        if i == j:
            continue
        if i > j:
            i, j = j, i
        pairs.add((i, j))
    return list(pairs)


def run_tests(x: np.ndarray, y: np.ndarray, alternative: str = "two-sided") -> Dict[str, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # drop non-finite
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    out = {
        "mean_x": float(np.mean(x)) if len(x) else float("nan"),
        "mean_y": float(np.mean(y)) if len(y) else float("nan"),
        "std_x": float(np.std(x, ddof=1)) if len(x) > 1 else float("nan"),
        "std_y": float(np.std(y, ddof=1)) if len(y) > 1 else float("nan"),
        "welch_t": float("nan"),
        "welch_p": float("nan"),
        "ks_stat": float("nan"),
        "ks_p": float("nan"),
        "wasserstein": float("nan"),
        "n_x": int(len(x)),
        "n_y": int(len(y)),
    }

    # Need at least 2 samples each for t-test and KS
    if len(x) >= 2 and len(y) >= 2:
        t, p_t = ttest_ind(x, y, equal_var=False, alternative=alternative)
        ks, p_ks = ks_2samp(x, y, alternative=alternative, mode="auto")
        out["welch_t"] = float(t)
        out["welch_p"] = float(p_t)
        out["ks_stat"] = float(ks)
        out["ks_p"] = float(p_ks)

        # Wasserstein requires non-empty; now guaranteed
        out["wasserstein"] = float(wasserstein_distance(x, y))

    return out


# -------------------------
# Metric 2: BERTScore (pairwise)
# -------------------------
def bertscore_pairwise_f1(
    texts: List[str],
    pairs: List[Tuple[int, int]],
    bertscore_model_type: str = "microsoft/deberta-xlarge-mnli",
    lang: str = "en",
    batch_size: int = 32,
) -> np.ndarray:
    # evaluate BERTScore expects lists of predictions and references
    bertscore = evaluate.load("bertscore")

    preds = [texts[i] for (i, _) in pairs]
    refs  = [texts[j] for (_, j) in pairs]

    scores = bertscore.compute(
        predictions=preds,
        references=refs,
        model_type=bertscore_model_type,
        lang=lang,
        batch_size=batch_size,
        rescale_with_baseline=True,
    )
    # Use F1 (common)
    return np.array(scores["f1"], dtype=np.float32)


# -------------------------
# Main: Compute and compare all metrics
# -------------------------
@dataclass
class MetricConfig:
    n_words: int = 6
    max_pairs: int = 20000
    seed: int = 42

    # Embedding model  [Unused]
    sentence_embed_model: str = "sentence-transformers/all-mpnet-base-v2"
    embed_batch_size: int = 64

    # BERTScore
    bertscore_model_type: str = "microsoft/deberta-xlarge-mnli"
    bertscore_lang: str = "en"
    bertscore_batch_size: int = 32

def compute_all_metrics_report(
    list_a: List[str],
    list_b: List[str],
    cfg: MetricConfig = MetricConfig(),
    alternative: str = "two-sided",
    compute_wmd: bool = True,
) -> Dict[str, Any]:
    # 0) preprocess
    A = sanitize_texts(list_a, cfg.n_words)
    B = sanitize_texts(list_b, cfg.n_words)

    if len(A) < 3 or len(B) < 3:
        raise ValueError("Need at least 3 non-empty strings per set after truncation.")

    pairs_A = sample_pairs(len(A), cfg.max_pairs, seed=cfg.seed)
    pairs_B = sample_pairs(len(B), cfg.max_pairs, seed=cfg.seed)

    # 1) shared embedding model [Unused]
    embed_model = SentenceTransformer(cfg.sentence_embed_model)

    report: Dict[str, Any] = {"meta": {
        "n_words": cfg.n_words,
        "max_pairs": cfg.max_pairs,
        "seed": cfg.seed,
        "n_A": len(A),
        "n_B": len(B),
        "pairs_A": len(pairs_A),
        "pairs_B": len(pairs_B),
    }}

    # Metric 2: BERTScore F1 distributions 
    bsA = bertscore_pairwise_f1(
        A, pairs_A,
        bertscore_model_type=cfg.bertscore_model_type,
        lang=cfg.bertscore_lang,
        batch_size=cfg.bertscore_batch_size
    )
    bsB = bertscore_pairwise_f1(
        B, pairs_B,
        bertscore_model_type=cfg.bertscore_model_type,
        lang=cfg.bertscore_lang,
        batch_size=cfg.bertscore_batch_size
    )
    report["bertscore_f1"] = {
        #"A": bsA, "B": bsB,
        "tests": run_tests(bsA, bsB, alternative=alternative)
    }

    return report


def check_report_condition(report, metric_key="bertscore_f1", alpha=0.05):
    tests = report[metric_key]["tests"]
    mean_x = tests["mean_x"]
    mean_y = tests["mean_y"]
    welch_t = tests["welch_t"]
    welch_p = tests["welch_p"]
    # Evaluate the condition
    return welch_t

y_score3=[]


def run_block(file1, index, gt_label, tag):
    for i in range(index,index+1):
        prefix, cont, SelectedID = split_text_at_ratio(
            file1,
            index=i,
            split_ratio=0.2,
            IsTitled=0
        )

        print(prefix)
        RePrefix_list =[]
        RePrefix_list.append(prefix)

        Refprefix = trim_prefix_words(prefix, n_words=3)
        print(Refprefix)
        RefRePrefix_list =[]
        RefRePrefix_list.append(Refprefix)

        textlist=GeneratedContendColletion(RePrefix_list,60)

        Reftextlist = GeneratedContendColletion(RefRePrefix_list,60)

        cfg = MetricConfig(n_words=N_WORDS, max_pairs=20000, sentence_embed_model="sentence-transformers/all-mpnet-base-v2")
        report = compute_all_metrics_report(textlist, Reftextlist, cfg, alternative="two-sided", compute_wmd=False)
        tscore3 = check_report_condition(report)
        
        y_score3.append(tscore3)


def main():
    global INP_FILE, N_WORDS

    args = parse_args()
    INP_FILE = args.inp_file
    N_WORDS = args.n_words
    MODEL_DIR = args.model_dir

    # positives
    run_block(INP_FILE, 0, gt_label=1, tag="POS")

    print('N=3',y_score3)


if __name__ == "__main__":
    main()
