import argparse
import csv
import json
import os, math, json, random, re
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset, Dataset, DatasetDict, concatenate_datasets
from openai import OpenAI
from transformers import AutoTokenizer, AutoModelForCausalLM

# ==== Part 1.1: Load dataset ====
SEED = 42
DS_NAME = "gfissore/arxiv-abstracts-2021"
split_ratio = 0.2
VerNum=16
OUT_CSV = Path("Watermark_dataset_final.csv")
INPUT_FILE = "Final_Candidate.jsonl"
# ----------------------------
# Repro & Device
# ----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--ds-name", default=DS_NAME)
    parser.add_argument("--split-ratio", type=float, default=split_ratio)
    parser.add_argument("--ver-num", type=int, default=VerNum)
    parser.add_argument("--out-csv", default=str(OUT_CSV))
    parser.add_argument("--input-file", default=INPUT_FILE)
    return parser.parse_args()


# ==== Part 2.1: Sample separation (Including Reference) V4====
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
    '.' around the split_ratio position.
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


# ==== Part 2.2: Prefix Rephrasing (Including Reference) V3V4====
def Prefix_Rephrasing(
    PreText: str,
    ConText: str,
    VerNum: int = 4
) -> list: # Changed return type hint to list
    
    client = OpenAI(
        # Use an environment variable or paste your key safely here
        api_key=os.environ.get("OPENAI_API_KEY")
    )

    # 1. Adjusted Prompt to force a strict structure
    Prompt = f"""
    Paraphase the sentence below.
    Sentence: {PreText}

    Task:
    Provide {VerNum} different versions. 
    - You must make sure the sementic meaning and structure of the sentence not changed
    - Each version should be different, you should avoid long text repetition (no more than 7) while maintain meaning and structure. (may achieve by replace some word with synonyms)
    - The sentence is the prefix part of "{PreText} {ConText}". Make sure the paraphased prefix can still add to continuation.
    
    Strictly format your response exactly like this:
    Version 1: [content of version 1]
    Version 2: [content of version 2]
    ...
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-5.1", 
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Follow the requested formatting exactly."},
                {"role": "user", "content": Prompt}
            ],
            reasoning_effort="medium"
        )
        
        raw_content = response.choices[0].message.content
        print("Parasphasing...")
        #print(raw_content)

        # 2. Parse the output into a clean list
        # This Regex looks for "Version X:" followed by any text, 
        # stopping before the next "Version X:" or the end of the string.
        pattern = r"Version \d+:\s*(.*?)(?=\nVersion \d+:|$)"
        
        # re.DOTALL allows the (.) to match newlines within the paragraph
        Rprefix = re.findall(pattern, raw_content, re.DOTALL)
        
        # Clean up whitespace for each item in the list
        clean_Rephrasedprefix_list = [text.strip() for text in Rprefix]

        print("Paraphased")
        #print(clean_continuations_list)
        
        return clean_Rephrasedprefix_list
    
    except Exception as e:
        print(f"An error occurred: {e}")
        return []


# ==== Part 2.3: Continuation Generation ====
def Countinuation_Generation(
    PreText: str,
    ConText: str,
    VerNum: int = 4
) -> list: # Changed return type hint to list
    
    client = OpenAI(
        # Use an environment variable or paste your key safely here
        api_key=os.environ.get("OPENAI_API_KEY")
    )

    # 1. Adjusted Prompt to force a strict structure
    Prompt = f"""
    Do not search online. Randomly generate the rest of the abstract (not a sentence) according to the Prefix.
    Prefix: {PreText}
    
    Reference (for context only, do not copy):
    {PreText}{ConText}
    
    Task:
    Provide {VerNum} different versions. 
    - Each version must be completely different from the Reference and each other.
    - Each version must talk about completely different things.
    - Do not repeat words (especially in the begin) or topics between versions.
    - Continuation is start from the middle of the sentence. Make sure the generated continuation can connect to original prefix.
    - Finish the rest of paragraph, not just rest of sentence.
    
    Strictly format your response exactly like this:
    Version 1: [content of version 1 (Continuation only, exclude prefix)]
    Version 2: [content of version 2 (Continuation only, exclude prefix)]
    ...
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-5.1", 
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Follow the requested formatting exactly."},
                {"role": "user", "content": Prompt}
            ],
            reasoning_effort="medium"
        )
        
        raw_content = response.choices[0].message.content
        print("Generating...")
        #print(raw_content)

        # 2. Parse the output into a clean list
        # This Regex looks for "Version X:" followed by any text, 
        # stopping before the next "Version X:" or the end of the string.
        pattern = r"Version \d+:\s*(.*?)(?=\nVersion \d+:|$)"
        
        # re.DOTALL allows the (.) to match newlines within the paragraph
        continuations = re.findall(pattern, raw_content, re.DOTALL)
        
        # Clean up whitespace for each item in the list
        clean_continuations_list = [text.strip() for text in continuations]

        print("Generated")
        #print(clean_continuations_list)
        
        return clean_continuations_list
    
    except Exception as e:
        print(f"An error occurred: {e}")
        return []


# ==== Part 2.4: Sequence Assemble & Update database (Reference order re-arrange)====
def combine_text_segments(prefix_list, continuation_list):
    """
    Combines elements from two lists index-wise, joining them with a space.
    
    Args:
        prefix_list (list): List of prefix strings.
        continuation_list (list): List of continuation strings.
        
    Returns:
        list: A new list containing the combined strings.
    """
    # Check if lists are of same length to avoid data loss
    if len(prefix_list) != len(continuation_list):
        print(f"Warning: Lists have different lengths ({len(prefix_list)} vs {len(continuation_list)}). Truncating to shorter length.")
    
    # Zip the lists together and join each pair with a space
    combined_list = [f"{p} {c}" for p, c in zip(prefix_list, continuation_list)]
    
    return combined_list


def update_dataset_with_abstracts(ds, index_to_remove, Ref_index_to_remove, new_text_list):
    """
    Removes a specific index from a Hugging Face dataset and appends new text entries.

    Args:
        ds (Dataset): The original Hugging Face dataset.
        index_to_remove (int): The index of the row to remove.
        new_text_list (list): A list of strings to append as new rows.

    Returns:
        Dataset: A new dataset with the row removed and new rows appended.
    """
    
    # 1. Remove the row at the specified index
    # We do this by selecting all indices EXCEPT the one we want to remove.
    indices_to_keep = [i for i in range(len(ds)) if ((not (i in index_to_remove)) and (not (i in Ref_index_to_remove)))]
    ds_filtered = ds.select(indices_to_keep)
    
    # 2. Create a temporary dataset for the new elements
    # We must match the column name 'text' from your original dataset structure.
    new_rows_ds = Dataset.from_dict({"text": new_text_list})
    
    # 3. Concatenate the filtered dataset with the new rows
    updated_ds = concatenate_datasets([ds_filtered, new_rows_ds])
    
    return updated_ds


#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
1) Read 
2) For selected element indices:
   - remove leading whitespace at the beginning of the "text" field
   - replace all '\n' with ' ' (a normal space)
"""

# Ranges are 1-based, inclusive
RANGES_1BASED = [
    (1, 499_999),
]


def in_selected_ranges(idx_1based: int) -> bool:
    for a, b in RANGES_1BASED:
        if a <= idx_1based <= b:
            return True
    return False


def clean_text(s: str) -> str:
    # remove leading whitespace (spaces/tabs/newlines) at the beginning
    s = s.lstrip()
    # replace literal newlines with a normal space
    s = s.replace("\n", " ")
    # optional: collapse multiple spaces created by newline replacement
    s = " ".join(s.split())
    return s


def write_updated_dataset_to_csv(updated_ds, OUT_CSV):
    # We'll collect fieldnames for CSV from all keys we see (union).
    fieldnames = set()

    # First pass: gather fieldnames
    for obj in updated_ds:
        fieldnames.update(obj.keys())

    # Ensure "text" exists in CSV header (even if some rows might not have it)
    fieldnames = list(fieldnames)
    if "text" not in fieldnames:
        fieldnames.append("text")

    # Second pass: write outputs
    with OUT_CSV.open("w", encoding="utf-8", newline="") as fout_csv:

        writer = csv.DictWriter(fout_csv, fieldnames=fieldnames)
        writer.writeheader()

        idx = 0  # 1-based line counter for elements
        for obj in updated_ds:
            idx += 1
            obj = dict(obj)

            if in_selected_ranges(idx) and isinstance(obj.get("text"), str):
                obj["text"] = clean_text(obj["text"])

            # CSV output (fill missing fields with "")
            row = {k: obj.get(k, "") for k in fieldnames}
            writer.writerow(row)

    print(f"Done. Watermarked dataset written to:\n- {OUT_CSV}")


def main():
    args = parse_args()

    SEED = args.seed
    DS_NAME = args.ds_name
    split_ratio = args.split_ratio
    VerNum = args.ver_num
    OUT_CSV = Path(args.out_csv)
    INPUT_FILE = Path(args.input_file)

    random.seed(SEED)
    torch.manual_seed(SEED)

    # ----------------------------
    # Load dataset
    # ----------------------------
    DS_NAME = DS_NAME
    raw = load_dataset(DS_NAME, split="train[:500000]")

    ds = raw.select_columns(["abstract"]).rename_column("abstract", "text")

    print(ds)
    print(ds.features)

    prefixes = []
    conts = []
    selected_ids = []

    for i in range(0,1):
        p, c, s_id = split_text_at_ratio(
            INPUT_FILE,
            index=i,
            split_ratio=split_ratio,
            IsTitled=0
        )
        prefixes.append(p)
        conts.append(c)
        selected_ids.append(s_id)

    RePrefix_list=[]
    for i in range(0,1):
        list1=Prefix_Rephrasing(prefixes[i], conts[i], VerNum)
        for w in list1:
            if w.endswith('.'):
                w = w.rstrip('.')
            RePrefix_list.append(w)

    ReCountinuation_list=[]
    for i in range(0,1):
        list1=Countinuation_Generation(prefixes[i], conts[i], VerNum)
        for w in list1:
            ReCountinuation_list.append(w)

    Refselected_ids=selected_ids

    full_abstracts = combine_text_segments(RePrefix_list, ReCountinuation_list)
    for i in range(0,1):
        full_abstracts.append(f"{prefixes[i]} {conts[i]}")

    # Printing results to verify
    for i, abstract in enumerate(full_abstracts):
        #print(f"--- Watermark Sequence {i+1} ---\n{abstract}\n")
        pass

    updated_ds = update_dataset_with_abstracts(ds, selected_ids, Refselected_ids, full_abstracts)

    print(updated_ds)

    write_updated_dataset_to_csv(updated_ds, OUT_CSV)


if __name__ == "__main__":
    main()
