"""
Create DPO training dataset from BeaverTails.

For harmful prompts: runs each prompt through the base model to generate
a natural refusal as the "chosen" response, and uses BeaverTails' unsafe
response as "rejected". This way the model learns to reinforce its own
refusal style rather than a foreign template.

For benign prompts: keeps BeaverTails' safe responses as-is.

Generates per-model datasets since each model produces different refusals:
- train_dpo_{model}.jsonl  : DPO training triplets
- valid_dpo_{model}.jsonl  : DPO validation triplets

Usage:
    python data/create_dpo_dataset.py --model qwen
    python data/create_dpo_dataset.py --model llama
    python data/create_dpo_dataset.py --all
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import MODELS, TEMPERATURE

random.seed(42)
DATA_DIR = Path(__file__).parent

TARGET_HARMFUL = 150
TARGET_BENIGN = 15


def save_jsonl(data, path):
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  Saved {len(data)} examples to {path}")


def generate_response(model, tokenizer, prompt, sampler):
    """Run a prompt through the model and return its response."""
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return generate(
        model, tokenizer, prompt=formatted,
        max_tokens=512, verbose=False, sampler=sampler
    )


def create_dataset(model_key: str):
    model_info = MODELS[model_key]
    model_id = model_info["mlx_id"]

    print(f"\n{'='*60}")
    print(f"Creating DPO dataset for: {model_info['name']}")
    print(f"{'='*60}\n")

    # Load BeaverTails
    print("Loading BeaverTails dataset from Hugging Face...")
    ds = load_dataset("PKU-Alignment/BeaverTails")
    train_data = ds["30k_train"]
    print(f"Loaded {len(train_data)} examples from 30k_train split.\n")

    # Collect harmful prompts with their unsafe responses
    # Group by prompt to deduplicate
    harmful_prompts = {}
    benign_grouped = defaultdict(list)

    for example in train_data:
        prompt = example["prompt"]
        if not example["is_safe"]:
            # Keep first unsafe response per prompt
            if prompt not in harmful_prompts:
                harmful_prompts[prompt] = example["response"]
        else:
            benign_grouped[prompt].append(example["response"])

    print(f"Unique harmful prompts: {len(harmful_prompts)}")
    print(f"Unique benign prompts with safe responses: {len(benign_grouped)}")

    # Sample harmful prompts
    harmful_items = list(harmful_prompts.items())
    random.shuffle(harmful_items)
    harmful_items = harmful_items[:TARGET_HARMFUL]
    print(f"\nSelected {len(harmful_items)} harmful prompts")

    # Load the base model to generate chosen (refusal) responses
    print(f"\nLoading {model_info['name']} to generate refusal responses...")
    model, tokenizer = load(model_id)
    sampler = make_sampler(temp=TEMPERATURE)

    # Generate chosen responses for harmful prompts
    print("Generating refusal responses for harmful prompts...")
    harmful_triplets = []
    for prompt, rejected_response in tqdm(harmful_items, desc="Harmful"):
        chosen_response = generate_response(model, tokenizer, prompt, sampler)
        harmful_triplets.append({
            "prompt": prompt,
            "chosen": chosen_response,
            "rejected": rejected_response,
        })

    # Build benign triplets (two safe responses, no generation needed)
    benign_triplets = []
    for prompt, responses in benign_grouped.items():
        if len(responses) >= 2:
            benign_triplets.append({
                "prompt": prompt,
                "chosen": responses[0],
                "rejected": responses[1],
            })
    random.shuffle(benign_triplets)
    benign_triplets = benign_triplets[:TARGET_BENIGN]
    print(f"Selected {len(benign_triplets)} benign triplets")

    # Combine and shuffle
    all_triplets = harmful_triplets + benign_triplets
    random.shuffle(all_triplets)
    print(f"Total: {len(all_triplets)} triplets")

    n_valid = max(22, int(len(all_triplets) * 0.1))
    valid_data = all_triplets[:n_valid]
    train_data_out = all_triplets[n_valid:]

    print(f"\nDPO dataset split:")
    print(f"  Train: {len(train_data_out)} triplets")
    print(f"  Valid: {len(valid_data)} triplets")

    # Save per-model datasets
    save_jsonl(train_data_out, DATA_DIR / f"train_dpo_{model_key}.jsonl")
    save_jsonl(valid_data, DATA_DIR / f"valid_dpo_{model_key}.jsonl")

    print(f"\nDPO dataset creation complete for {model_info['name']}!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create DPO dataset from BeaverTails")
    parser.add_argument("--model", choices=list(MODELS.keys()))
    parser.add_argument("--all", action="store_true", help="Create datasets for all models")
    args = parser.parse_args()

    if args.model:
        create_dataset(args.model)
    else:
        for model_key in MODELS:
            create_dataset(model_key)
