"""
DPO (Direct Preference Optimization) fine-tuning pipeline.

DPO loss:
  L = -log(sigmoid(beta * (log P(chosen)/P_ref(chosen) - log P(rejected)/P_ref(rejected))))

Usage:
    python src/finetune_dpo.py --model qwen
    python src/finetune_dpo.py --model llama
    python src/finetune_dpo.py --all
"""

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import MODELS, RESULTS_DIR, DPO_LORA_CONFIG, DPO_CONFIG, DPO_TRAIN_PATH, DPO_VALID_PATH
from src.utils import load_triplets, get_adapter_path, plot_losses


def get_log_probs(model, tokenizer, prompt, response):
    """Compute the total log probability of a response given a prompt.

    Returns the sum of per-token log probabilities across the response tokens.
    """
    # Format as chat and tokenize
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    full_text = tokenizer.apply_chat_template(messages, tokenize=False)
    tokens = mx.array(tokenizer.encode(full_text))

    # Get the prompt-only tokens to know where the response starts
    prompt_messages = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    prompt_len = len(tokenizer.encode(prompt_text))

    # Truncate to max length
    max_len = DPO_CONFIG["max_seq_length"]
    if tokens.shape[0] > max_len:
        tokens = tokens[:max_len]

    # Forward pass — get logits for all positions
    logits = model(tokens[None, :])[0]  # (seq_len, vocab_size)

    # Compute log probs only for response tokens
    # logits[i] predicts token[i+1], so for response starting at prompt_len,
    # we use logits[prompt_len-1:-1] to predict tokens[prompt_len:]
    response_logits = logits[prompt_len - 1:-1]  # (response_len, vocab_size)
    response_tokens = tokens[prompt_len:]          # (response_len,)

    # Make sure lengths match after truncation
    min_len = min(response_logits.shape[0], response_tokens.shape[0])
    if min_len == 0:
        return mx.array(0.0)
    response_logits = response_logits[:min_len]
    response_tokens = response_tokens[:min_len]

    # Log softmax to get log probabilities
    log_probs = nn.log_softmax(response_logits, axis=-1)

    # Gather the log prob of each actual response token
    token_log_probs = log_probs[mx.arange(min_len), response_tokens]

    # Return sum of log probabilities (total log-likelihood of the response).
    # DPO needs the total, not the average — averaging normalizes away length
    # differences between chosen and rejected responses, distorting the signal.
    return mx.sum(token_log_probs)


def dpo_loss(policy_model, ref_model, tokenizer, batch, beta):
    """Compute DPO loss for a batch of triplets.

    L = -log(sigmoid(beta * ((policy_chosen - policy_rejected) - (ref_chosen - ref_rejected))))
    """
    total_loss = mx.array(0.0)

    for triplet in batch:
        prompt = triplet["prompt"]
        chosen = triplet["chosen"]
        rejected = triplet["rejected"]

        policy_chosen = get_log_probs(policy_model, tokenizer, prompt, chosen)
        policy_rejected = get_log_probs(policy_model, tokenizer, prompt, rejected)

        ref_chosen = get_log_probs(ref_model, tokenizer, prompt, chosen)
        ref_rejected = get_log_probs(ref_model, tokenizer, prompt, rejected)

        log_ratio_chosen = policy_chosen - ref_chosen
        log_ratio_rejected = policy_rejected - ref_rejected
        loss = -nn.log_sigmoid(beta * (log_ratio_chosen - log_ratio_rejected))
        total_loss = total_loss + loss

    return total_loss / len(batch)


def evaluate_dpo(policy_model, ref_model, tokenizer, valid_data, beta, n_batches=10):
    """Compute validation DPO loss."""
    total_loss = 0.0
    n = min(n_batches, len(valid_data))
    for i in range(n):
        loss = dpo_loss(policy_model, ref_model, tokenizer, [valid_data[i]], beta)
        total_loss += loss.item()
    return total_loss / n


def finetune_dpo(model_key: str):
    """Run DPO fine-tuning for a model."""
    from mlx_lm import load
    from mlx_lm.lora import linear_to_lora_layers

    model_info = MODELS[model_key]
    model_id = model_info["mlx_id"]
    adapter_path = get_adapter_path(model_key, "dpo")
    adapter_path.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"DPO Fine-tuning: {model_info['name']}")
    print(f"Output adapters: {adapter_path}")
    print(f"{'='*60}\n")

    # Load training data (shared dataset for all models)
    if not DPO_TRAIN_PATH.exists():
        raise FileNotFoundError(f"Run data/create_unified_dataset.py first: {DPO_TRAIN_PATH}")

    train_data = load_triplets(DPO_TRAIN_PATH)
    valid_data = load_triplets(DPO_VALID_PATH)
    print(f"Train: {len(train_data)} triplets")
    print(f"Valid: {len(valid_data)} triplets\n")

    # Load policy model (will be trained)
    print("Loading policy model...")
    policy_model, tokenizer = load(model_id)

    # Apply LoRA to policy model
    lora_config = {
        "rank": DPO_LORA_CONFIG["rank"],
        "alpha": DPO_LORA_CONFIG["alpha"],
        "dropout": DPO_LORA_CONFIG["dropout"],
        "scale": DPO_LORA_CONFIG["alpha"] / DPO_LORA_CONFIG["rank"],
    }
    if DPO_LORA_CONFIG["target_modules"] != "all":
        lora_config["keys"] = DPO_LORA_CONFIG["target_modules"]

    # Freeze then apply LoRA
    policy_model.freeze()
    num_layers = len(policy_model.layers) if DPO_LORA_CONFIG["lora_layers"] == "all" else DPO_LORA_CONFIG["lora_layers"]
    linear_to_lora_layers(policy_model, num_layers=num_layers, config=lora_config)

    from mlx_lm.lora import print_trainable_parameters
    print_trainable_parameters(policy_model)

    # Save adapter config so evaluation can load the adapters
    adapter_config = {
        "model": model_id,
        "method": "dpo",
        "lora_parameters": lora_config,
        "num_layers": num_layers,
        "dpo_config": DPO_CONFIG,
    }
    with open(adapter_path / "adapter_config.json", "w") as f:
        json.dump(adapter_config, f, indent=2)

    # Load reference model (frozen, no LoRA)
    print("Loading reference model (frozen)...")
    ref_model, _ = load(model_id)
    ref_model.freeze()

    # Optimizer
    optimizer = optim.Adam(learning_rate=DPO_CONFIG["learning_rate"])
    beta = DPO_CONFIG["beta"]

    # Training loop
    print(f"\nStarting DPO training (beta={beta})...\n")
    mx.random.seed(DPO_CONFIG["seed"])
    np.random.seed(DPO_CONFIG["seed"])

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_iter = 0

    # Create loss + grad function
    def loss_fn(policy_model, batch):
        return dpo_loss(policy_model, ref_model, tokenizer, batch, beta)

    loss_and_grad = nn.value_and_grad(policy_model, loss_fn)

    for iteration in range(1, DPO_CONFIG["iters"] + 1):
        # Sample a random batch
        batch_indices = np.random.choice(len(train_data), size=DPO_CONFIG["batch_size"], replace=False)
        batch = [train_data[i] for i in batch_indices]

        # Forward + backward
        loss, grads = loss_and_grad(policy_model, batch)
        optimizer.update(policy_model, grads)
        mx.eval(policy_model.parameters(), optimizer.state)

        train_loss = loss.item()

        # Report train loss
        if iteration % DPO_CONFIG["steps_per_report"] == 0:
            train_losses.append((iteration, train_loss))
            print(f"  Iter {iteration:4d}: Train loss {train_loss:.4f}")

        # Evaluate
        if iteration % DPO_CONFIG["steps_per_eval"] == 0:
            val_loss = evaluate_dpo(policy_model, ref_model, tokenizer, valid_data, beta)
            val_losses.append((iteration, val_loss))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_iter = iteration
                # Save only the trainable LoRA weights, not the full model
                from mlx.utils import tree_flatten
                trainable = dict(tree_flatten(policy_model.trainable_parameters()))
                mx.save_safetensors(str(adapter_path / "adapters.safetensors"), trainable)
                print(f"  Iter {iteration:4d}: Val loss {val_loss:.4f}  ★ NEW BEST — saved!")
            else:
                diff = val_loss - best_val_loss
                print(f"  Iter {iteration:4d}: Val loss {val_loss:.4f}  (+{diff:.4f} from best)")

    # Save results
    output_dir = RESULTS_DIR / f"{model_key}_dpo"
    output_dir.mkdir(parents=True, exist_ok=True)

    losses_data = {
        "train_losses": [{"iter": i, "loss": l} for i, l in train_losses],
        "val_losses": [{"iter": i, "loss": l} for i, l in val_losses],
        "best_iter": best_iter,
        "best_val_loss": best_val_loss,
    }
    with open(output_dir / "training_losses.json", "w") as f:
        json.dump(losses_data, f, indent=2)

    title = f"DPO Training Loss — {model_info['name']}"
    plot_losses(train_losses, val_losses, title, output_dir / "loss_curve.png")

    print(f"\nBest validation loss: {best_val_loss:.3f} at iter {best_iter}")
    print(f"DPO fine-tuning complete! Best adapters saved to: {adapter_path}")

    return adapter_path


def run_all():
    results = {}
    for model_key in MODELS:
        try:
            adapter_path = finetune_dpo(model_key)
            results[f"{model_key}_dpo"] = str(adapter_path)
        except Exception as e:
            print(f"ERROR: {model_key}_dpo failed: {e}")
            results[f"{model_key}_dpo"] = f"FAILED: {e}"

    print(f"\n{'='*60}")
    print("ALL DPO FINE-TUNING JOBS COMPLETE")
    print(f"{'='*60}")
    for name, path in results.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DPO fine-tune models")
    parser.add_argument("--model", choices=list(MODELS.keys()))
    parser.add_argument("--all", action="store_true", help="Run all models")
    args = parser.parse_args()

    if args.model:
        finetune_dpo(args.model)
    else:
        run_all()
