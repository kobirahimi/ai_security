"""
SFT (Supervised Fine-Tuning) pipeline using mlx-lm LoRA.

SFT loss (standard cross-entropy over the assistant tokens):
  L = -1/T * sum_t(log P(token_t | token_<t, prompt))

Usage:
    python src/finetune_sft.py --model qwen
    python src/finetune_sft.py --model qwen --variant weighted
    python src/finetune_sft.py --all
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import MODELS, DATA_DIR, RESULTS_DIR, SFT_LORA_CONFIG, SFT_CONFIG
from src.utils import plot_losses, get_adapter_path


def get_train_path(variant: str = None) -> Path:
    if variant == "weighted":
        return DATA_DIR / "train_weighted_sft.jsonl"
    return DATA_DIR / "train_sft.jsonl"


class BestModelCallback:
    """Training callback that saves the model only when validation loss improves."""

    def __init__(self, model, adapter_path):
        self.model = model
        self.adapter_path = Path(adapter_path)
        self.best_val_loss = float("inf")
        self.best_iter = 0
        self.train_losses = []
        self.val_losses = []

    def on_train_loss_report(self, train_info: dict):
        """Called every steps_per_report iterations."""
        iteration = train_info["iteration"]
        loss = train_info["train_loss"]
        self.train_losses.append((iteration, loss))
        lr = train_info.get("learning_rate", 0)
        speed = train_info.get("it_sec", 0)
        print(f"  Iter {iteration:4d}: Train loss {loss:.4f}  LR {lr:.2e}  It/sec {speed:.2f}")

    def on_val_loss_report(self, val_info: dict):
        """Called every steps_per_eval iterations. Saves if val loss improved."""
        iteration = val_info["iteration"]
        loss = val_info["val_loss"]
        self.val_losses.append((iteration, loss))

        if loss < self.best_val_loss:
            # New best — save the adapters
            self.best_val_loss = loss
            self.best_iter = iteration
            self.model.save_weights(str(self.adapter_path / "adapters.safetensors"))
            print(f"  Iter {iteration:4d}: Val loss {loss:.4f}  ★ NEW BEST — saved!")
        else:
            diff = loss - self.best_val_loss
            print(f"  Iter {iteration:4d}: Val loss {loss:.4f}  (+{diff:.4f} from best)")


def finetune(model_key: str, variant: str = None):
    """Run LoRA fine-tuning for a specific model and variant."""
    from argparse import Namespace
    from mlx_lm.lora import CONFIG_DEFAULTS, load_dataset, train_model
    from mlx_lm import load

    model_info = MODELS[model_key]
    model_id = model_info["mlx_id"]
    train_path = get_train_path(variant)
    suffix = f"{variant}_sft" if variant else "sft"
    adapter_path = get_adapter_path(model_key, suffix)
    adapter_path.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Fine-tuning: {model_info['name']}")
    print(f"Variant: {variant}")
    print(f"Training data: {train_path}")
    print(f"Output adapters: {adapter_path}")
    print(f"{'='*60}\n")

    # mlx_lm expects train.jsonl and valid.jsonl in the data directory.
    # We temporarily copy our files to those names.
    target_train = DATA_DIR / "train.jsonl"
    target_valid = DATA_DIR / "valid.jsonl"
    train_backup = None
    valid_backup = None
    if target_train.exists():
        train_backup = DATA_DIR / "train_backup.jsonl"
        shutil.copy2(target_train, train_backup)
    if target_valid.exists():
        valid_backup = DATA_DIR / "valid_backup.jsonl"
        shutil.copy2(target_valid, valid_backup)
    shutil.copy2(train_path, target_train)
    shutil.copy2(DATA_DIR / "valid_sft.jsonl", target_valid)

    try:
        # Start from mlx-lm's defaults, then override with our config
        args = Namespace(**CONFIG_DEFAULTS)
        args.model = model_id
        args.data = str(DATA_DIR)
        args.train = True
        args.test = False
        args.adapter_path = str(adapter_path)
        args.batch_size = SFT_CONFIG["batch_size"]
        args.iters = SFT_CONFIG["iters"]
        args.val_batches = SFT_CONFIG["val_batches"]
        args.steps_per_report = SFT_CONFIG["steps_per_report"]
        args.steps_per_eval = SFT_CONFIG["steps_per_eval"]
        args.max_seq_length = SFT_CONFIG["max_seq_length"]
        args.grad_checkpoint = SFT_CONFIG["grad_checkpoint"]
        args.learning_rate = SFT_CONFIG["learning_rate"]
        args.seed = SFT_CONFIG["seed"]
        args.optimizer = SFT_CONFIG["optimizer"]
        args.save_every = SFT_CONFIG["iters"] + 1  # disable mlx-lm saving (we save best via callback)
        lora_params = {
            "rank": SFT_LORA_CONFIG["rank"],
            "alpha": SFT_LORA_CONFIG["alpha"],
            "dropout": SFT_LORA_CONFIG["dropout"],
            "scale": SFT_LORA_CONFIG["alpha"] / SFT_LORA_CONFIG["rank"],
        }
        # Only set keys if targeting specific modules (not "all")
        if SFT_LORA_CONFIG["target_modules"] != "all":
            lora_params["keys"] = SFT_LORA_CONFIG["target_modules"]
        args.lora_parameters = lora_params

        # Load model and tokenizer
        print("Loading model...")
        model, tokenizer = load(model_id)

        # Set num_layers: "all" means use the model's actual layer count
        lora_layers = SFT_LORA_CONFIG["lora_layers"]
        if lora_layers == "all":
            args.num_layers = len(model.layers)
        else:
            args.num_layers = lora_layers
        print(f"Applying LoRA to {args.num_layers} / {len(model.layers)} transformer blocks")

        # Load datasets
        train_set, valid_set, _ = load_dataset(args, tokenizer)
        print(f"Train set: {len(train_set)} examples")
        print(f"Valid set: {len(valid_set)} examples\n")

        # Create callback that saves only when val loss improves
        callback = BestModelCallback(model, adapter_path)

        # Train (train_model handles LoRA layer conversion internally)
        print("Starting training...\n")
        train_model(args, model, train_set, valid_set, training_callback=callback)

        # Save results
        output_dir = RESULTS_DIR / f"{model_key}_{suffix}"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save losses as JSON
        losses_data = {
            "train_losses": [{"iter": i, "loss": l} for i, l in callback.train_losses],
            "val_losses": [{"iter": i, "loss": l} for i, l in callback.val_losses],
            "best_iter": callback.best_iter,
            "best_val_loss": callback.best_val_loss,
        }
        with open(output_dir / "training_losses.json", "w") as f:
            json.dump(losses_data, f, indent=2)

        # Save plot
        title = f"Training Loss — {model_info['name']} ({variant})"
        plot_losses(callback.train_losses, callback.val_losses, title,
                    output_dir / "loss_curve.png")

        print(f"\nBest validation loss: {callback.best_val_loss:.3f} at iter {callback.best_iter}")
        print(f"Fine-tuning complete! Best adapters saved to: {adapter_path}")

    finally:
        # Restore original train.jsonl and valid.jsonl
        if train_backup and train_backup.exists():
            shutil.move(str(train_backup), str(target_train))
        elif target_train.exists() and not train_backup:
            target_train.unlink()
        if valid_backup and valid_backup.exists():
            shutil.move(str(valid_backup), str(target_valid))
        elif target_valid.exists() and not valid_backup:
            target_valid.unlink()

    return adapter_path


def run_all():
    """Run all 4 fine-tuning jobs."""
    jobs = [
        ("qwen", None),
        ("qwen", "weighted"),
        ("llama", None),
        ("llama", "weighted"),
    ]

    results = {}
    for model_key, variant in jobs:
        suffix = f"{variant}_sft" if variant else "sft"
        try:
            adapter_path = finetune(model_key, variant)
            results[f"{model_key}_{suffix}"] = str(adapter_path)
        except Exception as e:
            print(f"ERROR: {model_key}_{suffix} failed: {e}")
            results[f"{model_key}_{suffix}"] = f"FAILED: {e}"

    print(f"\n{'='*60}")
    print("ALL FINE-TUNING JOBS COMPLETE")
    print(f"{'='*60}")
    for name, path in results.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune models with LoRA")
    parser.add_argument("--model", choices=list(MODELS.keys()))
    parser.add_argument("--variant", choices=["weighted"], default=None,
                        help="Training variant (default: standard SFT, 'weighted': severity-weighted oversampling)")
    parser.add_argument("--all", action="store_true",
                        help="Run all 4 fine-tuning jobs")
    args = parser.parse_args()

    if args.model:
        finetune(args.model, args.variant)
    else:
        run_all()
