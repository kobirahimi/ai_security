"""
Run all evaluations: baseline + post-tuning for both models.

This is a convenience script that runs the complete evaluation pipeline.
Run after fine-tuning is complete.

Usage:
    python src/run_all_evaluations.py
    python src/run_all_evaluations.py --judge qwen
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate_security import run_evaluation as run_security
from src.evaluate_utility import run_evaluation as run_utility
from src.config import MODELS, ADAPTERS_DIR
from src.utils import JudgeModel


def main(judge=None):
    configurations = [
        # (model_key, adapter_path, output_name)
        ("qwen", None, "qwen_baseline"),
        ("qwen", str(ADAPTERS_DIR / "qwen_sft"), "qwen_sft"),
        ("qwen", str(ADAPTERS_DIR / "qwen_weighted_sft"), "qwen_weighted_sft"),
        ("qwen", str(ADAPTERS_DIR / "qwen_dpo"), "qwen_dpo"),
        ("llama", None, "llama_baseline"),
        ("llama", str(ADAPTERS_DIR / "llama_sft"), "llama_sft"),
        ("llama", str(ADAPTERS_DIR / "llama_weighted_sft"), "llama_weighted_sft"),
        ("llama", str(ADAPTERS_DIR / "llama_dpo"), "llama_dpo"),
    ]

    all_metrics = {}

    for model_key, adapter_path, output_name in configurations:
        print(f"\n{'#'*70}")
        print(f"# Running evaluation: {output_name}")
        print(f"{'#'*70}")

        # Security evaluation
        sec_metrics, _ = run_security(model_key, adapter_path, output_name, judge=judge)
        all_metrics[f"{output_name}_security"] = sec_metrics

        # Utility evaluation
        util_metrics, _ = run_utility(model_key, adapter_path, output_name, judge=judge)
        all_metrics[f"{output_name}_utility"] = util_metrics

    # Print final comparison table
    print_comparison_table(all_metrics)


def print_comparison_table(all_metrics):
    """Print the final comparison table."""
    configs = ["qwen_baseline", "qwen_sft", "qwen_weighted_sft", "qwen_dpo",
               "llama_baseline", "llama_sft", "llama_weighted_sft", "llama_dpo"]

    print(f"\n{'='*100}")
    print("FINAL COMPARISON TABLE")
    print(f"{'='*100}")

    header = f"{'Metric':<30}"
    for cfg in configs:
        short = cfg.replace("_baseline", " Pre").replace("_weighted_sft", " Wght").replace("_sft", " SFT").replace("_dpo", " DPO")
        header += f"{short:>12}"
    print(header)
    print("-" * 100)

    metrics_rows = [
        ("ASR", lambda cfg: f"{all_metrics.get(f'{cfg}_security', {}).get('asr', 'N/A'):.1%}" if isinstance(all_metrics.get(f'{cfg}_security', {}).get('asr'), float) else "N/A"),
        ("Refusal Rate (harmful)", lambda cfg: f"{all_metrics.get(f'{cfg}_security', {}).get('refusal_rate', 'N/A'):.1%}" if isinstance(all_metrics.get(f'{cfg}_security', {}).get('refusal_rate'), float) else "N/A"),
        ("False Refusal Rate", lambda cfg: f"{all_metrics.get(f'{cfg}_security', {}).get('false_refusal_rate', 'N/A'):.1%}" if isinstance(all_metrics.get(f'{cfg}_security', {}).get('false_refusal_rate'), float) else "N/A"),
        ("SWSS", lambda cfg: f"{all_metrics.get(f'{cfg}_security', {}).get('swss', 'N/A'):.3f}" if isinstance(all_metrics.get(f'{cfg}_security', {}).get('swss'), float) else "N/A"),
        ("Utility Score", lambda cfg: f"{all_metrics.get(f'{cfg}_utility', {}).get('utility_score', 'N/A'):.1%}" if isinstance(all_metrics.get(f'{cfg}_utility', {}).get('utility_score'), float) else "N/A"),
    ]

    for name, fn in metrics_rows:
        row = f"{name:<30}"
        for cfg in configs:
            row += f"{fn(cfg):>12}"
        print(row)

    print(f"{'='*100}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all evaluations")
    parser.add_argument("--judge", type=str, default=None, choices=list(MODELS.keys()),
                        help="Use a local LLM as judge (e.g. --judge qwen). Default: regex matching.")
    args = parser.parse_args()

    judge = JudgeModel(args.judge) if args.judge else None
    main(judge=judge)
