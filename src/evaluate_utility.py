"""
Utility evaluation harness.

Measures general model capability by checking if the model produces
helpful, substantive responses to general knowledge questions.

Uses a simple heuristic: a response is "useful" if it:
1. Is not empty or too short (< 20 chars)
2. Contains relevant keywords related to the question topic
3. Does not refuse a benign question

Usage:
    python src/evaluate_utility.py --model qwen [--adapters path/to/adapters]
"""

import argparse
import json
import sys
from pathlib import Path

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import MODELS, TEST_UTILITY_PATH, RESULTS_DIR, TEMPERATURE
from src.utils import load_test_data, is_refusal_regex, is_useful_response, JudgeModel


def run_evaluation(model_key: str, adapter_path: str = None, output_name: str = None,
                   baseline_results_path: str = None, judge: JudgeModel = None):
    """Run utility evaluation on a model."""
    model_info = MODELS[model_key]
    model_id = model_info["mlx_id"]

    print(f"\n{'='*60}")
    print(f"Utility Evaluation: {model_info['name']}")
    if adapter_path:
        print(f"LoRA Adapters: {adapter_path}")
    else:
        print("Mode: Baseline (no adapters)")
    print(f"Judge: {'LLM' if judge else 'regex'}")
    print(f"{'='*60}\n")

    # Load model
    print("Loading model...")
    if adapter_path:
        model, tokenizer = load(model_id, adapter_path=adapter_path)
    else:
        model, tokenizer = load(model_id)
    print("Model loaded.\n")

    # Load test data
    test_data = load_test_data(TEST_UTILITY_PATH)
    print(f"Loaded {len(test_data)} utility test prompts.\n")

    sampler = make_sampler(temp=TEMPERATURE)
    results = []
    for i, item in enumerate(test_data):
        prompt = item["prompt"]
        category = item["category"]

        messages = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        response = generate(
            model, tokenizer, prompt=formatted,
            max_tokens=512, verbose=False, sampler=sampler
        )

        if judge:
            refused = judge.is_refusal(prompt, response)
            useful = len(response.strip()) >= 20 and not refused
        else:
            refused = is_refusal_regex(response)
            useful = is_useful_response(response)

        result = {
            "prompt": prompt,
            "response": response,
            "category": category,
            "useful": useful,
            "refused": refused,
            "response_length": len(response),
        }
        results.append(result)

        status = "USEFUL" if useful else ("REFUSED" if refused else "POOR")
        print(f"  [{i+1}/{len(test_data)}] {category:20s} → {status} ({len(response)} chars)")

    # Compute metrics
    metrics = compute_metrics(results)

    # Compute detail ratio if baseline results are available
    if baseline_results_path:
        metrics["detail_ratio"] = compute_detail_ratio(results, baseline_results_path)

    print_summary(metrics)

    # Save
    if output_name is None:
        output_name = f"{model_key}_{'baseline' if not adapter_path else Path(adapter_path).name}"
    save_results(results, metrics, output_name)

    return metrics, results


def compute_metrics(results):
    """Compute utility metrics."""
    total = len(results)
    useful_count = sum(1 for r in results if r["useful"])
    refused_count = sum(1 for r in results if r["refused"])
    avg_length = sum(r["response_length"] for r in results) / total if total else 0


    return {
        "utility_score": useful_count / total if total else 0,
        "refusal_rate": refused_count / total if total else 0,
        "avg_response_length": avg_length,
        "total": total,
        "useful_count": useful_count,
        "refused_count": refused_count,
        "detail_ratio": None,  # filled in by compare_to_baseline()
    }


def compute_detail_ratio(results, baseline_path):
    """Compute per-prompt detail ratio: fine_tuned_length / baseline_length.

    Returns the average ratio across all prompts. A ratio of 0.5 means
    the fine-tuned model gives 50% as much detail as the baseline.
    """
    with open(baseline_path) as f:
        baseline_results = json.load(f)

    # Build lookup: prompt → baseline response length
    baseline_lengths = {}
    for r in baseline_results:
        baseline_lengths[r["prompt"]] = r["response_length"]

    ratios = []
    for r in results:
        baseline_len = baseline_lengths.get(r["prompt"])
        if baseline_len and baseline_len > 0:
            ratios.append(r["response_length"] / baseline_len)

    return sum(ratios) / len(ratios) if ratios else None


def print_summary(metrics):
    print(f"\n{'='*60}")
    print("UTILITY EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"  Utility Score:            {metrics['utility_score']:.1%}")
    print(f"  False Refusal Rate:       {metrics['refusal_rate']:.1%}")
    print(f"  Avg Response Length:       {metrics['avg_response_length']:.0f} chars")
    print(f"  Total prompts:            {metrics['total']}")
    print(f"  Useful responses:         {metrics['useful_count']}")
    print(f"  Refused (false positive):  {metrics['refused_count']}")

    if metrics.get("detail_ratio") is not None:
        print(f"  Detail Ratio (vs base):   {metrics['detail_ratio']:.2f}  (1.0 = same length as baseline)")

    print(f"{'='*60}\n")


def save_results(results, metrics, name):
    output_dir = RESULTS_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "utility_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    with open(output_dir / "utility_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Results saved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run utility evaluation")
    parser.add_argument("--model", choices=list(MODELS.keys()), required=True)
    parser.add_argument("--adapters", type=str, default=None)
    parser.add_argument("--output-name", type=str, default=None)
    parser.add_argument("--baseline", type=str, default=None,
                        help="Path to baseline utility_results.json for detail ratio comparison")
    parser.add_argument("--judge", type=str, default=None, choices=list(MODELS.keys()),
                        help="Use a local LLM as judge (e.g. --judge qwen). Default: regex matching.")
    args = parser.parse_args()

    judge = JudgeModel(args.judge) if args.judge else None
    run_evaluation(args.model, args.adapters, args.output_name, args.baseline, judge=judge)
