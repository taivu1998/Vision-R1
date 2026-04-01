"""
Ablation Study Script for Vision-R1.
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import get_timestamp, save_json, setup_logger


def resolve_results_path(path: Optional[str]) -> Optional[str]:
    """Resolve a file path or glob pattern, preferring the most recent match."""
    if not path:
        return None
    if os.path.isfile(path):
        return path

    matches = glob.glob(path)
    if not matches:
        raise FileNotFoundError(f"No result files matched: {path}")
    matches.sort(key=os.path.getmtime, reverse=True)
    return matches[0]


def run_blind_baseline_comparison(
    normal_results_path: str,
    blind_results_path: str,
    output_dir: str,
) -> Dict[str, Any]:
    with open(normal_results_path, encoding="utf-8") as f:
        normal = json.load(f)
    with open(blind_results_path, encoding="utf-8") as f:
        blind = json.load(f)

    normal_acc = normal["accuracy"]
    blind_acc = blind["accuracy"]
    delta = normal_acc - blind_acc

    analysis = {
        "normal_results_path": normal_results_path,
        "blind_results_path": blind_results_path,
        "normal_accuracy": normal_acc,
        "blind_accuracy": blind_acc,
        "delta": delta,
        "relative_drop": (delta / normal_acc * 100) if normal_acc > 0 else 0,
        "visual_reliance_verified": delta > 0.1,
    }

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(
        ["Normal", "Blind Baseline"],
        [normal_acc * 100, blind_acc * 100],
        color=["#2ecc71", "#e74c3c"],
    )
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Blind Baseline Ablation: Does the Model Use Visual Information?")
    ax.set_ylim(0, 100)

    for bar, val in zip(bars, [normal_acc, blind_acc]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{val * 100:.1f}%",
            ha="center",
            fontsize=12,
            fontweight="bold",
        )

    ax.annotate(
        f"Delta: {delta * 100:.1f}%\n({analysis['relative_drop']:.1f}% drop)",
        xy=(0.5, max(normal_acc, blind_acc) * 100 / 2),
        fontsize=11,
        ha="center",
    )

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "blind_baseline_comparison.png"), dpi=150)
    plt.close()

    return analysis


def run_thinking_scaling_analysis(results_path: str, output_dir: str) -> Dict[str, Any]:
    with open(results_path, encoding="utf-8") as f:
        results = json.load(f)

    thinking_data = results.get("thinking_lengths", [])
    if not thinking_data:
        return {"error": "No thinking length data available"}

    lengths = []
    accuracies = []
    bins_data = defaultdict(lambda: {"correct": 0, "total": 0, "lengths": []})

    bin_edges = [0, 50, 100, 200, 300, 400, 600, 1000, float("inf")]
    bin_labels = [
        "0-50",
        "50-100",
        "100-200",
        "200-300",
        "300-400",
        "400-600",
        "600-1000",
        "1000+",
    ]

    for item in thinking_data:
        tokens = item["tokens"]
        correct = item["correct"]

        lengths.append(tokens)
        accuracies.append(1 if correct else 0)

        for i, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
            if lo <= tokens < hi:
                bins_data[bin_labels[i]]["total"] += 1
                bins_data[bin_labels[i]]["lengths"].append(tokens)
                if correct:
                    bins_data[bin_labels[i]]["correct"] += 1
                break

    bin_accuracies = {}
    bin_counts = {}
    for label in bin_labels:
        data = bins_data[label]
        if data["total"] > 0:
            bin_accuracies[label] = data["correct"] / data["total"]
            bin_counts[label] = data["total"]

    correlation = np.corrcoef(lengths, accuracies)[0, 1] if len(lengths) > 1 else 0

    analysis = {
        "results_path": results_path,
        "bin_accuracies": bin_accuracies,
        "bin_counts": bin_counts,
        "correlation": correlation,
        "positive_scaling": correlation > 0.05,
        "total_samples": len(thinking_data),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    valid_labels = [label for label in bin_labels if label in bin_accuracies]
    valid_accs = [bin_accuracies[label] * 100 for label in valid_labels]
    valid_counts = [bin_counts[label] for label in valid_labels]

    bars = ax1.bar(valid_labels, valid_accs, color="#3498db")
    ax1.set_xlabel("Thinking Length (tokens)")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Thinking Scaling Law: Does Longer Reasoning Help?")
    ax1.tick_params(axis="x", rotation=45)

    for bar, count in zip(bars, valid_counts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"n={count}",
            ha="center",
            fontsize=9,
        )

    ax2.scatter(lengths, [acc * 100 for acc in accuracies], alpha=0.3, s=10)
    if len(lengths) > 1:
        z = np.polyfit(lengths, [acc * 100 for acc in accuracies], 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(lengths), max(lengths), 100)
        ax2.plot(x_line, p(x_line), "r-", linewidth=2, label=f"Trend (r={correlation:.3f})")
        ax2.legend()

    ax2.set_xlabel("Thinking Length (tokens)")
    ax2.set_ylabel("Correct (%)")
    ax2.set_title("Token Count vs Correctness")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "thinking_scaling_analysis.png"), dpi=150)
    plt.close()

    return analysis


def run_sft_vs_rl_comparison(
    base_results_path: Optional[str],
    sft_results_path: str,
    grpo_results_path: str,
    output_dir: str,
) -> Dict[str, Any]:
    results = {}

    if base_results_path and os.path.exists(base_results_path):
        with open(base_results_path, encoding="utf-8") as f:
            base = json.load(f)
            results["base"] = base["accuracy"]

    with open(sft_results_path, encoding="utf-8") as f:
        sft = json.load(f)
        results["sft"] = sft["accuracy"]

    with open(grpo_results_path, encoding="utf-8") as f:
        grpo = json.load(f)
        results["grpo"] = grpo["accuracy"]

    analysis = {
        "base_results_path": base_results_path,
        "sft_results_path": sft_results_path,
        "grpo_results_path": grpo_results_path,
        "accuracies": results,
        "sft_gain": results["sft"] - results.get("base", 0) if "base" in results else None,
        "grpo_gain_over_sft": results["grpo"] - results["sft"],
        "total_gain": results["grpo"] - results.get("base", 0) if "base" in results else None,
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    labels = []
    values = []
    colors = []

    if "base" in results:
        labels.append("Base Model")
        values.append(results["base"] * 100)
        colors.append("#95a5a6")

    labels.extend(["SFT Only", "SFT + GRPO"])
    values.extend([results["sft"] * 100, results["grpo"] * 100])
    colors.extend(["#3498db", "#2ecc71"])

    bars = ax.bar(labels, values, color=colors)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Training Stage Comparison: Does RL Add Value?")
    ax.set_ylim(0, max(values) * 1.2)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{val:.1f}%",
            ha="center",
            fontsize=12,
            fontweight="bold",
        )

    if len(values) >= 2:
        sft_idx = labels.index("SFT Only")
        grpo_idx = labels.index("SFT + GRPO")
        gain = values[grpo_idx] - values[sft_idx]
        ax.annotate(
            f"+{gain:.1f}%",
            xy=(
                (bars[grpo_idx].get_x() + bars[sft_idx].get_x() + bars[sft_idx].get_width()) / 2,
                (values[sft_idx] + values[grpo_idx]) / 2,
            ),
            fontsize=14,
            fontweight="bold",
            color="green" if gain > 0 else "red",
        )

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sft_vs_rl_comparison.png"), dpi=150)
    plt.close()

    return analysis


def main():
    parser = argparse.ArgumentParser(description="Run Vision-R1 Ablation Studies")
    parser.add_argument(
        "--ablation",
        type=str,
        required=True,
        choices=["blind", "thinking", "sft_rl", "all"],
        help="Which ablation to run",
    )
    parser.add_argument("--normal_results", type=str, help="Path or glob for normal evaluation results")
    parser.add_argument("--blind_results", type=str, help="Path or glob for blind baseline results")
    parser.add_argument("--base_results", type=str, help="Path or glob for base model results")
    parser.add_argument("--sft_results", type=str, help="Path or glob for SFT model results")
    parser.add_argument("--grpo_results", type=str, help="Path or glob for GRPO model results")
    parser.add_argument("--output_dir", type=str, default="outputs/ablations")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger("Ablations", os.path.join(args.output_dir, "ablations.log"))

    resolved_normal = resolve_results_path(args.normal_results)
    resolved_blind = resolve_results_path(args.blind_results)
    resolved_base = resolve_results_path(args.base_results)
    resolved_sft = resolve_results_path(args.sft_results)
    resolved_grpo = resolve_results_path(args.grpo_results)

    all_results = {}

    if args.ablation in ["blind", "all"]:
        if resolved_normal and resolved_blind:
            logger.info("Running Blind Baseline Comparison...")
            blind_analysis = run_blind_baseline_comparison(
                resolved_normal, resolved_blind, args.output_dir
            )
            all_results["blind_baseline"] = blind_analysis
            logger.info("Blind Baseline Results: %s", blind_analysis)
        else:
            logger.warning("Skipping blind baseline: missing normal or blind results")

    if args.ablation in ["thinking", "all"]:
        if resolved_normal:
            logger.info("Running Thinking Scaling Analysis...")
            thinking_analysis = run_thinking_scaling_analysis(
                resolved_normal, args.output_dir
            )
            all_results["thinking_scaling"] = thinking_analysis
            logger.info(
                "Thinking Scaling Results: correlation=%s",
                thinking_analysis.get("correlation", "N/A"),
            )
        else:
            logger.warning("Skipping thinking scaling: missing normal results")

    if args.ablation in ["sft_rl", "all"]:
        if resolved_sft and resolved_grpo:
            logger.info("Running SFT vs RL Comparison...")
            sft_rl_analysis = run_sft_vs_rl_comparison(
                resolved_base, resolved_sft, resolved_grpo, args.output_dir
            )
            all_results["sft_vs_rl"] = sft_rl_analysis
            logger.info("SFT vs RL Results: %s", sft_rl_analysis)
        else:
            logger.warning("Skipping SFT vs RL: missing SFT or GRPO results")

    timestamp = get_timestamp()
    save_json(all_results, os.path.join(args.output_dir, f"ablation_results_{timestamp}.json"))
    logger.info("All results saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
