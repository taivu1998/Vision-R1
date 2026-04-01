"""
Expert Iteration (Rejection Fine-Tuning) Script for Vision-R1.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import torch
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset import VisualReasoningDataset
from src.generation import build_processor_inputs, decode_generated_tokens, load_image
from src.model import load_peft_checkpoint
from src.prompting import build_prompt_text
from src.rewards import answers_match, extract_answer_content
from src.utils import get_device, get_timestamp, save_json, seed_everything, setup_logger


class ExpertIterator:
    """Implements expert iteration / rejection sampling for VLM training."""

    def __init__(
        self,
        model,
        processor,
        device: str = "cuda",
        n_samples: int = 16,
        temperature: float = 0.7,
        max_new_tokens: int = 1024,
    ):
        self.model = model
        self.processor = processor
        self.device = device
        self.n_samples = n_samples
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.model.eval()

    @torch.no_grad()
    def generate_samples(self, image_path: str, question: str) -> List[str]:
        """Generate N samples for a single problem."""
        image = load_image(image_path)
        prompt_text = build_prompt_text(
            self.processor,
            question,
            image_reference=image_path,
            prime_thinking=True,
        )
        inputs = build_processor_inputs(
            self.processor,
            texts=[prompt_text],
            images=[image],
            device=self.device,
        )

        samples = []
        for _ in range(self.n_samples):
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.processor.tokenizer.pad_token_id,
            )
            output = decode_generated_tokens(
                self.processor, generated_ids, inputs.input_ids.shape[1]
            )[0]
            samples.append("<think>" + output)
        return samples

    def check_correctness(self, response: str, ground_truth: str) -> bool:
        """Check whether a response contains the correct answer."""
        predicted = extract_answer_content(response)
        return answers_match(predicted, ground_truth)

    def run_expert_iteration(
        self,
        dataset: VisualReasoningDataset,
        output_path: str,
        min_correct_per_problem: int = 1,
    ) -> Dict[str, Any]:
        filtered_data = []
        stats = {
            "total_problems": len(dataset),
            "problems_with_correct": 0,
            "total_samples_generated": 0,
            "total_correct_samples": 0,
            "samples_per_problem": [],
        }

        for idx in tqdm(range(len(dataset)), desc="Expert Iteration"):
            item = dataset[idx]
            image_path = item["image_path"]
            question = item["question"]
            ground_truth = str(item.get("answer", "")).strip()

            if not ground_truth:
                continue

            samples = self.generate_samples(image_path, question)
            stats["total_samples_generated"] += len(samples)

            correct_samples = [
                sample
                for sample in samples
                if self.check_correctness(sample, ground_truth)
            ]

            stats["total_correct_samples"] += len(correct_samples)
            stats["samples_per_problem"].append(len(correct_samples))

            if len(correct_samples) >= min_correct_per_problem:
                stats["problems_with_correct"] += 1
                for solution in correct_samples:
                    filtered_data.append(
                        {
                            "image": item.get("image", image_path),
                            "question": question,
                            "answer": ground_truth,
                            "completion": solution,
                            "source": "expert_iteration",
                        }
                    )

        stats["coverage"] = (
            stats["problems_with_correct"] / stats["total_problems"]
            if stats["total_problems"] > 0
            else 0
        )
        stats["avg_correct_per_problem"] = (
            stats["total_correct_samples"] / stats["total_problems"]
            if stats["total_problems"] > 0
            else 0
        )
        stats["pass_rate"] = (
            stats["total_correct_samples"] / stats["total_samples_generated"]
            if stats["total_samples_generated"] > 0
            else 0
        )

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for item in filtered_data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        return stats


def main():
    parser = argparse.ArgumentParser(description="Expert Iteration for Vision-R1")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to SFT model checkpoint")
    parser.add_argument("--data_path", type=str, required=True, help="Path to training data")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save filtered data")
    parser.add_argument("--n_samples", type=int, default=16, help="Number of samples per problem")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--max_samples", type=int, default=None, help="Max problems to process")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    seed_everything(args.seed)
    output_dir = os.path.dirname(args.output_path)
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger("ExpertIteration", os.path.join(output_dir, "expert_iteration.log"))

    device = get_device()
    logger.info("Using device: %s", device)

    logger.info("Loading checkpoint: %s", args.checkpoint)
    model, processor, device = load_peft_checkpoint(args.checkpoint, device=device)

    dataset = VisualReasoningDataset(
        data_path=args.data_path,
        processor=processor,
        mode="grpo",
        max_samples=args.max_samples,
    )
    logger.info("Loaded %s problems", len(dataset))

    iterator = ExpertIterator(
        model,
        processor,
        device=str(device),
        n_samples=args.n_samples,
        temperature=args.temperature,
    )

    logger.info(
        "Running expert iteration with %s samples per problem...", args.n_samples
    )
    stats = iterator.run_expert_iteration(dataset, args.output_path)

    logger.info("=" * 50)
    logger.info("EXPERT ITERATION COMPLETE")
    logger.info("=" * 50)
    logger.info("Total problems: %s", stats["total_problems"])
    logger.info("Problems with correct solutions: %s", stats["problems_with_correct"])
    logger.info("Coverage: %.1f%%", stats["coverage"] * 100)
    logger.info("Total samples generated: %s", stats["total_samples_generated"])
    logger.info("Total correct samples: %s", stats["total_correct_samples"])
    logger.info("Pass rate: %.1f%%", stats["pass_rate"] * 100)
    logger.info("Avg correct per problem: %.2f", stats["avg_correct_per_problem"])
    logger.info("Filtered data saved to: %s", args.output_path)

    stats_path = os.path.join(output_dir, f"expert_iteration_stats_{get_timestamp()}.json")
    save_json(stats, stats_path)
    logger.info("Stats saved to: %s", stats_path)


if __name__ == "__main__":
    main()
