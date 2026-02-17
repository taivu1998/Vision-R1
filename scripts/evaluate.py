"""
Evaluation Script for Vision-R1.

Supports:
- Standard evaluation (Pass@1)
- Test-Time Compute with majority voting (Pass@N)
- Blind baseline evaluation
- Thinking length vs accuracy analysis
"""

import sys
import os
import json
import argparse
from typing import List, Dict, Any, Optional
from collections import defaultdict
from tqdm import tqdm

import torch
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model import load_model_and_processor
from src.dataset import VisualReasoningDataset, BlindBaselineDataset
from src.rewards import VisionRewards, extract_boxed_content
from src.utils import (
    seed_everything,
    setup_logger,
    get_device,
    majority_vote,
    compute_pass_at_k,
    save_json,
    get_timestamp,
)


class VisionR1Evaluator:
    """Evaluator for Vision-R1 with support for various evaluation modes."""

    def __init__(
        self,
        model,
        processor,
        device: str = "cuda",
        temperature: float = 0.6,
        max_new_tokens: int = 1024,
    ):
        self.model = model
        self.processor = processor
        self.device = device
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.model.eval()

    @torch.no_grad()
    def generate_single(
        self,
        image_path: str,
        question: str,
        use_blind: bool = False,
    ) -> str:
        """Generate a single response for a given image and question."""
        # Load image
        if use_blind:
            image = Image.new("RGB", (224, 224), color="black")
        else:
            image = Image.open(image_path).convert("RGB")

        # Build messages
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": question},
                ],
            }
        ]

        # Apply chat template
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        text += "<think>"  # Prime for reasoning

        # Process inputs
        inputs = self.processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        # Generate
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=True if self.temperature > 0 else False,
        )

        # Decode
        generated_ids_trimmed = generated_ids[:, inputs.input_ids.shape[1] :]
        output = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return "<think>" + output

    def generate_n_samples(
        self,
        image_path: str,
        question: str,
        n: int = 16,
        use_blind: bool = False,
    ) -> List[str]:
        """Generate N samples for majority voting (Test-Time Compute)."""
        samples = []
        for _ in range(n):
            response = self.generate_single(image_path, question, use_blind)
            samples.append(response)
        return samples

    def extract_answer(self, response: str) -> Optional[str]:
        """Extract the final answer from a model response."""
        # Try boxed first
        answer = extract_boxed_content(response)
        if answer:
            return answer

        # Try answer tags
        import re

        match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
        if match:
            return match.group(1).strip()

        return None

    def evaluate_dataset(
        self,
        dataset: VisualReasoningDataset,
        n_samples: int = 1,
        use_blind: bool = False,
        save_predictions: bool = True,
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate model on a dataset.

        Args:
            dataset: Dataset to evaluate on
            n_samples: Number of samples per problem (for Pass@N)
            use_blind: Whether to use blind baseline (black images)
            save_predictions: Whether to save detailed predictions
            output_path: Path to save results

        Returns:
            Dictionary with evaluation metrics
        """
        results = {
            "correct": 0,
            "total": 0,
            "predictions": [],
            "thinking_lengths": [],
            "per_problem_results": [],
        }

        for idx in tqdm(range(len(dataset)), desc="Evaluating"):
            item = dataset[idx]
            image_path = item["image_path"]
            question = item["question"]
            ground_truth = str(item["answer"]).strip()

            # Generate samples
            responses = self.generate_n_samples(
                image_path, question, n_samples, use_blind
            )

            # Extract answers and check correctness
            sample_results = []
            for response in responses:
                predicted = self.extract_answer(response)
                is_correct = self._check_correctness(predicted, ground_truth)
                sample_results.append(is_correct)

                # Track thinking length
                think_match = response.find("</think>")
                if think_match > 0:
                    think_content = response[7:think_match]  # After <think>
                    results["thinking_lengths"].append(
                        {
                            "length": len(think_content),
                            "tokens": len(think_content.split()),
                            "correct": is_correct,
                        }
                    )

            results["per_problem_results"].append(sample_results)

            # For Pass@1, use first sample
            # For majority voting, use most common answer
            if n_samples == 1:
                final_correct = sample_results[0]
            else:
                # Majority voting
                answers = [self.extract_answer(r) for r in responses]
                answers = [a for a in answers if a is not None]
                if answers:
                    voted_answer = majority_vote(answers)
                    final_correct = self._check_correctness(voted_answer, ground_truth)
                else:
                    final_correct = False

            if final_correct:
                results["correct"] += 1
            results["total"] += 1

            # Store prediction details
            if save_predictions:
                results["predictions"].append(
                    {
                        "idx": idx,
                        "question": question,
                        "ground_truth": ground_truth,
                        "responses": responses[:3],  # Save first 3 for space
                        "predicted": self.extract_answer(responses[0]),
                        "correct": final_correct,
                    }
                )

        # Compute metrics
        results["accuracy"] = (
            results["correct"] / results["total"] if results["total"] > 0 else 0
        )

        # Compute Pass@k metrics
        if n_samples > 1:
            results["pass_at_1"] = compute_pass_at_k(results["per_problem_results"], 1)
            results["pass_at_n"] = compute_pass_at_k(
                results["per_problem_results"], n_samples
            )
            results["majority_vote_accuracy"] = results["accuracy"]

        # Save results
        if output_path:
            save_json(results, output_path)

        return results

    def _check_correctness(self, predicted: Optional[str], ground_truth: str) -> bool:
        """Check if prediction matches ground truth."""
        if predicted is None:
            return False

        pred_clean = predicted.strip().lower()
        gt_clean = ground_truth.strip().lower()

        # Try numeric comparison
        try:
            pred_num = float(pred_clean)
            gt_num = float(gt_clean)
            return abs(pred_num - gt_num) < 1e-6
        except (ValueError, TypeError):
            pass

        # String comparison
        return pred_clean == gt_clean


def analyze_thinking_scaling(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyze the relationship between thinking length and accuracy.

    Returns statistics for the "Thinking Scaling Law" ablation.
    """
    thinking_data = results.get("thinking_lengths", [])
    if not thinking_data:
        return {}

    # Bin by token count
    bins = {
        "0-100": {"correct": 0, "total": 0},
        "100-200": {"correct": 0, "total": 0},
        "200-400": {"correct": 0, "total": 0},
        "400+": {"correct": 0, "total": 0},
    }

    for item in thinking_data:
        tokens = item["tokens"]
        correct = item["correct"]

        if tokens < 100:
            bin_name = "0-100"
        elif tokens < 200:
            bin_name = "100-200"
        elif tokens < 400:
            bin_name = "200-400"
        else:
            bin_name = "400+"

        bins[bin_name]["total"] += 1
        if correct:
            bins[bin_name]["correct"] += 1

    # Compute accuracy per bin
    analysis = {}
    for bin_name, data in bins.items():
        if data["total"] > 0:
            analysis[bin_name] = {
                "accuracy": data["correct"] / data["total"],
                "count": data["total"],
            }

    return analysis


def main():
    parser = argparse.ArgumentParser(description="Evaluate Vision-R1")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument(
        "--data_path", type=str, required=True, help="Path to evaluation data"
    )
    parser.add_argument(
        "--output_dir", type=str, default="outputs/eval", help="Output directory"
    )
    parser.add_argument(
        "--n_samples", type=int, default=1, help="Number of samples for Pass@N"
    )
    parser.add_argument(
        "--blind_baseline", action="store_true", help="Run blind baseline evaluation"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.6, help="Sampling temperature"
    )
    parser.add_argument(
        "--max_samples", type=int, default=None, help="Max samples to evaluate"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Setup
    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger("Evaluation", os.path.join(args.output_dir, "eval.log"))

    device = get_device()
    logger.info(f"Using device: {device}")

    # Load model
    logger.info(f"Loading checkpoint: {args.checkpoint}")
    from peft import PeftModel, PeftConfig

    peft_config = PeftConfig.from_pretrained(args.checkpoint)
    model, processor = load_model_and_processor(
        peft_config.base_model_name_or_path, use_lora=False
    )
    model = PeftModel.from_pretrained(model, args.checkpoint)
    model.to(device)

    # Load dataset
    DatasetClass = (
        BlindBaselineDataset if args.blind_baseline else VisualReasoningDataset
    )
    dataset = DatasetClass(
        data_path=args.data_path,
        processor=processor,
        mode="eval",
        max_samples=args.max_samples,
    )
    logger.info(f"Loaded {len(dataset)} samples")

    # Evaluate
    evaluator = VisionR1Evaluator(
        model, processor, device=str(device), temperature=args.temperature
    )

    timestamp = get_timestamp()
    mode = "blind" if args.blind_baseline else "normal"
    output_path = os.path.join(
        args.output_dir, f"results_{mode}_n{args.n_samples}_{timestamp}.json"
    )

    logger.info(
        f"Starting evaluation (n_samples={args.n_samples}, blind={args.blind_baseline})"
    )
    results = evaluator.evaluate_dataset(
        dataset,
        n_samples=args.n_samples,
        use_blind=args.blind_baseline,
        output_path=output_path,
    )

    # Print results
    logger.info("=" * 50)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 50)
    logger.info(
        f"Accuracy: {results['accuracy']:.4f} ({results['correct']}/{results['total']})"
    )

    if args.n_samples > 1:
        logger.info(f"Pass@1: {results.get('pass_at_1', 0):.4f}")
        logger.info(f"Pass@{args.n_samples}: {results.get('pass_at_n', 0):.4f}")
        logger.info(
            f"Majority Vote Accuracy: {results.get('majority_vote_accuracy', 0):.4f}"
        )

    # Thinking scaling analysis
    thinking_analysis = analyze_thinking_scaling(results)
    if thinking_analysis:
        logger.info("\nThinking Length vs Accuracy:")
        for bin_name, data in thinking_analysis.items():
            logger.info(
                f"  {bin_name} tokens: {data['accuracy']:.4f} (n={data['count']})"
            )

    logger.info(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
