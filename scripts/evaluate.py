"""
Evaluation Script for Vision-R1.

Supports:
- Standard evaluation (Pass@1)
- Test-Time Compute with majority voting (Pass@N)
- Blind baseline evaluation
- Thinking length vs accuracy analysis
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset import BlindBaselineDataset, VisualReasoningDataset
from src.generation import build_processor_inputs, decode_generated_tokens, load_image
from src.model import load_peft_checkpoint
from src.prompting import build_prompt_text
from src.rewards import answers_match, extract_answer_content
from src.utils import (
    compute_pass_at_k,
    get_device,
    get_timestamp,
    majority_vote,
    save_json,
    seed_everything,
    setup_logger,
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
        self.device = torch.device(device)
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
        image = load_image(image_path, use_blind_baseline=use_blind)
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

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
            pad_token_id=self.processor.tokenizer.pad_token_id,
        )

        output = decode_generated_tokens(
            self.processor, generated_ids, inputs.input_ids.shape[1]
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
        return [
            self.generate_single(image_path, question, use_blind=use_blind)
            for _ in range(n)
        ]

    def extract_answer(self, response: str) -> Optional[str]:
        """Extract the final answer from a model response."""
        return extract_answer_content(response)

    def evaluate_dataset(
        self,
        dataset: VisualReasoningDataset,
        n_samples: int = 1,
        use_blind: bool = False,
        save_predictions: bool = True,
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate the model on a dataset."""
        selection_strategy = "majority_vote" if n_samples > 1 else "first_sample"
        results = {
            "correct": 0,
            "total": 0,
            "selection_strategy": selection_strategy,
            "predictions": [],
            "thinking_lengths": [],
            "per_problem_results": [],
        }

        for idx in tqdm(range(len(dataset)), desc="Evaluating"):
            item = dataset[idx]
            image_path = item["image_path"]
            question = item["question"]
            ground_truth = str(item["answer"]).strip()

            responses = self.generate_n_samples(
                image_path, question, n=n_samples, use_blind=use_blind
            )

            sample_results = []
            extracted_answers = []
            for response in responses:
                predicted = self.extract_answer(response)
                extracted_answers.append(predicted)
                is_correct = answers_match(predicted, ground_truth)
                sample_results.append(is_correct)

                think_match = response.find("</think>")
                if think_match > 0:
                    think_content = response[7:think_match]
                    results["thinking_lengths"].append(
                        {
                            "length": len(think_content),
                            "tokens": len(think_content.split()),
                            "correct": is_correct,
                        }
                    )

            results["per_problem_results"].append(sample_results)

            if n_samples == 1:
                selected_answer = extracted_answers[0]
                final_correct = sample_results[0]
            else:
                valid_answers = [answer for answer in extracted_answers if answer is not None]
                if valid_answers:
                    selected_answer = majority_vote(valid_answers)
                    final_correct = answers_match(selected_answer, ground_truth)
                else:
                    selected_answer = None
                    final_correct = False

            if final_correct:
                results["correct"] += 1
            results["total"] += 1

            if save_predictions:
                results["predictions"].append(
                    {
                        "idx": idx,
                        "question": question,
                        "ground_truth": ground_truth,
                        "selection_strategy": selection_strategy,
                        "responses": responses[:3],
                        "first_prediction": extracted_answers[0] if extracted_answers else None,
                        "selected_prediction": selected_answer,
                        "correct": final_correct,
                    }
                )

        results["accuracy"] = (
            results["correct"] / results["total"] if results["total"] > 0 else 0
        )

        if n_samples > 1:
            results["pass_at_1"] = compute_pass_at_k(results["per_problem_results"], 1)
            results["pass_at_n"] = compute_pass_at_k(
                results["per_problem_results"], n_samples
            )
            results["majority_vote_accuracy"] = results["accuracy"]

        if output_path:
            save_json(results, output_path)

        return results


def analyze_thinking_scaling(results: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze the relationship between thinking length and accuracy."""
    thinking_data = results.get("thinking_lengths", [])
    if not thinking_data:
        return {}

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
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data_path", type=str, required=True, help="Path to evaluation data")
    parser.add_argument("--output_dir", type=str, default="outputs/eval", help="Output directory")
    parser.add_argument("--n_samples", type=int, default=1, help="Number of samples for Pass@N")
    parser.add_argument("--blind_baseline", action="store_true", help="Run blind baseline evaluation")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples to evaluate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger("Evaluation", os.path.join(args.output_dir, "eval.log"))

    device = get_device()
    logger.info("Using device: %s", device)

    logger.info("Loading checkpoint: %s", args.checkpoint)
    model, processor, device = load_peft_checkpoint(args.checkpoint, device=device)

    dataset_class = BlindBaselineDataset if args.blind_baseline else VisualReasoningDataset
    dataset = dataset_class(
        data_path=args.data_path,
        processor=processor,
        mode="eval",
        max_samples=args.max_samples,
    )
    logger.info("Loaded %s samples", len(dataset))

    evaluator = VisionR1Evaluator(
        model, processor, device=str(device), temperature=args.temperature
    )

    timestamp = get_timestamp()
    mode = "blind" if args.blind_baseline else "normal"
    output_path = os.path.join(
        args.output_dir, f"results_{mode}_n{args.n_samples}_{timestamp}.json"
    )

    logger.info(
        "Starting evaluation (n_samples=%s, blind=%s)",
        args.n_samples,
        args.blind_baseline,
    )
    results = evaluator.evaluate_dataset(
        dataset,
        n_samples=args.n_samples,
        use_blind=args.blind_baseline,
        output_path=output_path,
    )

    logger.info("=" * 50)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 50)
    logger.info(
        "Accuracy: %.4f (%s/%s)",
        results["accuracy"],
        results["correct"],
        results["total"],
    )

    if args.n_samples > 1:
        logger.info("Pass@1: %.4f", results.get("pass_at_1", 0))
        logger.info("Pass@%s: %.4f", args.n_samples, results.get("pass_at_n", 0))
        logger.info(
            "Majority Vote Accuracy: %.4f",
            results.get("majority_vote_accuracy", 0),
        )

    thinking_analysis = analyze_thinking_scaling(results)
    if thinking_analysis:
        logger.info("\nThinking Length vs Accuracy:")
        for bin_name, data in thinking_analysis.items():
            logger.info(
                "  %s tokens: %.4f (n=%s)",
                bin_name,
                data["accuracy"],
                data["count"],
            )

    logger.info("\nResults saved to: %s", output_path)


if __name__ == "__main__":
    main()
