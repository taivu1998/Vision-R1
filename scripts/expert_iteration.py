"""
Expert Iteration (Rejection Fine-Tuning) Script for Vision-R1.

This implements the "Iterative Rejection Fine-Tuning" technique from the project plan:
1. Generate N solutions for each problem using the SFT model
2. Filter to keep only correct solutions
3. Fine-tune on these self-generated correct traces
4. Then proceed to GRPO training

This aligns the model's policy with its own output distribution before RL,
a standard technique in state-of-the-art reasoning (DeepSeek-R1, AlphaGeometry).
"""

import sys
import os
import json
import argparse
from typing import List, Dict, Any, Optional
from tqdm import tqdm

import torch
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.model import load_model_and_processor
from src.dataset import VisualReasoningDataset
from src.rewards import extract_boxed_content
from src.utils import seed_everything, setup_logger, get_device, save_json, get_timestamp


class ExpertIterator:
    """
    Implements Expert Iteration / Rejection Sampling for VLM training.
    """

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
    def generate_samples(
        self,
        image_path: str,
        question: str,
    ) -> List[str]:
        """Generate N samples for a single problem."""
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception:
            image = Image.new('RGB', (224, 224), color='black')

        # Build messages
        messages = [
            {
                "role": "system",
                "content": """You are a visual reasoning assistant. When solving problems:
1. First, parse the visual information in <visual_parse> tags
2. Think through the problem step-by-step in <think> tags
3. Provide your final answer in \\boxed{} or <answer> tags

Be precise and show your reasoning clearly."""
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": question},
                ],
            }
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        text += "<think>"

        inputs = self.processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        # Generate multiple samples
        samples = []
        for _ in range(self.n_samples):
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.processor.tokenizer.pad_token_id,
            )

            generated_ids_trimmed = generated_ids[:, inputs.input_ids.shape[1]:]
            output = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]

            samples.append("<think>" + output)

        return samples

    def check_correctness(self, response: str, ground_truth: str) -> bool:
        """Check if a response contains the correct answer."""
        predicted = extract_boxed_content(response)
        if predicted is None:
            import re
            match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
            if match:
                predicted = match.group(1).strip()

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

        return pred_clean == gt_clean

    def run_expert_iteration(
        self,
        dataset: VisualReasoningDataset,
        output_path: str,
        min_correct_per_problem: int = 1,
    ) -> Dict[str, Any]:
        """
        Run expert iteration on a dataset.

        Args:
            dataset: Training dataset
            output_path: Path to save filtered correct solutions
            min_correct_per_problem: Minimum correct solutions to keep per problem

        Returns:
            Statistics about the filtering process
        """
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
            image_path = item['image_path']
            question = item['question']
            ground_truth = str(item.get('answer', '')).strip()

            # Skip if no ground truth
            if not ground_truth:
                continue

            # Generate samples
            samples = self.generate_samples(image_path, question)
            stats["total_samples_generated"] += len(samples)

            # Filter for correct samples
            correct_samples = []
            for sample in samples:
                if self.check_correctness(sample, ground_truth):
                    correct_samples.append(sample)

            stats["total_correct_samples"] += len(correct_samples)
            stats["samples_per_problem"].append(len(correct_samples))

            # Keep problems with at least min_correct_per_problem correct solutions
            if len(correct_samples) >= min_correct_per_problem:
                stats["problems_with_correct"] += 1

                # Add each correct solution as a training example
                for solution in correct_samples:
                    filtered_data.append({
                        "image": item.get('image', image_path),
                        "question": question,
                        "answer": ground_truth,
                        "completion": solution,
                        "source": "expert_iteration",
                    })

        # Compute statistics
        stats["coverage"] = stats["problems_with_correct"] / stats["total_problems"]
        stats["avg_correct_per_problem"] = (
            stats["total_correct_samples"] / stats["total_problems"]
        )
        stats["pass_rate"] = (
            stats["total_correct_samples"] / stats["total_samples_generated"]
            if stats["total_samples_generated"] > 0 else 0
        )

        # Save filtered data
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in filtered_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        return stats


def main():
    parser = argparse.ArgumentParser(description="Expert Iteration for Vision-R1")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to SFT model checkpoint")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to training data")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Path to save filtered data")
    parser.add_argument("--n_samples", type=int, default=16,
                        help="Number of samples per problem")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max problems to process (for debugging)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    # Setup
    seed_everything(args.seed)
    output_dir = os.path.dirname(args.output_path)
    os.makedirs(output_dir, exist_ok=True)

    logger = setup_logger(
        "ExpertIteration",
        os.path.join(output_dir, "expert_iteration.log")
    )

    device = get_device()
    logger.info(f"Using device: {device}")

    # Load model
    logger.info(f"Loading checkpoint: {args.checkpoint}")
    from peft import PeftModel, PeftConfig

    peft_config = PeftConfig.from_pretrained(args.checkpoint)
    model, processor = load_model_and_processor(
        peft_config.base_model_name_or_path,
        use_lora=False,
        device_map="auto" if str(device) == "cuda" else None
    )
    model = PeftModel.from_pretrained(model, args.checkpoint)
    if str(device) != "cuda":
        model = model.to(device)

    # Load dataset
    dataset = VisualReasoningDataset(
        data_path=args.data_path,
        processor=processor,
        mode="grpo",
        max_samples=args.max_samples,
    )
    logger.info(f"Loaded {len(dataset)} problems")

    # Run expert iteration
    iterator = ExpertIterator(
        model, processor,
        device=str(device),
        n_samples=args.n_samples,
        temperature=args.temperature,
    )

    logger.info(f"Running expert iteration with {args.n_samples} samples per problem...")
    stats = iterator.run_expert_iteration(dataset, args.output_path)

    # Log results
    logger.info("=" * 50)
    logger.info("EXPERT ITERATION COMPLETE")
    logger.info("=" * 50)
    logger.info(f"Total problems: {stats['total_problems']}")
    logger.info(f"Problems with correct solutions: {stats['problems_with_correct']}")
    logger.info(f"Coverage: {stats['coverage']*100:.1f}%")
    logger.info(f"Total samples generated: {stats['total_samples_generated']}")
    logger.info(f"Total correct samples: {stats['total_correct_samples']}")
    logger.info(f"Pass rate: {stats['pass_rate']*100:.1f}%")
    logger.info(f"Avg correct per problem: {stats['avg_correct_per_problem']:.2f}")
    logger.info(f"\nFiltered data saved to: {args.output_path}")

    # Save stats
    stats_path = os.path.join(output_dir, f"expert_iteration_stats_{get_timestamp()}.json")
    save_json(stats, stats_path)
    logger.info(f"Stats saved to: {stats_path}")


if __name__ == "__main__":
    main()
