"""
Inference Script for Vision-R1.

Supports:
- Single image inference
- Best-of-N sampling with majority voting
- Flexible device selection (CUDA, MPS, CPU)
"""

import sys
import os
import argparse
from typing import List, Optional

import torch
from peft import PeftModel, PeftConfig
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.model import load_model_and_processor
from src.rewards import extract_boxed_content
from src.utils import get_device, majority_vote


def inference(
    image_path: str,
    question: str,
    checkpoint_path: str,
    n_samples: int = 1,
    temperature: float = 0.6,
    max_new_tokens: int = 1024,
    device: Optional[str] = None,
) -> str:
    """
    Run inference using the Vision-R1 model.

    Args:
        image_path: Path to the input image
        question: Question about the image
        checkpoint_path: Path to model checkpoint
        n_samples: Number of samples for majority voting (1 = greedy)
        temperature: Sampling temperature
        max_new_tokens: Maximum tokens to generate
        device: Device to use (auto-detected if None)

    Returns:
        Model response string
    """
    # Device selection
    if device is None:
        device = get_device()
    else:
        device = torch.device(device)

    print(f"Using device: {device}")

    # 1. Load Base Model & Adapters
    print(f"Loading checkpoint from {checkpoint_path}...")
    peft_config = PeftConfig.from_pretrained(checkpoint_path)
    model, processor = load_model_and_processor(
        peft_config.base_model_name_or_path,
        use_lora=False,
        device_map="auto" if str(device) == "cuda" else None
    )

    model = PeftModel.from_pretrained(model, checkpoint_path)
    if str(device) != "cuda":  # device_map="auto" handles CUDA placement
        model = model.to(device)
    model.eval()

    # 2. Prepare Inputs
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

    # Apply template and generate inputs
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text += "<think>"  # Prime for reasoning

    image = Image.open(image_path).convert("RGB")
    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt",
    ).to(device)

    # 3. Generate (with optional Best-of-N)
    all_outputs = []
    print(f"Generating {n_samples} sample(s)...")

    for i in range(n_samples):
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if n_samples > 1 else 0.0,
                do_sample=n_samples > 1,
                pad_token_id=processor.tokenizer.pad_token_id,
            )

        # 4. Decode
        generated_ids_trimmed = generated_ids[:, inputs.input_ids.shape[1]:]
        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        full_output = "<think>" + output_text
        all_outputs.append(full_output)

        if n_samples > 1:
            answer = extract_boxed_content(full_output)
            print(f"  Sample {i+1}: {answer if answer else '[no answer found]'}")

    # 5. Apply majority voting if multiple samples
    if n_samples > 1:
        answers = [extract_boxed_content(out) for out in all_outputs]
        answers = [a for a in answers if a is not None]
        if answers:
            voted_answer = majority_vote(answers)
            print(f"\nMajority Vote Answer: {voted_answer}")

    # Return the first (or best) output
    return all_outputs[0]


def main():
    parser = argparse.ArgumentParser(description="Vision-R1 Inference")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--question", required=True, help="Question about the image")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--n_samples", type=int, default=1,
                        help="Number of samples for majority voting")
    parser.add_argument("--temperature", type=float, default=0.6,
                        help="Sampling temperature")
    parser.add_argument("--max_tokens", type=int, default=1024,
                        help="Maximum tokens to generate")
    parser.add_argument("--device", type=str, default=None,
                        help="Device to use (cuda, mps, cpu)")
    args = parser.parse_args()

    output = inference(
        args.image,
        args.question,
        args.checkpoint,
        n_samples=args.n_samples,
        temperature=args.temperature,
        max_new_tokens=args.max_tokens,
        device=args.device,
    )

    print("\n" + "=" * 60)
    print("VISION-R1 OUTPUT")
    print("=" * 60)
    print(output)
    print("=" * 60)

    # Extract and highlight the answer
    answer = extract_boxed_content(output)
    if answer:
        print(f"\nFinal Answer: {answer}")


if __name__ == "__main__":
    main()