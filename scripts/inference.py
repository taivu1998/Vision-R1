"""
Inference Script for Vision-R1.
"""

import argparse
import os
import sys
from typing import Optional

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.generation import build_processor_inputs, decode_generated_tokens, load_image
from src.model import load_peft_checkpoint
from src.prompting import build_prompt_text
from src.rewards import extract_answer_content, normalize_answer
from src.utils import get_device, majority_vote


def _select_majority_voted_output(outputs):
    answers = [extract_answer_content(output) for output in outputs]
    valid_answers = [answer for answer in answers if answer is not None]
    if not valid_answers:
        return outputs[0], None

    voted_answer = majority_vote(valid_answers)
    voted_answer_normalized = normalize_answer(voted_answer)
    for output, answer in zip(outputs, answers):
        if normalize_answer(answer) == voted_answer_normalized:
            return output, voted_answer
    return outputs[0], voted_answer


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

    Returns:
        The selected model response string.
    """
    resolved_device = get_device() if device is None else torch.device(device)
    print(f"Using device: {resolved_device}")

    print(f"Loading checkpoint from {checkpoint_path}...")
    model, processor, resolved_device = load_peft_checkpoint(
        checkpoint_path, device=resolved_device
    )

    prompt_text = build_prompt_text(
        processor,
        question,
        image_reference=image_path,
        prime_thinking=True,
    )
    image = load_image(image_path, strict=True)
    inputs = build_processor_inputs(
        processor,
        texts=[prompt_text],
        images=[image],
        device=resolved_device,
    )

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

        output_text = decode_generated_tokens(
            processor, generated_ids, inputs.input_ids.shape[1]
        )[0]
        full_output = "<think>" + output_text
        all_outputs.append(full_output)

        if n_samples > 1:
            answer = extract_answer_content(full_output)
            print(f"  Sample {i + 1}: {answer if answer else '[no answer found]'}")

    if n_samples > 1:
        selected_output, voted_answer = _select_majority_voted_output(all_outputs)
        if voted_answer is not None:
            print(f"\nMajority Vote Answer: {voted_answer}")
        return selected_output

    return all_outputs[0]


def main():
    parser = argparse.ArgumentParser(description="Vision-R1 Inference")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--question", required=True, help="Question about the image")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument(
        "--n_samples",
        type=int,
        default=1,
        help="Number of samples for majority voting",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.6, help="Sampling temperature"
    )
    parser.add_argument(
        "--max_tokens", type=int, default=1024, help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Device to use (cuda, mps, cpu)"
    )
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

    answer = extract_answer_content(output)
    if answer:
        print(f"\nFinal Answer: {answer}")


if __name__ == "__main__":
    main()
