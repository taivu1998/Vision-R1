import json
import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from typing import List, Dict, Any, Optional, Callable


class VisualReasoningDataset(Dataset):
    """
    Dataset class for Visual Chain-of-Thought reasoning.
    Handles image path resolution and formatting for Qwen2.5-VL.

    Supports:
    - SFT mode: Returns prompt + completion pairs
    - GRPO mode: Returns prompts for generation
    - Blind baseline: Option to replace images with black squares
    """

    SYSTEM_PROMPT = """You are a visual reasoning assistant. When solving problems:
1. First, parse the visual information in <visual_parse> tags
2. Think through the problem step-by-step in <think> tags
3. Provide your final answer in \\boxed{} or <answer> tags

Be precise and show your reasoning clearly."""

    def __init__(
        self,
        data_path: str,
        processor,
        mode: str = "sft",
        use_blind_baseline: bool = False,
        system_prompt: Optional[str] = None,
        max_samples: Optional[int] = None,
    ):
        """
        Args:
            data_path: Path to JSONL file with training data
            processor: Qwen processor for tokenization
            mode: "sft" for supervised fine-tuning, "grpo" for RL
            use_blind_baseline: If True, replace all images with black squares
            system_prompt: Custom system prompt (uses default if None)
            max_samples: Limit number of samples (for debugging)
        """
        self.data = []
        self.processor = processor
        self.mode = mode
        self.use_blind_baseline = use_blind_baseline
        self.system_prompt = system_prompt or self.SYSTEM_PROMPT
        self.root_dir = os.path.dirname(os.path.abspath(data_path))

        with open(data_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                if line.strip():
                    self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def _load_image(self, image_path: str) -> Image.Image:
        """Load image, optionally replacing with black square for blind baseline."""
        if self.use_blind_baseline:
            # Create black square image (224x224 is common VLM input size)
            return Image.new("RGB", (224, 224), color="black")

        try:
            return Image.open(image_path).convert("RGB")
        except Exception as e:
            # Fallback to black image if loading fails
            print(f"Warning: Could not load image {image_path}: {e}")
            return Image.new("RGB", (224, 224), color="black")

    def __getitem__(self, idx) -> Dict[str, Any]:
        item = self.data[idx]

        # Resolve image path
        image_field = item.get("image", item.get("image_path", ""))
        if os.path.isabs(image_field):
            image_path = image_field
        else:
            image_path = os.path.join(self.root_dir, image_field)

        # Build conversation messages
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": item["question"]},
                ],
            },
        ]

        # Format prompt using chat template
        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        result = {
            "prompt": prompt_text,
            "image_path": image_path,
            "answer": item.get("answer", ""),
            "question": item["question"],
            "idx": idx,
        }

        # For SFT mode, include the target completion if available
        if self.mode == "sft" and "completion" in item:
            result["completion"] = item["completion"]
        elif self.mode == "sft" and "solution" in item:
            result["completion"] = item["solution"]

        return result


class BlindBaselineDataset(VisualReasoningDataset):
    """Dataset that replaces all images with black squares for ablation study."""

    def __init__(self, data_path: str, processor, **kwargs):
        super().__init__(data_path, processor, use_blind_baseline=True, **kwargs)


def qwen_grpo_collator(batch: List[Dict], processor, use_blind_baseline: bool = False):
    """
    Custom collator to handle Qwen2.5-VL specific inputs.

    Args:
        batch: List of dataset items
        processor: Qwen processor
        use_blind_baseline: If True, replace images with black squares

    Returns:
        Dictionary compatible with GRPOTrainer
    """
    prompts = [x["prompt"] for x in batch]
    image_paths = [x["image_path"] for x in batch]
    answers = [x["answer"] for x in batch]

    # Load images as PIL Images
    images = []
    for path in image_paths:
        if use_blind_baseline:
            img = Image.new("RGB", (224, 224), color="black")
        else:
            try:
                img = Image.open(path).convert("RGB")
            except Exception:
                img = Image.new("RGB", (224, 224), color="black")
        images.append(img)

    # Process inputs using Qwen processor
    inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt")

    # Build return dictionary
    result = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "prompts": prompts,
        "answer": answers,
    }

    # Add vision-specific fields if present
    if "pixel_values" in inputs:
        result["pixel_values"] = inputs["pixel_values"]
    if "image_grid_thw" in inputs:
        result["image_grid_thw"] = inputs["image_grid_thw"]

    return result


def qwen_sft_collator(batch: List[Dict], processor):
    """
    Collator for SFT training with full prompt + completion sequences.

    Note: For VLMs, we use a simplified approach where labels = input_ids.
    The model learns to predict all tokens (including image tokens), which is
    the standard approach for Qwen2.5-VL fine-tuning.
    """
    prompts = [x["prompt"] for x in batch]
    completions = [x.get("completion", "") for x in batch]
    image_paths = [x["image_path"] for x in batch]

    # Combine prompt and completion for SFT
    full_texts = [p + c for p, c in zip(prompts, completions)]

    # Load images
    images = []
    for path in image_paths:
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), color="black")
        images.append(img)

    # Process with Qwen processor
    inputs = processor(
        text=full_texts, images=images, padding=True, return_tensors="pt"
    )

    # For VLMs, we use input_ids as labels directly.
    # The model learns to predict all tokens including image tokens.
    # This is more robust than trying to calculate prompt boundaries
    # which is error-prone due to image token placeholder complexity.
    labels = inputs["input_ids"].clone()

    result = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "labels": labels,
    }

    if "pixel_values" in inputs:
        result["pixel_values"] = inputs["pixel_values"]
    if "image_grid_thw" in inputs:
        result["image_grid_thw"] = inputs["image_grid_thw"]

    return result
