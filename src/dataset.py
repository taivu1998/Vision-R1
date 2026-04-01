import json
import os
from typing import Any, Dict, List, Optional

from torch.utils.data import Dataset

from src.generation import load_image
from src.prompting import SYSTEM_PROMPT, build_prompt_text


class VisualReasoningDataset(Dataset):
    """
    Dataset class for Visual Chain-of-Thought reasoning.

    Supports:
    - SFT mode: returns prompt + completion pairs
    - GRPO mode: returns prompts for generation
    - Blind baseline: allows image replacement with black squares
    """

    SYSTEM_PROMPT = SYSTEM_PROMPT

    def __init__(
        self,
        data_path: str,
        processor,
        mode: str = "sft",
        use_blind_baseline: bool = False,
        system_prompt: Optional[str] = None,
        max_samples: Optional[int] = None,
    ):
        self.data = []
        self.processor = processor
        self.mode = mode
        self.use_blind_baseline = use_blind_baseline
        self.system_prompt = system_prompt or self.SYSTEM_PROMPT
        self.root_dir = os.path.dirname(os.path.abspath(data_path))

        with open(data_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_samples is not None and i >= max_samples:
                    break
                if line.strip():
                    self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx) -> Dict[str, Any]:
        item = self.data[idx]
        question = item.get("question")
        if not question or not str(question).strip():
            raise KeyError(f"Dataset item {idx} is missing a non-empty 'question' field.")

        image_field = item.get("image", item.get("image_path"))
        if not image_field:
            raise KeyError(
                f"Dataset item {idx} is missing an 'image' or 'image_path' field."
            )

        if os.path.isabs(image_field):
            image_path = image_field
        else:
            image_path = os.path.join(self.root_dir, image_field)

        prompt_text = build_prompt_text(
            self.processor,
            question,
            image_reference=image_path,
            system_prompt=self.system_prompt,
        )

        result = {
            "prompt": prompt_text,
            "image": image_field,
            "image_path": image_path,
            "answer": item.get("answer", ""),
            "question": question,
            "idx": idx,
        }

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
    """Collator for GRPO training."""
    prompts = [x["prompt"] for x in batch]
    image_paths = [x["image_path"] for x in batch]
    answers = [x["answer"] for x in batch]

    images = [
        load_image(path, use_blind_baseline=use_blind_baseline) for path in image_paths
    ]
    inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt")

    result = {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
        "prompts": prompts,
        "answer": answers,
    }
    if "pixel_values" in inputs:
        result["pixel_values"] = inputs["pixel_values"]
    if "image_grid_thw" in inputs:
        result["image_grid_thw"] = inputs["image_grid_thw"]
    return result


def qwen_sft_collator(batch: List[Dict], processor):
    """Collator for SFT training with masked padding labels."""
    prompts = [x["prompt"] for x in batch]
    completions = [x.get("completion", "") for x in batch]
    image_paths = [x["image_path"] for x in batch]

    full_texts = [p + c for p, c in zip(prompts, completions)]
    images = [load_image(path) for path in image_paths]

    inputs = processor(text=full_texts, images=images, padding=True, return_tensors="pt")
    labels = inputs["input_ids"].clone()
    if "attention_mask" in inputs:
        labels[inputs["attention_mask"] == 0] = -100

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
