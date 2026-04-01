import importlib
import json
import sys

import torch
from PIL import Image

from src.dataset import VisualReasoningDataset, qwen_sft_collator
from src.prompting import SYSTEM_PROMPT, build_messages, build_prompt_text


class DummyProcessor:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        question = messages[-1]["content"][-1]["text"]
        return f"PROMPT::{question}::GEN={add_generation_prompt}"

    def __call__(self, text, images, padding=True, return_tensors="pt"):
        tokenized = []
        for idx, sample in enumerate(text):
            token_count = max(1, len(sample.split()))
            tokenized.append([idx + 1] * token_count)

        max_len = max(len(tokens) for tokens in tokenized)
        input_ids = torch.zeros((len(tokenized), max_len), dtype=torch.long)
        attention_mask = torch.zeros((len(tokenized), max_len), dtype=torch.long)

        for row_idx, tokens in enumerate(tokenized):
            input_ids[row_idx, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
            attention_mask[row_idx, : len(tokens)] = 1

        return {"input_ids": input_ids, "attention_mask": attention_mask}


def test_build_messages_uses_canonical_system_prompt():
    messages = build_messages("What is x?", image_reference="image.png")
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["content"][0]["image"] == "image.png"


def test_build_prompt_text_can_prime_thinking():
    prompt_text = build_prompt_text(
        DummyProcessor(),
        "Find the value of x.",
        image_reference="image.png",
        prime_thinking=True,
    )
    assert prompt_text.endswith("<think>")


def test_dataset_resolves_relative_image_paths_and_completion(tmp_path):
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (10, 10), color="white").save(image_path)

    dataset_path = tmp_path / "data.jsonl"
    row = {
        "image": "sample.png",
        "question": "Find x.",
        "answer": "42",
        "solution": "\\boxed{42}",
    }
    dataset_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    dataset = VisualReasoningDataset(
        data_path=str(dataset_path),
        processor=DummyProcessor(),
        mode="sft",
    )

    item = dataset[0]
    assert item["image_path"] == str(image_path)
    assert item["completion"] == "\\boxed{42}"
    assert item["image"] == "sample.png"


def test_sft_collator_masks_padding_tokens(tmp_path):
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (10, 10), color="white").save(image_path)

    batch = [
        {
            "prompt": "one two three ",
            "completion": "four five",
            "image_path": str(image_path),
        },
        {
            "prompt": "short",
            "completion": "",
            "image_path": str(image_path),
        },
    ]

    result = qwen_sft_collator(batch, DummyProcessor())
    assert torch.equal(result["attention_mask"][0], torch.tensor([1, 1, 1, 1, 1]))
    assert torch.equal(result["attention_mask"][1], torch.tensor([1, 0, 0, 0, 0]))
    assert result["labels"][1, 1:].tolist() == [-100, -100, -100, -100]


def test_importing_src_does_not_eagerly_import_model(monkeypatch):
    for module_name in ["src", "src.model"]:
        sys.modules.pop(module_name, None)

    src_module = importlib.import_module("src")
    assert "src.model" not in sys.modules

    _ = src_module.ConfigParser
    assert "src.model" not in sys.modules
