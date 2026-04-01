"""Vision-R1: Visual System 2 Reasoning via GRPO."""

from importlib import import_module
from typing import Any, Dict, Tuple

__version__ = "0.1.0"

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "ConfigParser": ("src.config_parser", "ConfigParser"),
    "VisualReasoningDataset": ("src.dataset", "VisualReasoningDataset"),
    "BlindBaselineDataset": ("src.dataset", "BlindBaselineDataset"),
    "qwen_grpo_collator": ("src.dataset", "qwen_grpo_collator"),
    "qwen_sft_collator": ("src.dataset", "qwen_sft_collator"),
    "load_model_and_processor": ("src.model", "load_model_and_processor"),
    "load_peft_checkpoint": ("src.model", "load_peft_checkpoint"),
    "VisionRewards": ("src.rewards", "VisionRewards"),
    "extract_boxed_content": ("src.rewards", "extract_boxed_content"),
    "extract_answer_content": ("src.rewards", "extract_answer_content"),
    "normalize_answer": ("src.rewards", "normalize_answer"),
    "answers_match": ("src.rewards", "answers_match"),
    "SYSTEM_PROMPT": ("src.prompting", "SYSTEM_PROMPT"),
    "build_messages": ("src.prompting", "build_messages"),
    "build_prompt_text": ("src.prompting", "build_prompt_text"),
    "create_placeholder_image": ("src.generation", "create_placeholder_image"),
    "load_image": ("src.generation", "load_image"),
    "seed_everything": ("src.utils", "seed_everything"),
    "get_device": ("src.utils", "get_device"),
    "setup_logger": ("src.utils", "setup_logger"),
    "count_parameters": ("src.utils", "count_parameters"),
    "majority_vote": ("src.utils", "majority_vote"),
    "compute_pass_at_k": ("src.utils", "compute_pass_at_k"),
    "Timer": ("src.utils", "Timer"),
    "save_json": ("src.utils", "save_json"),
    "load_json": ("src.utils", "load_json"),
    "get_timestamp": ("src.utils", "get_timestamp"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module 'src' has no attribute {name!r}")

    module_name, attr_name = _LAZY_EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(list(globals().keys()) + __all__)
