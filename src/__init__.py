"""Vision-R1: Visual System 2 Reasoning via GRPO."""

from .config_parser import ConfigParser
from .dataset import (
    VisualReasoningDataset,
    BlindBaselineDataset,
    qwen_grpo_collator,
    qwen_sft_collator,
)
from .model import load_model_and_processor
from .rewards import VisionRewards, extract_boxed_content
from .utils import (
    seed_everything,
    get_device,
    setup_logger,
    count_parameters,
    majority_vote,
    compute_pass_at_k,
    Timer,
    save_json,
    load_json,
    get_timestamp,
)

__version__ = "0.1.0"
__all__ = [
    "ConfigParser",
    "VisualReasoningDataset",
    "BlindBaselineDataset",
    "qwen_grpo_collator",
    "qwen_sft_collator",
    "load_model_and_processor",
    "VisionRewards",
    "extract_boxed_content",
    "seed_everything",
    "get_device",
    "setup_logger",
    "count_parameters",
    "majority_vote",
    "compute_pass_at_k",
    "Timer",
    "save_json",
    "load_json",
    "get_timestamp",
]
