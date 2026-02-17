import logging
import torch
from typing import Optional, Dict, Any
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model, TaskType

logger = logging.getLogger(__name__)


def load_model_and_processor(
    model_name: str,
    use_lora: bool = True,
    lora_config: Optional[Dict[str, Any]] = None,
    device_map: str = "auto",
):
    """
    Loads Qwen2.5-VL model and processor with optional LoRA adapters.
    Optimized for A100 (BFloat16) with fallback for other GPUs.

    Args:
        model_name (str): HuggingFace model ID.
        use_lora (bool): Whether to apply LoRA adapters.
        lora_config (dict): LoRA configuration dict with keys:
            - r: LoRA rank (default: 64)
            - lora_alpha: LoRA alpha (default: 128)
            - lora_dropout: Dropout probability (default: 0.05)
            - target_modules: List of module names to apply LoRA
        device_map (str): Device placement strategy.

    Returns:
        Tuple[PreTrainedModel, AutoProcessor]
    """
    # Load Processor
    # min_pixels/max_pixels dictate the NaViT resolution strategy
    processor = AutoProcessor.from_pretrained(
        model_name, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28
    )

    # Load Model with flash attention fallback
    model = _load_model_with_attention_fallback(model_name, device_map)

    if use_lora:
        # Use provided config or defaults
        lora_r = lora_config.get("r", 64) if lora_config else 64
        lora_alpha = lora_config.get("lora_alpha", 128) if lora_config else 128
        lora_dropout = lora_config.get("lora_dropout", 0.05) if lora_config else 0.05
        target_modules = (
            lora_config.get("target_modules", None) if lora_config else None
        )

        # Default target modules for Qwen2.5-VL
        if target_modules is None:
            target_modules = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]

        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
            lora_dropout=lora_dropout,
            bias="none",
            modules_to_save=[
                "embed_tokens",
                "lm_head",
            ],  # Critical for VLM fine-tuning stability
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    return model, processor


def _load_model_with_attention_fallback(model_name: str, device_map: str):
    """
    Load model with automatic fallback for attention implementation.

    Attempts: flash_attention_2 -> sdpa -> eager
    """
    attention_impls = ["flash_attention_2", "sdpa", "eager"]

    for attn_impl in attention_impls:
        try:
            logger.info(f"Attempting to load model with attention: {attn_impl}")
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_impl,
                device_map=device_map,
            )
            logger.info(f"Successfully loaded model with {attn_impl}")
            return model
        except (ValueError, ImportError) as e:
            logger.warning(f"Failed to load with {attn_impl}: {e}")
            continue

    # This should never happen if "eager" is in the list
    raise RuntimeError(
        "Failed to load model with any attention implementation. "
        "Please check your installation."
    )
