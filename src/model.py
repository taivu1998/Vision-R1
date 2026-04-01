import logging
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)


def resolve_device(device=None) -> torch.device:
    """Resolve a device string or object into a torch.device."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_torch_dtype(device: torch.device) -> torch.dtype:
    """Choose a dtype that fits the available hardware."""
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def load_model_and_processor(
    model_name: str,
    use_lora: bool = True,
    lora_config: Optional[Dict[str, Any]] = None,
    device_map: Optional[str] = "auto",
    device=None,
):
    """
    Load a Qwen2.5-VL model and processor with optional LoRA adapters.

    Args:
        model_name: HuggingFace model ID.
        use_lora: Whether to apply LoRA adapters.
        lora_config: LoRA configuration dictionary.
        device_map: Device placement strategy.
        device: Optional target device.

    Returns:
        Tuple[PreTrainedModel, AutoProcessor]
    """
    from transformers import AutoProcessor

    resolved_device = resolve_device(device)
    if resolved_device.type != "cuda" and device_map == "auto":
        device_map = None

    processor = AutoProcessor.from_pretrained(
        model_name,
        min_pixels=256 * 28 * 28,
        max_pixels=1280 * 28 * 28,
    )

    model = _load_model_with_attention_fallback(
        model_name,
        device_map=device_map,
        torch_dtype=resolve_torch_dtype(resolved_device),
    )

    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        if lora_config:
            lora_r = lora_config.get("lora_r", lora_config.get("r", 64))
        else:
            lora_r = 64
        lora_alpha = lora_config.get("lora_alpha", 128) if lora_config else 128
        lora_dropout = lora_config.get("lora_dropout", 0.05) if lora_config else 0.05
        target_modules = (
            lora_config.get("target_modules", None) if lora_config else None
        )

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

        logger.info(
            "Applying LoRA adapters with r=%s, alpha=%s, dropout=%s",
            lora_r,
            lora_alpha,
            lora_dropout,
        )
        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
            lora_dropout=lora_dropout,
            bias="none",
            modules_to_save=["embed_tokens", "lm_head"],
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    return model, processor


def load_peft_checkpoint(checkpoint_path: str, device=None):
    """Load a PEFT checkpoint together with its base model and processor."""
    from peft import PeftConfig, PeftModel

    resolved_device = resolve_device(device)
    peft_config = PeftConfig.from_pretrained(checkpoint_path)
    model, processor = load_model_and_processor(
        peft_config.base_model_name_or_path,
        use_lora=False,
        device_map="auto" if resolved_device.type == "cuda" else None,
        device=resolved_device,
    )

    model = PeftModel.from_pretrained(model, checkpoint_path)
    if resolved_device.type != "cuda":
        model = model.to(resolved_device)
    model.eval()
    return model, processor, resolved_device


def _load_model_with_attention_fallback(
    model_name: str,
    device_map: Optional[str],
    torch_dtype: torch.dtype,
):
    """
    Load the model with automatic fallback for attention implementation.

    Attempts: flash_attention_2 -> sdpa -> eager
    """
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration
    except ImportError as exc:
        raise ImportError(
            "Qwen2.5-VL model support is unavailable. Install a compatible "
            "version of transformers that includes "
            "Qwen2_5_VLForConditionalGeneration."
        ) from exc

    attention_impls = ["flash_attention_2", "sdpa", "eager"]
    for attn_impl in attention_impls:
        try:
            logger.info(
                "Attempting to load model with attention=%s and dtype=%s",
                attn_impl,
                torch_dtype,
            )
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch_dtype,
                attn_implementation=attn_impl,
                device_map=device_map,
            )
            logger.info("Successfully loaded model with %s", attn_impl)
            return model
        except (ImportError, RuntimeError, ValueError) as exc:
            logger.warning("Failed to load with %s: %s", attn_impl, exc)
            continue

    raise RuntimeError(
        "Failed to load model with any attention implementation. "
        "Please check your installation."
    )
