import logging
from typing import Optional, Sequence, Tuple

from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_FALLBACK_SIZE: Tuple[int, int] = (224, 224)


def create_placeholder_image(
    size: Tuple[int, int] = DEFAULT_FALLBACK_SIZE,
    color: str = "black",
) -> Image.Image:
    """Create a placeholder image for blind baselines or missing assets."""
    return Image.new("RGB", size, color=color)


def load_image(
    image_path: Optional[str],
    *,
    use_blind_baseline: bool = False,
    fallback_size: Tuple[int, int] = DEFAULT_FALLBACK_SIZE,
    strict: bool = False,
) -> Image.Image:
    """Load an image or fall back to a placeholder image."""
    if use_blind_baseline:
        return create_placeholder_image(fallback_size)

    if not image_path:
        if strict:
            raise ValueError("Image path is required when strict=True.")
        logger.warning("Missing image path. Falling back to a placeholder image.")
        return create_placeholder_image(fallback_size)

    try:
        return Image.open(image_path).convert("RGB")
    except Exception as exc:  # pragma: no cover - pillow raises many subclasses
        if strict:
            raise
        logger.warning(
            "Could not load image %s (%s). Falling back to a placeholder image.",
            image_path,
            exc,
        )
        return create_placeholder_image(fallback_size)


def build_processor_inputs(processor, texts: Sequence[str], images: Sequence[Image.Image], device=None):
    """Tokenize multimodal inputs and optionally move them to a device."""
    inputs = processor(text=list(texts), images=list(images), padding=True, return_tensors="pt")
    if device is not None:
        inputs = inputs.to(device)
    return inputs


def decode_generated_tokens(processor, generated_ids, prompt_length: int):
    """Trim prompt tokens and decode the generated continuation."""
    generated_ids_trimmed = generated_ids[:, prompt_length:]
    return processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
