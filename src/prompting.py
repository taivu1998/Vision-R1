from typing import Any, Dict, List, Optional

SYSTEM_PROMPT = """You are a visual reasoning assistant. When solving problems:
1. First, parse the visual information in <visual_parse> tags
2. Think through the problem step-by-step in <think> tags
3. Provide your final answer in \\boxed{} or <answer> tags

Be precise and show your reasoning clearly."""


def build_messages(
    question: str,
    image_reference: Optional[str] = None,
    *,
    include_system: bool = True,
    system_prompt: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build the canonical multimodal chat messages for Vision-R1."""
    if not question or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    user_content: List[Dict[str, Any]] = []
    if image_reference is None:
        user_content.append({"type": "image"})
    else:
        user_content.append({"type": "image", "image": image_reference})
    user_content.append({"type": "text", "text": question})

    messages: List[Dict[str, Any]] = []
    if include_system:
        messages.append({"role": "system", "content": system_prompt or SYSTEM_PROMPT})
    messages.append({"role": "user", "content": user_content})
    return messages


def build_prompt_text(
    processor,
    question: str,
    image_reference: Optional[str] = None,
    *,
    include_system: bool = True,
    system_prompt: Optional[str] = None,
    add_generation_prompt: bool = True,
    prime_thinking: bool = False,
) -> str:
    """Apply the chat template and optionally prime generation with `<think>`."""
    prompt_text = processor.apply_chat_template(
        build_messages(
            question,
            image_reference=image_reference,
            include_system=include_system,
            system_prompt=system_prompt,
        ),
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    if prime_thinking:
        prompt_text += "<think>"
    return prompt_text
