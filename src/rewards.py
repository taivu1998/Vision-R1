import re
import logging
from typing import List, Optional

# Graceful fallback if math_verify is not installed
try:
    from math_verify import verify, parse
except ImportError:
    verify = None
    parse = None

# Graceful fallback if sympy is not installed
try:
    import sympy
    from sympy.parsing.sympy_parser import parse_expr

    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False

logger = logging.getLogger(__name__)


def extract_boxed_content(text: str) -> Optional[str]:
    """
    Extract content from \\boxed{} handling nested braces correctly.
    Returns the content of the last \\boxed{} found.
    """
    results = []
    i = 0
    while i < len(text):
        # Find \boxed{
        idx = text.find("\\boxed{", i)
        if idx == -1:
            break

        # Start after \boxed{
        start = idx + 7
        depth = 1
        j = start

        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1

        if depth == 0:
            results.append(text[start : j - 1])
        i = j

    return results[-1] if results else None


class VisionRewards:
    """Encapsulates reward functions for GRPO training."""

    @staticmethod
    def format_reward(completions: List[str], **kwargs) -> List[float]:
        """
        Reward for following the structured reasoning format.
        - <think>...</think> tags: +0.3
        - <answer>...</answer> or \\boxed{}: +0.3
        - <visual_parse>...</visual_parse> tags: +0.2
        - Proper closing of all tags: +0.2
        """
        rewards = []
        for content in completions:
            score = 0.0

            # Check for think tags
            has_think_open = "<think>" in content
            has_think_close = "</think>" in content
            if has_think_open and has_think_close:
                score += 0.3

            # Check for answer format (boxed or answer tags)
            has_boxed = "\\boxed{" in content
            has_answer_tags = "<answer>" in content and "</answer>" in content
            if has_boxed or has_answer_tags:
                score += 0.3

            # Check for visual_parse tags (encourages explicit visual grounding)
            has_visual_parse = (
                "<visual_parse>" in content and "</visual_parse>" in content
            )
            if has_visual_parse:
                score += 0.2

            # Check for proper tag closure (no unclosed tags)
            tags_balanced = (
                content.count("<think>") == content.count("</think>")
                and content.count("<answer>") == content.count("</answer>")
                and content.count("<visual_parse>") == content.count("</visual_parse>")
            )
            if tags_balanced and (
                has_think_open or has_answer_tags or has_visual_parse
            ):
                score += 0.2

            rewards.append(score)
        return rewards

    @staticmethod
    def grounding_reward(completions: List[str], **kwargs) -> List[float]:
        """
        Reward for outputting valid visual coordinates/bounding boxes.
        Checks if model outputs coordinates in [x1, y1, x2, y2] format
        and validates they are within reasonable image bounds (0-1000).
        """
        rewards = []
        # Pattern to match coordinate arrays like [123, 456, 789, 234]
        coord_pattern = r"\[(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\]"

        for content in completions:
            matches = re.findall(coord_pattern, content)
            if not matches:
                rewards.append(0.0)
                continue

            valid_coords = 0
            total_coords = len(matches)

            for match in matches:
                try:
                    x1, y1, x2, y2 = map(int, match)
                    # Check bounds (normalized to 0-1000 range)
                    if (
                        0 <= x1 <= 1000
                        and 0 <= y1 <= 1000
                        and 0 <= x2 <= 1000
                        and 0 <= y2 <= 1000
                        and x1 < x2
                        and y1 < y2
                    ):  # Valid box dimensions
                        valid_coords += 1
                except (ValueError, TypeError):
                    continue

            # Reward proportional to valid coordinates found
            reward = min(1.0, valid_coords * 0.2)  # Cap at 1.0
            rewards.append(reward)

        return rewards

    @staticmethod
    def symbolic_verification_reward(completions: List[str], **kwargs) -> List[float]:
        """
        Reward for mathematically valid equations using sympy.
        Extracts equations and verifies they are syntactically valid.
        """
        if not SYMPY_AVAILABLE:
            return [0.0] * len(completions)

        rewards = []
        # Pattern to match equations (e.g., a^2 + b^2 = c^2, x = 45)
        equation_pattern = (
            r"([a-zA-Z0-9\^\+\-\*\/\(\)\s]+)\s*=\s*([a-zA-Z0-9\^\+\-\*\/\(\)\s]+)"
        )

        for content in completions:
            matches = re.findall(equation_pattern, content)
            if not matches:
                rewards.append(0.0)
                continue

            valid_equations = 0
            for lhs, rhs in matches:
                try:
                    # Convert ^ to ** for Python/sympy
                    lhs_clean = lhs.strip().replace("^", "**")
                    rhs_clean = rhs.strip().replace("^", "**")

                    # Try to parse both sides
                    parse_expr(lhs_clean)
                    parse_expr(rhs_clean)
                    valid_equations += 1
                except Exception:
                    continue

            # Reward based on valid equations (capped)
            reward = min(1.0, valid_equations * 0.25)
            rewards.append(reward)

        return rewards

    @staticmethod
    def correctness_reward(
        prompts: List[str], completions: List[str], answer: List[str], **kwargs
    ) -> List[float]:
        """Reward for correct mathematical answer using symbolic verification."""
        rewards = []

        for content, ground_truth in zip(completions, answer):
            # Extract answer from boxed content (handles nested braces)
            prediction = extract_boxed_content(content)

            # Also try to extract from <answer> tags
            if prediction is None:
                answer_match = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
                if answer_match:
                    prediction = answer_match.group(1).strip()

            if prediction is None:
                rewards.append(0.0)
                continue

            # Try symbolic verification first
            if verify is not None:
                try:
                    is_correct = verify(prediction, ground_truth)
                    rewards.append(1.0 if is_correct else 0.0)
                    continue
                except Exception:
                    pass

            # Fallback to string matching
            prediction_clean = prediction.strip().lower()
            ground_truth_clean = str(ground_truth).strip().lower()

            # Try numeric comparison
            try:
                pred_num = float(prediction_clean)
                gt_num = float(ground_truth_clean)
                is_correct = abs(pred_num - gt_num) < 1e-6
            except (ValueError, TypeError):
                # String comparison
                is_correct = prediction_clean == ground_truth_clean

            rewards.append(1.0 if is_correct else 0.0)

        return rewards

    @staticmethod
    def length_penalty_reward(
        completions: List[str], max_length: int = 2048, **kwargs
    ) -> List[float]:
        """
        Soft penalty for excessively long responses to prevent rambling.
        """
        rewards = []
        for content in completions:
            length = len(content)
            if length <= max_length:
                rewards.append(0.0)  # No penalty
            else:
                # Gradual penalty for exceeding max length
                excess_ratio = (length - max_length) / max_length
                penalty = -min(0.5, excess_ratio * 0.1)
                rewards.append(penalty)
        return rewards

    @classmethod
    def get_all_reward_funcs(cls) -> List:
        """Returns all reward functions for GRPO training."""
        return [
            cls.format_reward,
            cls.grounding_reward,
            cls.correctness_reward,
        ]

    @classmethod
    def get_weighted_reward_funcs(cls, weights: dict = None) -> List[tuple]:
        """Returns reward functions with their weights.

        Args:
            weights: Optional dict with keys 'format', 'grounding', 'symbolic', 'correctness'
                    If None, uses default weights.
        """
        default_weights = {
            "format": 0.1,
            "grounding": 0.2,
            "symbolic": 0.2,
            "correctness": 0.5,
        }
        if weights:
            default_weights.update(weights)

        return [
            (cls.format_reward, default_weights.get("format", 0.1)),
            (cls.grounding_reward, default_weights.get("grounding", 0.2)),
            (cls.symbolic_verification_reward, default_weights.get("symbolic", 0.2)),
            (cls.correctness_reward, default_weights.get("correctness", 0.5)),
        ]


def create_weighted_reward_wrapper(reward_func, weight: float):
    """Create a wrapper that applies a weight to a reward function.

    Args:
        reward_func: The reward function to wrap
        weight: The weight to apply (0.0 to 1.0)

    Returns:
        A wrapped function that multiplies the reward by the weight
    """
    import inspect

    # Check if the reward function accepts specific arguments
    sig = inspect.signature(reward_func)
    param_names = list(sig.parameters.keys())

    def weighted_reward(*args, **kwargs):
        # Call original function with appropriate arguments
        if args:
            rewards = reward_func(*args, **kwargs)
        else:
            rewards = reward_func(**kwargs)
        return [r * weight for r in rewards]

    # Preserve function metadata
    weighted_reward.__name__ = f"{reward_func.__name__}_weighted"
    weighted_reward.__doc__ = (
        f"Weighted version of {reward_func.__name__} (weight={weight})"
    )

    return weighted_reward
