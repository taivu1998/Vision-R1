import logging
import re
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
        idx = text.find("\\boxed{", i)
        if idx == -1:
            break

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


def extract_answer_content(text: str) -> Optional[str]:
    """Extract the final answer from boxed content or explicit answer tags."""
    prediction = extract_boxed_content(text)
    if prediction is not None:
        return prediction.strip()

    answer_match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if answer_match:
        return answer_match.group(1).strip()

    return None


def normalize_answer(answer: Optional[str]) -> Optional[str]:
    """Normalize answers for string-based comparison."""
    if answer is None:
        return None
    normalized = re.sub(r"\s+", " ", str(answer)).strip().lower()
    return normalized or None


def answers_match(prediction: Optional[str], ground_truth: Optional[str]) -> bool:
    """Compare answers using symbolic, numeric, then normalized string matching."""
    if prediction is None or ground_truth is None:
        return False

    prediction_text = str(prediction).strip()
    ground_truth_text = str(ground_truth).strip()

    if verify is not None:
        try:
            return bool(verify(prediction_text, ground_truth_text))
        except Exception:
            pass

    prediction_clean = normalize_answer(prediction_text)
    ground_truth_clean = normalize_answer(ground_truth_text)
    if prediction_clean is None or ground_truth_clean is None:
        return False

    try:
        pred_num = float(prediction_clean.replace(",", ""))
        gt_num = float(ground_truth_clean.replace(",", ""))
        return abs(pred_num - gt_num) < 1e-6
    except (TypeError, ValueError):
        return prediction_clean == ground_truth_clean


class VisionRewards:
    """Encapsulates reward functions for GRPO training."""

    @staticmethod
    def format_reward(completions: List[str], **kwargs) -> List[float]:
        rewards = []
        for content in completions:
            score = 0.0

            has_think_open = "<think>" in content
            has_think_close = "</think>" in content
            if has_think_open and has_think_close:
                score += 0.3

            has_boxed = "\\boxed{" in content
            has_answer_tags = "<answer>" in content and "</answer>" in content
            if has_boxed or has_answer_tags:
                score += 0.3

            has_visual_parse = (
                "<visual_parse>" in content and "</visual_parse>" in content
            )
            if has_visual_parse:
                score += 0.2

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
        rewards = []
        coord_pattern = r"\[(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\]"

        for content in completions:
            matches = re.findall(coord_pattern, content)
            if not matches:
                rewards.append(0.0)
                continue

            valid_coords = 0
            for match in matches:
                try:
                    x1, y1, x2, y2 = map(int, match)
                    if (
                        0 <= x1 <= 1000
                        and 0 <= y1 <= 1000
                        and 0 <= x2 <= 1000
                        and 0 <= y2 <= 1000
                        and x1 < x2
                        and y1 < y2
                    ):
                        valid_coords += 1
                except (TypeError, ValueError):
                    continue

            rewards.append(min(1.0, valid_coords * 0.2))
        return rewards

    @staticmethod
    def symbolic_verification_reward(completions: List[str], **kwargs) -> List[float]:
        if not SYMPY_AVAILABLE:
            return [0.0] * len(completions)

        rewards = []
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
                    lhs_clean = lhs.strip().replace("^", "**")
                    rhs_clean = rhs.strip().replace("^", "**")
                    parse_expr(lhs_clean)
                    parse_expr(rhs_clean)
                    valid_equations += 1
                except Exception:
                    continue

            rewards.append(min(1.0, valid_equations * 0.25))
        return rewards

    @staticmethod
    def correctness_reward(
        prompts: List[str], completions: List[str], answer: List[str], **kwargs
    ) -> List[float]:
        rewards = []
        for content, ground_truth in zip(completions, answer):
            prediction = extract_answer_content(content)
            rewards.append(1.0 if answers_match(prediction, ground_truth) else 0.0)
        return rewards

    @staticmethod
    def length_penalty_reward(
        completions: List[str], max_length: int = 2048, **kwargs
    ) -> List[float]:
        rewards = []
        for content in completions:
            length = len(content)
            if length <= max_length:
                rewards.append(0.0)
            else:
                excess_ratio = (length - max_length) / max_length
                rewards.append(-min(0.5, excess_ratio * 0.1))
        return rewards

    @classmethod
    def get_all_reward_funcs(cls) -> List:
        """Return all core reward functions for GRPO training."""
        return [
            cls.format_reward,
            cls.grounding_reward,
            cls.symbolic_verification_reward,
            cls.correctness_reward,
        ]

    @classmethod
    def get_weighted_reward_funcs(cls, weights: dict = None) -> List[tuple]:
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
    """Create a wrapper that applies a weight to a reward function."""

    def weighted_reward(*args, **kwargs):
        rewards = reward_func(*args, **kwargs) if args else reward_func(**kwargs)
        return [reward * weight for reward in rewards]

    weighted_reward.__name__ = f"{reward_func.__name__}_weighted"
    weighted_reward.__doc__ = (
        f"Weighted version of {reward_func.__name__} (weight={weight})"
    )
    return weighted_reward
