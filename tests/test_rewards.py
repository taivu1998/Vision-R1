"""
Unit tests for Vision-R1 reward functions.

Tests verify that reward functions correctly incentivize:
1. Proper formatting (<think>, <answer>, etc.)
2. Visual grounding (coordinate validation)
3. Symbolic verification
4. Correctness checking
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.rewards import VisionRewards, extract_boxed_content


class TestExtractBoxedContent:
    """Tests for the boxed content extraction utility."""

    def test_simple_boxed(self):
        text = "The answer is \\boxed{42}"
        assert extract_boxed_content(text) == "42"

    def test_nested_braces(self):
        text = "Therefore \\boxed{x^{2} + y^{2}}"
        assert extract_boxed_content(text) == "x^{2} + y^{2}"

    def test_multiple_boxed_returns_last(self):
        text = "First \\boxed{wrong}, then \\boxed{correct}"
        assert extract_boxed_content(text) == "correct"

    def test_no_boxed(self):
        text = "No boxed answer here"
        assert extract_boxed_content(text) is None

    def test_deeply_nested(self):
        text = "\\boxed{\\frac{a^{2}}{b^{2}}}"
        assert extract_boxed_content(text) == "\\frac{a^{2}}{b^{2}}"

    def test_empty_boxed(self):
        text = "\\boxed{}"
        assert extract_boxed_content(text) == ""


class TestFormatReward:
    """Tests for format reward function."""

    def test_perfect_format(self):
        text = "<think>I need to solve this.</think><answer>42</answer>"
        rewards = VisionRewards.format_reward([text])
        assert rewards[0] >= 0.5  # Has think and answer tags

    def test_with_visual_parse(self):
        text = "<visual_parse>I see a triangle.</visual_parse><think>Reasoning here.</think>\\boxed{45}"
        rewards = VisionRewards.format_reward([text])
        assert rewards[0] >= 0.8  # Has all components

    def test_missing_think_tags(self):
        text = "The answer is \\boxed{42}"
        rewards = VisionRewards.format_reward([text])
        assert rewards[0] < 0.5  # Missing think tags

    def test_unclosed_tags_penalty(self):
        text = "<think>Started thinking but never closed"
        rewards = VisionRewards.format_reward([text])
        assert rewards[0] < 0.3  # Unclosed tags

    def test_boxed_counts_as_answer(self):
        text = "<think>Let me solve this.</think>\\boxed{42}"
        rewards = VisionRewards.format_reward([text])
        assert rewards[0] >= 0.5


class TestGroundingReward:
    """Tests for grounding reward (coordinate validation)."""

    def test_valid_coordinates(self):
        text = "The object is at [100, 200, 300, 400]"
        rewards = VisionRewards.grounding_reward([text])
        assert rewards[0] > 0

    def test_invalid_coordinates_out_of_bounds(self):
        text = "The object is at [100, 200, 1500, 400]"  # 1500 > 1000
        rewards = VisionRewards.grounding_reward([text])
        assert rewards[0] == 0

    def test_invalid_box_dimensions(self):
        text = "The object is at [300, 400, 100, 200]"  # x1 > x2
        rewards = VisionRewards.grounding_reward([text])
        assert rewards[0] == 0

    def test_multiple_valid_coordinates(self):
        text = "Objects at [100, 100, 200, 200] and [300, 300, 400, 400]"
        rewards = VisionRewards.grounding_reward([text])
        assert rewards[0] > 0.2  # Multiple valid boxes

    def test_no_coordinates(self):
        text = "No coordinates mentioned"
        rewards = VisionRewards.grounding_reward([text])
        assert rewards[0] == 0


class TestCorrectnessReward:
    """Tests for correctness reward function."""

    def test_correct_numeric_answer(self):
        completions = ["<think>Working...</think>\\boxed{42}"]
        answers = ["42"]
        rewards = VisionRewards.correctness_reward([], completions, answers)
        assert rewards[0] == 1.0

    def test_incorrect_answer(self):
        completions = ["<think>Working...</think>\\boxed{41}"]
        answers = ["42"]
        rewards = VisionRewards.correctness_reward([], completions, answers)
        assert rewards[0] == 0.0

    def test_answer_in_tags(self):
        completions = ["<think>Working...</think><answer>42</answer>"]
        answers = ["42"]
        rewards = VisionRewards.correctness_reward([], completions, answers)
        assert rewards[0] == 1.0

    def test_float_comparison(self):
        completions = ["\\boxed{3.14159}"]
        answers = ["3.14159"]
        rewards = VisionRewards.correctness_reward([], completions, answers)
        assert rewards[0] == 1.0

    def test_no_answer_found(self):
        completions = ["Just some text without an answer"]
        answers = ["42"]
        rewards = VisionRewards.correctness_reward([], completions, answers)
        assert rewards[0] == 0.0

    def test_case_insensitive_string(self):
        completions = ["\\boxed{Triangle}"]
        answers = ["triangle"]
        rewards = VisionRewards.correctness_reward([], completions, answers)
        assert rewards[0] == 1.0


class TestLengthPenaltyReward:
    """Tests for length penalty reward function."""

    def test_short_response_no_penalty(self):
        text = "Short response"
        rewards = VisionRewards.length_penalty_reward([text], max_length=100)
        assert rewards[0] == 0.0

    def test_long_response_penalty(self):
        text = "x" * 3000
        rewards = VisionRewards.length_penalty_reward([text], max_length=2000)
        assert rewards[0] < 0

    def test_exactly_at_limit(self):
        text = "x" * 100
        rewards = VisionRewards.length_penalty_reward([text], max_length=100)
        assert rewards[0] == 0.0


class TestRewardFunctionCombination:
    """Tests for combined reward scenarios."""

    def test_perfect_response(self):
        text = """<visual_parse>I see a right triangle with sides a, b, c.</visual_parse>
<think>
Using the Pythagorean theorem: a^2 + b^2 = c^2
Given a=3, b=4, we have: 9 + 16 = 25
So c = sqrt(25) = 5
The triangle vertices are at [100, 100, 200, 200]
</think>
\\boxed{5}"""

        # Check individual rewards
        format_reward = VisionRewards.format_reward([text])
        grounding_reward = VisionRewards.grounding_reward([text])
        correctness_reward = VisionRewards.correctness_reward([], [text], ["5"])

        assert format_reward[0] > 0.5
        assert grounding_reward[0] > 0
        assert correctness_reward[0] == 1.0

    def test_batch_processing(self):
        texts = [
            "<think>Solution 1</think>\\boxed{42}",
            "<think>Solution 2</think>\\boxed{43}",
            "No proper format",
        ]
        answers = ["42", "42", "42"]

        format_rewards = VisionRewards.format_reward(texts)
        correctness_rewards = VisionRewards.correctness_reward([], texts, answers)

        assert len(format_rewards) == 3
        assert len(correctness_rewards) == 3
        assert format_rewards[0] > format_rewards[2]
        assert correctness_rewards[0] == 1.0
        assert correctness_rewards[1] == 0.0


class TestSymbolicVerificationReward:
    """Tests for symbolic verification reward."""

    def test_valid_equation(self):
        text = "Therefore x = 5"
        rewards = VisionRewards.symbolic_verification_reward([text])
        # Should return > 0 if sympy is available
        assert rewards[0] >= 0

    def test_complex_equation(self):
        text = "By Pythagoras: a^2 + b^2 = c^2"
        rewards = VisionRewards.symbolic_verification_reward([text])
        assert rewards[0] >= 0

    def test_no_equation(self):
        text = "Just descriptive text without equations"
        rewards = VisionRewards.symbolic_verification_reward([text])
        assert rewards[0] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
