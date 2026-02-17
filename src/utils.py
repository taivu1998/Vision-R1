import os
import random
import logging
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List
from collections import Counter

import torch
import numpy as np


def seed_everything(seed: int = 42):
    """
    Sets the seed for reproducibility across numpy, torch, and python random.

    Args:
        seed (int): The seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    # These can slow down training but ensure reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Automatically selects the best available device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """
    Configures a logger to output to console and optionally a file.

    Args:
        name: Logger name
        log_file: Optional path to log file
        level: Logging level

    Returns:
        Configured logger instance
    """
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid adding handlers multiple times
    if not logger.handlers:
        # Console handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        # File handler (if specified)
        if log_file:
            log_dir = os.path.dirname(log_file)
            if log_dir:  # Only create dir if path has a directory component
                os.makedirs(log_dir, exist_ok=True)
            fh = logging.FileHandler(log_file)
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    Count trainable and total parameters in a model.

    Returns:
        Dictionary with 'trainable', 'total', and 'percentage' keys
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        'trainable': trainable,
        'total': total,
        'percentage': 100 * trainable / total if total > 0 else 0
    }


def majority_vote(predictions: List[str]) -> str:
    """
    Perform majority voting on a list of predictions.
    Used for Test-Time Compute (Best-of-N) inference.

    Args:
        predictions: List of model predictions

    Returns:
        Most common prediction (ties broken by first occurrence)
    """
    if not predictions:
        return ""

    # Clean and normalize predictions
    cleaned = [p.strip().lower() for p in predictions]
    counter = Counter(cleaned)

    # Return the most common, preserving original case from first occurrence
    most_common = counter.most_common(1)[0][0]

    # Find the original (uncleaned) version
    for pred in predictions:
        if pred.strip().lower() == most_common:
            return pred.strip()

    return most_common


def compute_pass_at_k(predictions_per_problem: List[List[bool]], k: int) -> float:
    """
    Compute Pass@k metric for evaluation.

    Args:
        predictions_per_problem: List of lists, where each inner list contains
                                 boolean values indicating if each sample was correct
        k: Number of samples to consider

    Returns:
        Pass@k score (fraction of problems solved with k attempts)
    """
    if not predictions_per_problem:
        return 0.0

    passed = 0
    for problem_results in predictions_per_problem:
        n = len(problem_results)
        c = sum(problem_results)  # Number of correct samples

        if n < k:
            # If we have fewer samples than k, use all of them
            passed += 1 if c > 0 else 0
        else:
            # pass@k = 1 - C(n-c, k) / C(n, k)
            # Using the formula that avoids overflow
            if c >= k:
                passed += 1
            else:
                # Probability that all k samples are wrong
                prob_all_wrong = 1.0
                for i in range(k):
                    prob_all_wrong *= (n - c - i) / (n - i)
                passed += 1 - prob_all_wrong

    return passed / len(predictions_per_problem)


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, name: str = ""):
        self.name = name
        self.start_time = None
        self.elapsed = None

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self.start_time
        if self.name:
            print(f"{self.name}: {self.elapsed:.2f}s")


def save_json(data: Any, path: str, indent: int = 2):
    """Save data to JSON file."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_json(path: str) -> Any:
    """Load data from JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_timestamp() -> str:
    """Get current timestamp string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")