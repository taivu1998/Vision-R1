"""
Setup Verification Script for Vision-R1.
"""

import importlib
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def check_mark(success: bool) -> str:
    return "[OK]" if success else "[FAIL]"


def check_python_version():
    """Check Python version >= 3.10."""
    version = sys.version_info
    success = version >= (3, 10)
    print(f"{check_mark(success)} Python version: {version.major}.{version.minor}.{version.micro}")
    return success


def check_directory_structure():
    """Check required directories exist."""
    required_dirs = ["src", "scripts", "configs", "tests", "data/processed"]
    all_exist = True
    for dir_path in required_dirs:
        full_path = PROJECT_ROOT / dir_path
        if not full_path.exists():
            print(f"  [MISSING] {dir_path}")
            all_exist = False
    print(f"{check_mark(all_exist)} Directory structure")
    return all_exist


def check_required_files():
    """Check required files exist."""
    required_files = [
        "src/__init__.py",
        "src/config_parser.py",
        "src/dataset.py",
        "src/generation.py",
        "src/model.py",
        "src/prompting.py",
        "src/rewards.py",
        "src/utils.py",
        "scripts/train_sft.py",
        "scripts/train_grpo.py",
        "scripts/evaluate.py",
        "scripts/inference.py",
        "scripts/demo.py",
        "configs/sft_config.yaml",
        "configs/grpo_config.yaml",
        "requirements.txt",
        "Makefile",
    ]

    all_exist = True
    missing = []
    for file_path in required_files:
        if not (PROJECT_ROOT / file_path).exists():
            missing.append(file_path)
            all_exist = False

    if missing:
        for path in missing[:5]:
            print(f"  [MISSING] {path}")
        if len(missing) > 5:
            print(f"  ... and {len(missing) - 5} more")

    print(
        f"{check_mark(all_exist)} Required files ({len(required_files) - len(missing)}/{len(required_files)})"
    )
    return all_exist


def check_lightweight_dependencies():
    """Check dependencies required for lightweight development workflows."""
    dependencies = {
        "torch": "PyTorch",
        "transformers": "Transformers",
        "PIL": "Pillow",
        "yaml": "PyYAML",
        "numpy": "NumPy",
        "tqdm": "tqdm",
    }

    installed = 0
    missing = []
    for module, name in dependencies.items():
        try:
            importlib.import_module(module)
            installed += 1
        except ImportError:
            missing.append(name)

    success = not missing
    if missing:
        print(f"  [MISSING] {', '.join(missing[:5])}")
        if len(missing) > 5:
            print(f"  ... and {len(missing) - 5} more")
    print(f"{check_mark(success)} Lightweight dependencies ({installed}/{len(dependencies)})")
    return success


def check_training_dependencies():
    """Check training-only dependencies."""
    dependencies = {"peft": "PEFT", "trl": "TRL"}
    installed = 0
    missing = []
    for module, name in dependencies.items():
        try:
            importlib.import_module(module)
            installed += 1
        except ImportError:
            missing.append(name)

    success = not missing
    if missing:
        print(f"  [MISSING] {', '.join(missing)}")
    print(f"{check_mark(success)} Training dependencies ({installed}/{len(dependencies)})")
    return success


def check_qwen_support():
    """Check whether the installed transformers build exposes Qwen2.5-VL."""
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration  # noqa: F401

        print("[OK] Qwen2.5-VL transformers support")
        return True
    except ImportError as exc:
        print(f"[FAIL] Qwen2.5-VL transformers support: {exc}")
        return False


def check_optional_dependencies():
    """Check optional dependencies."""
    optional = {
        "gradio": "Gradio (for demo)",
        "sympy": "SymPy (for symbolic verification)",
        "matplotlib": "Matplotlib (for ablation plots)",
        "wandb": "Weights & Biases (for logging)",
    }

    installed = 0
    for module in optional:
        try:
            importlib.import_module(module)
            installed += 1
        except ImportError:
            pass

    print(f"[INFO] Optional dependencies: {installed}/{len(optional)} installed")
    return True


def check_gpu_availability():
    """Check GPU availability."""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"[OK] CUDA GPU: {gpu_name} ({gpu_mem:.1f} GB)")
            return True
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("[OK] Apple MPS available")
            return True
        print("[WARN] No GPU detected, will use CPU (slow)")
        return True
    except ImportError:
        print("[SKIP] GPU check (torch not installed)")
        return True


def check_sample_data():
    """Check sample data exists."""
    data_files = [
        "data/processed/geometry3k_train.jsonl",
        "data/processed/geometry3k_val.jsonl",
        "data/processed/geometry3k_test.jsonl",
    ]
    existing = sum(1 for path in data_files if (PROJECT_ROOT / path).exists())
    success = existing > 0
    print(f"{check_mark(success)} Sample data files ({existing}/{len(data_files)})")
    return success


def check_src_imports():
    """Try importing the lightweight library modules."""
    try:
        rewards = importlib.import_module("src.rewards")
        config_parser = importlib.import_module("src.config_parser")
        utils = importlib.import_module("src.utils")

        assert rewards.extract_boxed_content("\\boxed{42}") == "42"
        assert config_parser.ConfigParser is not None
        assert utils.majority_vote(["A", "a"]) == "A"

        print("[OK] Lightweight source imports and sanity checks")
        return True
    except Exception as exc:
        print(f"[FAIL] Lightweight source imports: {exc}")
        return False


def run_all_checks():
    """Run all verification checks."""
    print("=" * 60)
    print("Vision-R1 Setup Verification")
    print("=" * 60)
    print()

    results = []

    print("1. Environment")
    print("-" * 40)
    results.append(("Python version", check_python_version()))
    results.append(("GPU availability", check_gpu_availability()))
    print()

    print("2. Project Structure")
    print("-" * 40)
    results.append(("Directories", check_directory_structure()))
    results.append(("Required files", check_required_files()))
    results.append(("Sample data", check_sample_data()))
    print()

    print("3. Dependencies")
    print("-" * 40)
    results.append(("Lightweight deps", check_lightweight_dependencies()))
    results.append(("Training deps", check_training_dependencies()))
    results.append(("Qwen support", check_qwen_support()))
    check_optional_dependencies()
    print()

    print("4. Code Verification")
    print("-" * 40)
    results.append(("Source imports", check_src_imports()))
    print()

    print("=" * 60)
    passed = sum(1 for _, result in results if result)
    total = len(results)

    if passed == total:
        print(f"SUCCESS: All {total} checks passed!")
        print()
        print("Next steps:")
        print("  1. Prepare your training data in data/processed/")
        print("  2. Run: make train-sft")
        print("  3. Run: make train-grpo")
        print("  4. Run: make eval")
        return 0

    print(f"WARNING: {passed}/{total} checks passed")
    print()
    print("To fix missing dependencies, run:")
    print("  pip install -r requirements.txt")
    print()
    print("For GPU support (CUDA), ensure you have:")
    print("  - NVIDIA GPU with CUDA support")
    print("  - PyTorch with CUDA: pip install torch --index-url https://download.pytorch.org/whl/cu121")
    return 1


if __name__ == "__main__":
    sys.exit(run_all_checks())
