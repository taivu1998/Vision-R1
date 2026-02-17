"""
Setup Verification Script for Vision-R1.

Checks that all required components are properly installed and configured.
Run this after installation to verify everything is working.
"""

import os
import sys
import importlib
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def check_mark(success: bool) -> str:
    return "[OK]" if success else "[FAIL]"


def check_python_version():
    """Check Python version >= 3.10"""
    version = sys.version_info
    success = version >= (3, 10)
    print(f"{check_mark(success)} Python version: {version.major}.{version.minor}.{version.micro}")
    return success


def check_directory_structure():
    """Check required directories exist."""
    required_dirs = [
        "src",
        "scripts",
        "configs",
        "tests",
        "data/processed",
    ]

    all_exist = True
    for dir_path in required_dirs:
        full_path = PROJECT_ROOT / dir_path
        exists = full_path.exists()
        if not exists:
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
        "src/model.py",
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
        full_path = PROJECT_ROOT / file_path
        if not full_path.exists():
            missing.append(file_path)
            all_exist = False

    if missing:
        for f in missing[:5]:  # Show first 5 missing
            print(f"  [MISSING] {f}")
        if len(missing) > 5:
            print(f"  ... and {len(missing) - 5} more")

    print(f"{check_mark(all_exist)} Required files ({len(required_files) - len(missing)}/{len(required_files)})")
    return all_exist


def check_core_dependencies():
    """Check core Python dependencies."""
    dependencies = {
        "torch": "PyTorch",
        "transformers": "Transformers",
        "peft": "PEFT",
        "trl": "TRL",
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

    success = len(missing) == 0
    if missing:
        print(f"  [MISSING] {', '.join(missing[:5])}")
        if len(missing) > 5:
            print(f"  ... and {len(missing) - 5} more")

    print(f"{check_mark(success)} Core dependencies ({installed}/{len(dependencies)})")
    return success


def check_optional_dependencies():
    """Check optional dependencies."""
    optional = {
        "gradio": "Gradio (for demo)",
        "sympy": "SymPy (for symbolic verification)",
        "matplotlib": "Matplotlib (for ablation plots)",
        "wandb": "Weights & Biases (for logging)",
    }

    installed = 0
    for module, name in optional.items():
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
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            print(f"[OK] Apple MPS available")
            return True
        else:
            print(f"[WARN] No GPU detected, will use CPU (slow)")
            return True
    except ImportError:
        print(f"[SKIP] GPU check (torch not installed)")
        return True


def check_sample_data():
    """Check sample data exists."""
    data_files = [
        "data/processed/geometry3k_train.jsonl",
        "data/processed/geometry3k_val.jsonl",
        "data/processed/geometry3k_test.jsonl",
    ]

    existing = 0
    for f in data_files:
        if (PROJECT_ROOT / f).exists():
            existing += 1

    success = existing > 0
    print(f"{check_mark(success)} Sample data files ({existing}/{len(data_files)})")
    return success


def check_src_imports():
    """Try importing src modules."""
    try:
        # Test basic imports without heavy dependencies
        from src.rewards import extract_boxed_content, VisionRewards
        from src.config_parser import ConfigParser

        # Quick sanity check
        result = extract_boxed_content("\\boxed{42}")
        assert result == "42", f"Expected '42', got '{result}'"

        print(f"[OK] Source code imports and basic tests")
        return True
    except ImportError as e:
        print(f"[FAIL] Source imports: {e}")
        return False
    except Exception as e:
        print(f"[FAIL] Source test: {e}")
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
    results.append(("Core deps", check_core_dependencies()))
    check_optional_dependencies()
    print()

    print("4. Code Verification")
    print("-" * 40)
    results.append(("Source imports", check_src_imports()))
    print()

    # Summary
    print("=" * 60)
    passed = sum(1 for _, r in results if r)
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
    else:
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
