.PHONY: install train-sft train-grpo test clean format eval eval-blind demo ablations lint setup verify create-sample-images data-prep expert-iteration

# ============================================
# Installation
# ============================================

install:
	pip install -e .
	pip install -r requirements.txt
	pip install flash-attn --no-build-isolation

install-dev:
	pip install -e .
	pip install -r requirements.txt
	pip install pytest pytest-cov black isort flake8

# ============================================
# Training
# ============================================

train-sft:
	python scripts/train_sft.py --config configs/sft_config.yaml

train-grpo:
	python scripts/train_grpo.py --config configs/grpo_config.yaml

# Full training pipeline: SFT -> GRPO
train-full: train-sft
	@echo "SFT complete. Starting GRPO..."
	python scripts/train_grpo.py --config configs/grpo_config.yaml

# ============================================
# Evaluation
# ============================================

# Standard evaluation
eval:
	python scripts/evaluate.py \
		--checkpoint checkpoints/vision-r1-grpo/final \
		--data_path data/processed/geometry3k_test.jsonl \
		--output_dir outputs/eval

# Evaluation with majority voting (Pass@16)
eval-n16:
	python scripts/evaluate.py \
		--checkpoint checkpoints/vision-r1-grpo/final \
		--data_path data/processed/geometry3k_test.jsonl \
		--output_dir outputs/eval \
		--n_samples 16

# Blind baseline evaluation
eval-blind:
	python scripts/evaluate.py \
		--checkpoint checkpoints/vision-r1-grpo/final \
		--data_path data/processed/geometry3k_test.jsonl \
		--output_dir outputs/eval \
		--blind_baseline

# ============================================
# Ablation Studies
# ============================================

ablations:
	python scripts/run_ablations.py \
		--ablation all \
		--normal_results "outputs/eval/results_normal_n1_*.json" \
		--blind_results "outputs/eval/results_blind_n1_*.json" \
		--sft_results outputs/eval/sft_results.json \
		--grpo_results outputs/eval/grpo_results.json \
		--output_dir outputs/ablations

ablation-blind:
	python scripts/run_ablations.py \
		--ablation blind \
		--normal_results "outputs/eval/results_normal_n1_*.json" \
		--blind_results "outputs/eval/results_blind_n1_*.json" \
		--output_dir outputs/ablations

ablation-thinking:
	python scripts/run_ablations.py \
		--ablation thinking \
		--normal_results "outputs/eval/results_normal_n1_*.json" \
		--output_dir outputs/ablations

# ============================================
# Demo & Inference
# ============================================

demo:
	python scripts/demo.py --checkpoint checkpoints/vision-r1-grpo/final

demo-share:
	python scripts/demo.py --checkpoint checkpoints/vision-r1-grpo/final --share

# Single inference example
infer:
	python scripts/inference.py \
		--image tests/sample.jpg \
		--question "Find the value of x." \
		--checkpoint checkpoints/vision-r1-grpo/final

# Inference with majority voting
infer-vote:
	python scripts/inference.py \
		--image tests/sample.jpg \
		--question "Find the value of x." \
		--checkpoint checkpoints/vision-r1-grpo/final \
		--n_samples 16

# ============================================
# Testing & Code Quality
# ============================================

test:
	python -m pytest tests/ -v

test-cov:
	python -m pytest tests/ -v --cov=src --cov-report=html

lint:
	flake8 src scripts --max-line-length=100 --ignore=E501,W503

format:
	black src scripts tests --line-length=100
	isort src scripts tests

check: lint test
	@echo "All checks passed!"

# ============================================
# Cleanup
# ============================================

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache htmlcov .coverage

clean-all: clean
	rm -rf logs/* outputs/* wandb/

# ============================================
# Setup & Data Preparation
# ============================================

setup: install
	python scripts/verify_setup.py

verify:
	python scripts/verify_setup.py

create-sample-images:
	python scripts/create_sample_images.py

data-prep: create-sample-images
	@echo "Sample data created in data/processed/"
	@echo "Expected format: JSONL with fields: image, question, answer"
	@echo "Place your full dataset in data/processed/geometry3k_train.jsonl"

# Expert Iteration (rejection fine-tuning)
expert-iteration:
	python scripts/expert_iteration.py \
		--checkpoint checkpoints/vision-r1-sft/final \
		--data_path data/processed/geometry3k_train.jsonl \
		--output_path data/processed/expert_iteration_train.jsonl \
		--n_samples 16

# ============================================
# Help
# ============================================

help:
	@echo "Vision-R1 Makefile Commands:"
	@echo ""
	@echo "Installation:"
	@echo "  make install      - Install dependencies"
	@echo "  make install-dev  - Install with dev dependencies"
	@echo ""
	@echo "Training:"
	@echo "  make train-sft    - Run SFT training"
	@echo "  make train-grpo   - Run GRPO training"
	@echo "  make train-full   - Run full pipeline (SFT -> GRPO)"
	@echo ""
	@echo "Evaluation:"
	@echo "  make eval         - Standard evaluation"
	@echo "  make eval-n16     - Evaluation with Pass@16"
	@echo "  make eval-blind   - Blind baseline evaluation"
	@echo ""
	@echo "Ablations:"
	@echo "  make ablations    - Run all ablation studies"
	@echo ""
	@echo "Demo:"
	@echo "  make demo         - Launch Gradio demo"
	@echo "  make demo-share   - Launch demo with public link"
	@echo ""
	@echo "Code Quality:"
	@echo "  make test         - Run tests"
	@echo "  make lint         - Run linter"
	@echo "  make format       - Format code"
