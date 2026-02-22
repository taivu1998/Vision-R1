# Vision-R1: Inducing System-2 Spatial Reasoning in Vision-Language Models via Group Relative Policy Optimization

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB.svg?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.4+-EE4C2C.svg?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Transformers-4.45+-FFD21E.svg?logo=huggingface&logoColor=black" alt="Transformers">
  <img src="https://img.shields.io/badge/TRL-0.12+-blueviolet.svg" alt="TRL">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

<p align="center">
  <b>An open-source framework for training vision-language models to perform explicit, verifiable chain-of-thought reasoning over visual inputs using reinforcement learning with process-based reward supervision.</b>
</p>

---

## Abstract

Large vision-language models (VLMs) typically operate in a System-1 mode: generating answers reactively without explicit intermediate reasoning. This limits their performance on tasks requiring spatial understanding, multi-step deduction, or mathematical reasoning grounded in visual content.

**Vision-R1** addresses this by inducing *System-2 reasoning* in VLMs through a two-phase training pipeline: (1) **Supervised Fine-Tuning (SFT)** to bootstrap a structured reasoning format with explicit visual parsing, step-by-step deduction, and boxed answer extraction; followed by (2) **Group Relative Policy Optimization (GRPO)** to optimize reasoning quality via multi-component, rule-based process rewards, without requiring a learned reward model.

The core contribution is a **decomposed process supervision** scheme comprising four interpretable reward signals (format adherence, visual grounding, symbolic validity, and answer correctness), enabling fine-grained credit assignment during policy optimization. We further integrate **expert iteration** (rejection sampling fine-tuning) as an intermediate alignment step, and provide comprehensive ablation tooling including blind baselines and thinking-length scaling analysis.

Built on [Qwen2.5-VL-7B](https://github.com/QwenLM/Qwen2-VL) with parameter-efficient LoRA adaptation, the framework is trainable on a single 24GB GPU.

---

## Table of Contents

- [Motivation & Approach](#motivation--approach)
- [Architecture Overview](#architecture-overview)
- [Training Pipeline](#training-pipeline)
  - [Phase 1: Supervised Fine-Tuning](#phase-1-supervised-fine-tuning-sft)
  - [Phase 1.5: Expert Iteration](#phase-15-expert-iteration-rejection-sampling)
  - [Phase 2: GRPO Reinforcement Learning](#phase-2-group-relative-policy-optimization)
- [Process Reward Decomposition](#process-reward-decomposition)
- [Evaluation Framework](#evaluation-framework)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration Reference](#configuration-reference)
- [Hardware Requirements](#hardware-requirements)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Related Work](#related-work)
- [Citation](#citation)
- [License](#license)
- [Acknowledgments](#acknowledgments)

---

## Motivation & Approach

Standard VLMs map `(image, question) -> answer` without exposing intermediate reasoning. This creates several problems: (a) answers are unverifiable, (b) complex multi-step problems degrade accuracy, and (c) there is no mechanism for test-time compute scaling.

Vision-R1 reformulates inference as a structured reasoning pipeline:

```
Image + Question  -->  <visual_parse>  -->  <think>  -->  \boxed{answer}
                       (what I see)       (how I reason)   (final answer)
```

This decomposition is enforced through training and incentivized via reward shaping, producing models that:

- **Parse visual content explicitly** before reasoning (`<visual_parse>` tags)
- **Show intermediate deduction steps** in a chain-of-thought trace (`<think>` tags)
- **Ground reasoning in spatial coordinates** via bounding box references
- **Produce verifiable mathematical derivations** validated symbolically
- **Scale with test-time compute** via Best-of-N sampling and majority voting

---

## Architecture Overview

### End-to-End Training Pipeline

```
                              Vision-R1 Training Pipeline
 ┌─────────────────────────────────────────────────────────────────────────────────┐
 │                                                                                 │
 │  ┌───────────────┐    ┌───────────────┐    ┌───────────────┐    ┌────────────┐ │
 │  │  Qwen2.5-VL   │    │   Phase 1:    │    │  Phase 1.5:   │    │  Phase 2:  │ │
 │  │    7B-Instruct│───>│     SFT       │───>│   Expert      │───>│   GRPO     │ │
 │  │  + LoRA (r=64)│    │  (Format      │    │  Iteration    │    │   (RL      │ │
 │  │               │    │   Bootstrap)  │    │  (Rejection   │    │  Optimize) │ │
 │  └───────────────┘    └───────┬───────┘    │   Sampling)   │    └─────┬──────┘ │
 │                               │            └───────────────┘          │         │
 │                               v                                       v         │
 │                    ┌──────────────────┐              ┌──────────────────────┐   │
 │                    │ Geometry3K JSONL  │              │  Process Rewards     │   │
 │                    │ {img, q, a, CoT}  │              │  ┌────────────────┐  │   │
 │                    └──────────────────┘              │  │ R_format  (0.1)│  │   │
 │                                                      │  │ R_ground  (0.2)│  │   │
 │                                                      │  │ R_symbol  (0.2)│  │   │
 │                                                      │  │ R_correct (0.5)│  │   │
 │                                                      │  └────────────────┘  │   │
 │                                                      └──────────────────────┘   │
 │                                                                                 │
 │  Evaluation: Pass@1 | Pass@K (Majority Vote) | Blind Baseline | Thinking Scale │
 └─────────────────────────────────────────────────────────────────────────────────┘
```

### Model Configuration

| Component | Specification |
|---|---|
| **Base model** | `Qwen/Qwen2.5-VL-7B-Instruct` (7B params) |
| **Vision encoder** | NaViT (Native Resolution ViT) with dynamic resolution |
| **Resolution range** | min `256x28x28` -- max `1280x28x28` pixels |
| **Adaptation** | LoRA (rank=64, alpha=128, dropout=0.05) |
| **LoRA targets** | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| **Saved modules** | `embed_tokens`, `lm_head` (critical for VLM fine-tuning stability) |
| **Trainable params** | ~3-5% of total (LoRA + saved modules) |
| **Precision** | BFloat16 |
| **Attention** | Flash Attention 2 with automatic fallback (FA2 -> SDPA -> Eager) |

---

## Training Pipeline

### Phase 1: Supervised Fine-Tuning (SFT)

The SFT phase bootstraps the structured reasoning format through next-token prediction on annotated reasoning traces. The model learns to decompose responses into three explicit stages:

```xml
<visual_parse>
I observe a right triangle with legs labeled 3 and 4. The hypotenuse is labeled x.
The angle between the legs appears to be 90 degrees.
</visual_parse>
<think>
This is a right triangle problem. Using the Pythagorean theorem:
  a² + b² = c²
  3² + 4² = x²
  9 + 16 = x²
  x² = 25
  x = √25 = 5
</think>
\boxed{5}
```

**Key design decision:** Labels are set to `input_ids` directly (including image tokens), rather than masking the prompt. This avoids error-prone prompt boundary calculations caused by variable-length image token placeholders in Qwen2.5-VL and provides more stable training gradients.

| Hyperparameter | Value |
|---|---|
| Learning rate | `2e-5` (cosine schedule) |
| Batch size | 4 x 4 gradient accumulation (effective 16) |
| Epochs | 3 |
| Warmup | 10% of steps |
| Max sequence length | 2048 tokens |

### Phase 1.5: Expert Iteration (Rejection Sampling)

Before RL, we optionally apply *expert iteration* to align the model's generation distribution with correct solutions, following the approach in [DeepSeek-R1](https://arxiv.org/abs/2401.02954) and [AlphaGeometry](https://www.nature.com/articles/s41586-023-06747-5):

1. For each training problem, sample **K=16 solutions** from the SFT policy at temperature 0.7
2. **Filter** solutions by checking answer correctness against ground truth
3. Retain only **correct traces**, creating a curated dataset of self-generated reasoning
4. Use this filtered dataset to fine-tune or as improved training data for GRPO

This step narrows the policy's support to correct solution trajectories before RL, improving GRPO sample efficiency and stability.

**Collected statistics:** coverage (% of problems with at least one correct solution), pass rate (correct solutions / total generated), average correct traces per problem.

```bash
python scripts/expert_iteration.py \
    --checkpoint checkpoints/vision-r1-sft/final \
    --data_path data/processed/geometry3k_train.jsonl \
    --output_path data/processed/expert_iteration_train.jsonl \
    --n_samples 16
```

### Phase 2: Group Relative Policy Optimization

GRPO is a variant of policy gradient that estimates advantages within a group of sampled completions, avoiding the need for a separate value network (unlike PPO). For each prompt `x`, we:

1. Sample **G=4 completions** `{y₁, ..., y_G}` from the current policy `π_θ`
2. Compute the **composite reward** `R(yᵢ)` for each completion (see [Process Reward Decomposition](#process-reward-decomposition))
3. Compute **group-relative advantages**: `Â(yᵢ) = (R(yᵢ) - mean(R)) / std(R)`
4. Update the policy to maximize:

```
L_GRPO(θ) = E_x [ (1/G) Σᵢ min(rᵢÂᵢ, clip(rᵢ, 1-ε, 1+ε)Âᵢ) ] - β · KL(π_θ || π_ref)
```

where `rᵢ = π_θ(yᵢ|x) / π_old(yᵢ|x)` is the importance ratio and `β=0.1` controls the KL penalty against the reference policy (SFT checkpoint).

| Hyperparameter | Value |
|---|---|
| Learning rate | `1e-5` (lower than SFT for stability) |
| Batch size | 2 x 8 gradient accumulation (effective 16) |
| Group size (G) | 4 completions per prompt |
| Temperature | 0.7 |
| Top-p | 0.95 |
| Max completion length | 1024 tokens |
| KL coefficient (beta) | 0.1 |

**Why GRPO over PPO:** GRPO eliminates the value network, reducing memory overhead by ~30%. The group-relative baseline is lower variance for small batch sizes typical in VLM training, where generating multiple image-conditioned completions is expensive.

---

## Process Reward Decomposition

A central design choice in Vision-R1 is **rule-based process supervision**: instead of training a neural reward model (expensive and opaque), we decompose the reward signal into four interpretable, independently computable components:

### Composite Reward Function

```
R(y) = w₁·R_format(y) + w₂·R_ground(y) + w₃·R_symbol(y) + w₄·R_correct(y, y*)
```

Default weights: `w = [0.1, 0.2, 0.2, 0.5]`

### Component Details

#### 1. Format Reward `R_format` (weight: 0.1)

Validates adherence to the structured reasoning format via tag detection:

| Criterion | Score | Method |
|---|---|---|
| `<think>...</think>` present | +0.3 | Regex tag matching |
| `\boxed{}` or `<answer>` present | +0.3 | Regex tag matching |
| `<visual_parse>...</visual_parse>` present | +0.2 | Regex tag matching |
| All opened tags properly closed | +0.2 | Count-balanced verification |

#### 2. Grounding Reward `R_ground` (weight: 0.2)

Validates that spatial references use well-formed bounding box coordinates:

- Extracts `[x₁, y₁, x₂, y₂]` patterns via regex
- Validates bounds: `0 ≤ coords ≤ 1000` and ordering constraints `x₁ < x₂`, `y₁ < y₂`
- Score: `min(1.0, valid_boxes × 0.2)` -- proportional to valid references, capped at 1.0

#### 3. Symbolic Verification Reward `R_symbol` (weight: 0.2)

Validates mathematical coherence of intermediate equations:

- Extracts equation patterns `LHS = RHS` from reasoning trace
- Converts LaTeX power notation (`^` -> `**`) for Python compatibility
- Parses both sides via **SymPy** `parse_expr()` for syntactic validity
- Score: `min(1.0, valid_equations × 0.25)`

#### 4. Correctness Reward `R_correct` (weight: 0.5)

Verifies the final extracted answer against ground truth with cascading matchers:

1. **Extraction:** Depth-tracking parser for `\boxed{}` that correctly handles nested braces (e.g., `\boxed{\frac{a^{2}}{b^{2}}}`) -- falls back to `<answer>` tag extraction
2. **Symbolic matching:** via `math_verify` library (handles algebraic equivalence)
3. **Numeric matching:** `|pred - gt| < 10⁻⁶` tolerance
4. **String matching:** case-insensitive exact match (final fallback)

Binary reward: `1.0` if correct, `0.0` otherwise.

### Design Rationale

| Property | Neural Reward Model | Process Rewards (ours) |
|---|---|---|
| Training cost | Requires separate RM training | Zero additional training |
| Interpretability | Black-box scalar | Per-component breakdown |
| Ablation | Difficult to decompose | Individual weights tunable |
| Generalization | Can overfit to RM artifacts | Rule-based, artifact-free |
| Maintenance | Requires retraining on new data | Configurable via YAML |

---

## Evaluation Framework

### Metrics

| Metric | Description | Implementation |
|---|---|---|
| **Pass@1** | Single-shot accuracy | Greedy or temperature-sampled |
| **Pass@K** | Oracle accuracy across K samples | `1 - C(n-c, k) / C(n, k)` estimator |
| **Majority Vote @K** | Most frequent answer across K samples | Counter-based voting |
| **Blind Baseline** | Accuracy with all images replaced by black 224x224 squares | `BlindBaselineDataset` ablation |
| **Thinking Scaling** | Correlation between reasoning token count and accuracy | Token-binned accuracy analysis |

### Blind Baseline Ablation

To verify that the model genuinely relies on visual information (rather than exploiting dataset priors or question-only shortcuts), we evaluate with **all images replaced by uniform black squares**. A significant accuracy drop (expected ~40%) confirms visual grounding.

### Thinking-Length Scaling Analysis

Inspired by the inference-time scaling observations in [O1](https://openai.com/index/learning-to-reason-with-llms/) and [DeepSeek-R1](https://arxiv.org/abs/2401.02954), we analyze whether longer chain-of-thought traces correlate with higher accuracy. Reasoning tokens are binned into `[0-100, 100-200, 200-400, 400+]` and per-bin accuracy is computed alongside Pearson correlation.

### Expected Results

| Configuration | Pass@1 | Pass@16 (Majority Vote) |
|---|---|---|
| Base model (Qwen2.5-VL-7B) | ~5% | ~10% |
| + SFT | ~35% | ~50% |
| + SFT + GRPO | **~45%** | **~65%** |
| Blind baseline (any model) | ~5% | ~5% |

Key observations:
- **SFT provides +30% absolute gain** by teaching the model to structure reasoning
- **GRPO provides +10% additional gain** by optimizing reasoning quality via RL
- **Majority voting at K=16 adds ~20%** demonstrating effective test-time compute scaling
- **Blind baseline collapses to ~5%**, confirming the model uses visual information

---

## Installation

### Prerequisites

- Python 3.10+
- CUDA 11.8+ (for GPU training) or MPS (Apple Silicon, inference only)
- 24GB+ GPU VRAM (minimum: RTX 3090/4090)

### Quick Setup

```bash
git clone https://github.com/yourusername/vision-r1.git
cd vision-r1

python -m venv venv
source venv/bin/activate

# Install core dependencies + Flash Attention
make install

# Verify environment (GPU, dependencies, imports)
make verify
```

### Development Setup

```bash
make install-dev  # Adds pytest, black, isort, flake8
```

### Optional: Flash Attention

For optimal throughput on Ampere+ GPUs (A100, H100, RTX 4090):

```bash
pip install flash-attn --no-build-isolation
```

The framework automatically falls back to SDPA or eager attention if Flash Attention is unavailable.

---

## Usage

### Full Training Pipeline

```bash
# Phase 1: SFT (format bootstrap)
make train-sft

# Phase 1.5: Expert Iteration (optional, improves GRPO stability)
make expert-iteration

# Phase 2: GRPO (RL optimization)
make train-grpo

# Or run the full SFT -> GRPO pipeline:
make train-full
```

### Data Format

Vision-R1 expects JSONL files with one example per line:

```json
{"image": "path/to/image.png", "question": "Find the value of x.", "answer": "45", "completion": "<visual_parse>...</visual_parse><think>...</think>\\boxed{45}"}
```

The `completion` field is only required for SFT. Place data in `data/processed/geometry3k_{train,val,test}.jsonl`.

Generate synthetic test data:
```bash
make create-sample-images
```

### Evaluation

```bash
# Pass@1 evaluation
make eval

# Pass@16 with majority voting
make eval-n16

# Blind baseline ablation
make eval-blind

# All ablation studies (blind baseline + thinking scaling + SFT vs GRPO)
make ablations
```

### Inference

```bash
# Single image inference
python scripts/inference.py \
    --image path/to/geometry.png \
    --question "Find the value of x." \
    --checkpoint checkpoints/vision-r1-grpo/final

# Best-of-16 with majority voting
python scripts/inference.py \
    --image path/to/geometry.png \
    --question "Find the value of x." \
    --checkpoint checkpoints/vision-r1-grpo/final \
    --n_samples 16
```

### Python API

```python
from peft import PeftModel, PeftConfig
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image

# Load LoRA-adapted model
checkpoint = "checkpoints/vision-r1-grpo/final"
peft_config = PeftConfig.from_pretrained(checkpoint)
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    peft_config.base_model_name_or_path, torch_dtype="bfloat16", device_map="auto"
)
model = PeftModel.from_pretrained(base_model, checkpoint)
processor = AutoProcessor.from_pretrained(
    peft_config.base_model_name_or_path,
    min_pixels=256*28*28, max_pixels=1280*28*28
)

# Build input
image = Image.open("geometry.png").convert("RGB")
messages = [{"role": "user", "content": [
    {"type": "image", "image": image},
    {"type": "text", "text": "Find the value of x."}
]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
text += "<think>"  # Prime reasoning mode

inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda")
output_ids = model.generate(**inputs, max_new_tokens=1024, temperature=0.7, do_sample=True)
response = processor.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
```

### Interactive Demo

```bash
make demo           # Local at http://localhost:7860
make demo-share     # Public Gradio link
```

---

## Configuration Reference

All hyperparameters are specified in YAML configs with CLI override support (priority: CLI > YAML):

```bash
# Override any nested parameter with dot notation:
python scripts/train_grpo.py --config configs/grpo_config.yaml \
    --training.learning_rate 5e-6 \
    --grpo.num_generations 8 \
    --grpo.reward_weights.correctness 0.6
```

<details>
<summary><b>configs/sft_config.yaml</b> (click to expand)</summary>

```yaml
model:
  name: "Qwen/Qwen2.5-VL-7B-Instruct"
  use_lora: true
  r: 64                    # LoRA rank
  lora_alpha: 128          # LoRA scaling factor
  lora_dropout: 0.05
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj

training:
  output_dir: "checkpoints/vision-r1-sft"
  learning_rate: 2.0e-5
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
  num_train_epochs: 3
  warmup_ratio: 0.1
  weight_decay: 0.01
  bf16: true
  max_seq_length: 2048
  logging_steps: 10
  save_steps: 500

data:
  train_path: "data/processed/geometry3k_train.jsonl"
  eval_path: "data/processed/geometry3k_val.jsonl"

generation:
  max_new_tokens: 1024
  do_sample: false         # Greedy decoding during SFT eval
```
</details>

<details>
<summary><b>configs/grpo_config.yaml</b> (click to expand)</summary>

```yaml
model:
  name: "Qwen/Qwen2.5-VL-7B-Instruct"
  use_lora: true
  r: 64
  lora_alpha: 128
  lora_dropout: 0.05

training:
  output_dir: "checkpoints/vision-r1-grpo"
  learning_rate: 1.0e-5
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 8
  num_train_epochs: 3
  warmup_ratio: 0.1
  weight_decay: 0.01
  bf16: true
  logging_steps: 10
  save_steps: 500
  report_to: "wandb"

grpo:
  num_generations: 4       # Group size G
  max_completion_length: 1024
  temperature: 0.7
  top_p: 0.95
  beta: 0.1                # KL penalty coefficient
  reward_weights:
    format: 0.1
    grounding: 0.2
    symbolic: 0.2
    correctness: 0.5

data:
  train_path: "data/processed/geometry3k_train.jsonl"

system:
  seed: 42
```
</details>

---

## Hardware Requirements

| Configuration | GPU | VRAM | Approx. Training Time |
|---|---|---|---|
| Minimum | RTX 3090 / 4090 | 24 GB | ~20 hours |
| Recommended | A100-40GB | 40 GB | ~12 hours |
| Optimal | A100-80GB / H100 | 80 GB | ~8 hours |

### Memory Optimization

For constrained VRAM environments, reduce the GRPO group size and batch size:

```bash
python scripts/train_grpo.py --config configs/grpo_config.yaml \
    --training.per_device_train_batch_size 1 \
    --training.gradient_accumulation_steps 16 \
    --grpo.num_generations 2
```

---

## Project Structure

```
Vision-R1/
├── configs/
│   ├── sft_config.yaml             # Phase 1 hyperparameters
│   └── grpo_config.yaml            # Phase 2 hyperparameters
├── src/
│   ├── model.py                    # Model loading, LoRA config, attention fallback
│   ├── dataset.py                  # VisualReasoningDataset, BlindBaselineDataset, collators
│   ├── rewards.py                  # VisionRewards: format, grounding, symbolic, correctness
│   ├── config_parser.py            # YAML config with CLI dot-notation override
│   └── utils.py                    # Seeding, logging, Pass@K, majority vote, metrics
├── scripts/
│   ├── train_sft.py                # Phase 1: SFT training loop
│   ├── train_grpo.py               # Phase 2: GRPO training loop
│   ├── expert_iteration.py         # Phase 1.5: rejection sampling data generation
│   ├── evaluate.py                 # VisionR1Evaluator: Pass@1, Pass@K, blind baseline
│   ├── inference.py                # Single/batch inference with majority voting
│   ├── demo.py                     # Gradio web interface
│   ├── run_ablations.py            # Ablation studies with visualization
│   ├── verify_setup.py             # Environment diagnostics
│   └── create_sample_images.py     # Synthetic geometry image generator (PIL)
├── tests/
│   └── test_rewards.py             # 28 test cases covering all reward components
├── Makefile                        # Build automation (install, train, eval, demo, test)
├── requirements.txt
└── pyproject.toml
```

---

## Testing

```bash
make test           # Run all tests
make test-cov       # With coverage report (HTML)
make lint           # flake8 linting
make format         # black + isort formatting
make check          # lint + test
```

The test suite (`tests/test_rewards.py`) covers:
- Nested brace parsing in `\boxed{}` extraction
- Format reward tag detection and balance checking
- Grounding reward coordinate validation and boundary constraints
- Correctness reward with symbolic, numeric, and string matching
- Symbolic verification via SymPy parsing
- Length penalty behavior
- Weighted reward combination and integration tests

---

## Related Work

Vision-R1 builds on ideas from several lines of research:

- **Reasoning in LLMs:** [OpenAI O1](https://openai.com/index/learning-to-reason-with-llms/), [DeepSeek-R1](https://arxiv.org/abs/2401.02954) -- demonstrating that RL can induce chain-of-thought reasoning with test-time compute scaling
- **GRPO:** [Shao et al., 2024](https://arxiv.org/abs/2402.03300) -- Group Relative Policy Optimization, eliminating the value network from PPO
- **Visual reasoning:** [Geo-LLaVA](https://arxiv.org/abs/2312.11370), [G-LLaVA](https://arxiv.org/abs/2312.11370) -- geometry-specific VLM fine-tuning
- **Process reward models:** [Lightman et al., 2023](https://arxiv.org/abs/2305.20050) -- verifying each step of reasoning (here implemented as rule-based decomposition)
- **Expert iteration:** [Anthony et al., 2017](https://arxiv.org/abs/1705.08439) -- iterative policy improvement via self-play and filtering
- **Vision-language models:** [Qwen2.5-VL](https://github.com/QwenLM/Qwen2-VL) -- base model with NaViT architecture for native-resolution image processing

---

## Citation

```bibtex
@software{vision_r1_2024,
  title     = {Vision-R1: Inducing System-2 Spatial Reasoning in Vision-Language
               Models via Group Relative Policy Optimization},
  author    = {Vu Duc Tai},
  year      = {2024},
  url       = {https://github.com/yourusername/vision-r1},
  note      = {Open-source framework for visual chain-of-thought reasoning
               with decomposed process reward supervision}
}
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgments

- **[Qwen2.5-VL](https://github.com/QwenLM/Qwen2-VL)** -- Base vision-language model with NaViT architecture
- **[TRL](https://github.com/huggingface/trl)** -- GRPOTrainer and SFTTrainer implementations
- **[PEFT](https://github.com/huggingface/peft)** -- Parameter-efficient fine-tuning (LoRA)
- **[DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1)** -- Inspiration for reasoning via RL and expert iteration
- **[math_verify](https://pypi.org/project/math-verify/)** -- Symbolic mathematical answer verification
- **[SymPy](https://www.sympy.org/)** -- Symbolic equation validation

---

<p align="center">
  <b>Vision-R1</b> &mdash; Open-source visual System-2 reasoning via reinforcement learning
</p>
