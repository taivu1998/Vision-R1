"""
GRPO Training Script for Vision-R1.

This script performs Phase 2 training: Reinforcement Learning with
Group Relative Policy Optimization (GRPO) to improve reasoning quality.
"""

import sys
import os
import torch
from functools import partial
from trl import GRPOTrainer, GRPOConfig

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config_parser import ConfigParser
from src.model import load_model_and_processor
from src.dataset import VisualReasoningDataset, qwen_grpo_collator
from src.rewards import VisionRewards, create_weighted_reward_wrapper
from src.utils import seed_everything, setup_logger, count_parameters


def main():
    # 1. Setup
    config = ConfigParser.parse_args(default_config_path="configs/grpo_config.yaml")

    # Create output directory
    os.makedirs(config["training"]["output_dir"], exist_ok=True)

    logger = setup_logger(
        "Vision-R1-GRPO", os.path.join(config["training"]["output_dir"], "train.log")
    )
    seed_everything(config["system"]["seed"])

    logger.info(f"Initializing GRPO training with config: {config}")

    # 2. Model & Processor
    logger.info(f"Loading model: {config['model']['name']}")
    model, processor = load_model_and_processor(
        config["model"]["name"],
        use_lora=config["model"]["use_lora"],
        lora_config=config["model"],
    )

    # Log parameter counts
    param_info = count_parameters(model)
    logger.info(
        f"Model parameters - Total: {param_info['total']:,}, "
        f"Trainable: {param_info['trainable']:,} "
        f"({param_info['percentage']:.2f}%)"
    )

    # 3. Dataset
    logger.info(f"Loading training data from: {config['data']['train_path']}")
    train_dataset = VisualReasoningDataset(
        data_path=config["data"]["train_path"],
        processor=processor,
        mode="grpo",
        max_samples=config["data"].get("max_samples"),
    )
    logger.info(f"Training samples: {len(train_dataset)}")

    # 4. Training Arguments
    training_args = GRPOConfig(
        output_dir=config["training"]["output_dir"],
        learning_rate=float(config["training"]["learning_rate"]),
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        num_generations=config["grpo"]["num_generations"],
        max_completion_length=config["grpo"]["max_completion_length"],
        logging_steps=config["training"]["logging_steps"],
        save_steps=config["training"]["save_steps"],
        save_total_limit=config["training"].get("save_total_limit", 3),
        bf16=config["training"].get("bf16", True),
        fp16=config["training"].get("fp16", False),
        report_to=config["training"].get("report_to", "wandb"),
        temperature=config["grpo"]["temperature"],
        # vLLM integration for Qwen requires careful setup
        use_vllm=False,
        # Additional settings
        remove_unused_columns=False,
        dataloader_num_workers=config["training"].get("dataloader_num_workers", 4),
    )

    # 5. Setup reward functions with weights from config
    reward_weights = config.get("grpo", {}).get(
        "reward_weights",
        {
            "format": 0.1,
            "grounding": 0.2,
            "symbolic": 0.2,
            "correctness": 0.5,
        },
    )

    weighted_funcs = VisionRewards.get_weighted_reward_funcs(reward_weights)
    reward_funcs = [
        create_weighted_reward_wrapper(func, weight) for func, weight in weighted_funcs
    ]

    logger.info(f"Using {len(reward_funcs)} weighted reward functions:")
    for func, weight in weighted_funcs:
        logger.info(f"  - {func.__name__}: weight={weight}")

    # 6. Initialize GRPOTrainer
    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=partial(qwen_grpo_collator, processor=processor),
    )

    # 7. Train
    logger.info("Starting GRPO Training...")
    logger.info(f"  Num generations per prompt: {config['grpo']['num_generations']}")
    logger.info(f"  Max completion length: {config['grpo']['max_completion_length']}")
    logger.info(f"  Temperature: {config['grpo']['temperature']}")

    trainer.train()

    # 8. Save
    logger.info("Saving model...")
    final_path = os.path.join(config["training"]["output_dir"], "final")
    trainer.save_model(final_path)
    ConfigParser.save_yaml(
        config, os.path.join(config["training"]["output_dir"], "final_config.yaml")
    )

    logger.info(f"GRPO Training complete! Model saved to: {final_path}")


if __name__ == "__main__":
    main()
