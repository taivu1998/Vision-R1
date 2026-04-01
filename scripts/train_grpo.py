"""
GRPO Training Script for Vision-R1.
"""

import os
import sys
from functools import partial

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config_parser import ConfigParser
from src.dataset import VisualReasoningDataset, qwen_grpo_collator
from src.model import load_model_and_processor
from src.rewards import VisionRewards, create_weighted_reward_wrapper
from src.utils import count_parameters, seed_everything, setup_logger


def main():
    config = ConfigParser.parse_args(default_config_path="configs/grpo_config.yaml")
    from trl import GRPOConfig, GRPOTrainer

    os.makedirs(config["training"]["output_dir"], exist_ok=True)

    logger = setup_logger(
        "Vision-R1-GRPO", os.path.join(config["training"]["output_dir"], "train.log")
    )
    seed_everything(config["system"]["seed"])

    logger.info("Initializing GRPO training with config: %s", config)

    model, processor = load_model_and_processor(
        config["model"]["name"],
        use_lora=config["model"]["use_lora"],
        lora_config=config["model"],
    )

    param_info = count_parameters(model)
    logger.info(
        "Model parameters - Total: %s, Trainable: %s (%.2f%%)",
        f"{param_info['total']:,}",
        f"{param_info['trainable']:,}",
        param_info["percentage"],
    )

    train_dataset = VisualReasoningDataset(
        data_path=config["data"]["train_path"],
        processor=processor,
        mode="grpo",
        max_samples=config["data"].get("max_samples"),
    )
    logger.info("Training samples: %s", len(train_dataset))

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
        use_vllm=False,
        remove_unused_columns=False,
        dataloader_num_workers=config["training"].get("dataloader_num_workers", 4),
    )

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

    logger.info("Using %s weighted reward functions:", len(reward_funcs))
    for func, weight in weighted_funcs:
        logger.info("  - %s: weight=%s", func.__name__, weight)

    trainer = GRPOTrainer(
        model=model,
        processing_class=processor,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=partial(qwen_grpo_collator, processor=processor),
    )

    logger.info("Starting GRPO training...")
    logger.info("  Num generations per prompt: %s", config["grpo"]["num_generations"])
    logger.info(
        "  Max completion length: %s", config["grpo"]["max_completion_length"]
    )
    logger.info("  Temperature: %s", config["grpo"]["temperature"])
    trainer.train()

    logger.info("Saving model...")
    final_path = os.path.join(config["training"]["output_dir"], "final")
    trainer.save_model(final_path)
    ConfigParser.save_yaml(
        config, os.path.join(config["training"]["output_dir"], "final_config.yaml")
    )
    logger.info("GRPO training complete! Model saved to: %s", final_path)


if __name__ == "__main__":
    main()
