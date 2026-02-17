"""
Supervised Fine-Tuning (SFT) Script for Vision-R1.

This script performs Phase 1 training: teaching the model to generate
Chain-of-Thought reasoning traces in the correct format.
"""

import sys
import os
from functools import partial

import torch
from transformers import TrainingArguments, Trainer
from trl import SFTTrainer, SFTConfig

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config_parser import ConfigParser
from src.model import load_model_and_processor
from src.dataset import VisualReasoningDataset, qwen_sft_collator
from src.utils import seed_everything, setup_logger, count_parameters


def main():
    # 1. Setup
    config = ConfigParser.parse_args(default_config_path="configs/sft_config.yaml")

    # Create output directory
    os.makedirs(config["training"]["output_dir"], exist_ok=True)

    logger = setup_logger(
        "Vision-R1-SFT", os.path.join(config["training"]["output_dir"], "train.log")
    )
    seed_everything(config["system"]["seed"])

    logger.info(f"Initializing SFT training with config: {config}")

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
        mode="sft",
        max_samples=config["data"].get("max_samples"),
    )
    logger.info(f"Training samples: {len(train_dataset)}")

    eval_dataset = None
    if config["data"].get("eval_path") and os.path.exists(config["data"]["eval_path"]):
        eval_dataset = VisualReasoningDataset(
            data_path=config["data"]["eval_path"],
            processor=processor,
            mode="sft",
            max_samples=config["data"].get("max_samples"),
        )
        logger.info(f"Evaluation samples: {len(eval_dataset)}")

    # 4. Training Arguments
    training_args = SFTConfig(
        output_dir=config["training"]["output_dir"],
        learning_rate=float(config["training"]["learning_rate"]),
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        num_train_epochs=config["training"]["num_train_epochs"],
        warmup_ratio=config["training"]["warmup_ratio"],
        weight_decay=config["training"]["weight_decay"],
        logging_steps=config["training"]["logging_steps"],
        save_steps=config["training"]["save_steps"],
        eval_steps=config["training"].get(
            "eval_steps", config["training"]["save_steps"]
        ),
        save_total_limit=config["training"]["save_total_limit"],
        bf16=config["training"]["bf16"],
        fp16=config["training"]["fp16"],
        dataloader_num_workers=config["training"]["dataloader_num_workers"],
        remove_unused_columns=config["training"]["remove_unused_columns"],
        report_to=config["training"]["report_to"],
        max_seq_length=config["training"].get("max_seq_length", 2048),
        evaluation_strategy="steps" if eval_dataset else "no",
        load_best_model_at_end=True if eval_dataset else False,
        metric_for_best_model="eval_loss" if eval_dataset else None,
    )

    # 5. Initialize SFTTrainer
    trainer = SFTTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=partial(qwen_sft_collator, processor=processor),
    )

    # 6. Train
    logger.info("Starting SFT Training...")
    trainer.train()

    # 7. Save
    logger.info("Saving model...")
    trainer.save_model(os.path.join(config["training"]["output_dir"], "final"))
    ConfigParser.save_yaml(
        config, os.path.join(config["training"]["output_dir"], "final_config.yaml")
    )

    logger.info("SFT Training complete!")


if __name__ == "__main__":
    main()
