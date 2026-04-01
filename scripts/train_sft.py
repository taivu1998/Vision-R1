"""
Supervised Fine-Tuning (SFT) Script for Vision-R1.
"""

import os
import sys
from functools import partial

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config_parser import ConfigParser
from src.dataset import VisualReasoningDataset, qwen_sft_collator
from src.model import load_model_and_processor
from src.utils import count_parameters, seed_everything, setup_logger


def main():
    config = ConfigParser.parse_args(default_config_path="configs/sft_config.yaml")
    from trl import SFTConfig, SFTTrainer

    os.makedirs(config["training"]["output_dir"], exist_ok=True)

    logger = setup_logger(
        "Vision-R1-SFT", os.path.join(config["training"]["output_dir"], "train.log")
    )
    seed_everything(config["system"]["seed"])

    logger.info("Initializing SFT training with config: %s", config)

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
        mode="sft",
        max_samples=config["data"].get("max_samples"),
    )
    logger.info("Training samples: %s", len(train_dataset))

    eval_dataset = None
    if config["data"].get("eval_path") and os.path.exists(config["data"]["eval_path"]):
        eval_dataset = VisualReasoningDataset(
            data_path=config["data"]["eval_path"],
            processor=processor,
            mode="sft",
            max_samples=config["data"].get("max_samples"),
        )
        logger.info("Evaluation samples: %s", len(eval_dataset))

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

    trainer = SFTTrainer(
        model=model,
        processing_class=processor,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=partial(qwen_sft_collator, processor=processor),
    )

    logger.info("Starting SFT training...")
    trainer.train()

    logger.info("Saving model...")
    trainer.save_model(os.path.join(config["training"]["output_dir"], "final"))
    ConfigParser.save_yaml(
        config, os.path.join(config["training"]["output_dir"], "final_config.yaml")
    )
    logger.info("SFT training complete!")


if __name__ == "__main__":
    main()
