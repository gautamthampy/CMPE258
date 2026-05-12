from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

from project_utils import (
    bootstrap_kaggle_nemotron_runtime,
    build_messages,
    create_or_load_split,
    ensure_dir,
    format_assistant_answer,
    load_json,
    maybe_download_model,
    render_messages,
    resolve_path,
    save_json,
)


class SupervisedReasoningDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, tokenizer: Any, max_seq_length: int) -> None:
        self.records = []
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

        for row in frame.itertuples(index=False):
            example = self._tokenize_example(row.prompt, row.answer)
            if example is not None:
                self.records.append(example)

        if not self.records:
            raise ValueError("No usable supervised records were created.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.records[index]

    def _tokenize_example(self, prompt: str, answer: str) -> dict[str, list[int]] | None:
        prompt_messages = build_messages(prompt)
        full_messages = build_messages(prompt, answer)

        prompt_text = render_messages(self.tokenizer, prompt_messages, add_generation_prompt=True)
        full_text = render_messages(self.tokenizer, full_messages, add_generation_prompt=False)
        if not full_text.startswith(prompt_text):
            assistant_completion = format_assistant_answer(answer)
            full_text = prompt_text + assistant_completion

        if self.tokenizer.eos_token and not full_text.endswith(self.tokenizer.eos_token):
            full_text = full_text + self.tokenizer.eos_token

        prompt_ids = self.tokenizer(
            prompt_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_seq_length,
        )["input_ids"]
        full_encoding = self.tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_seq_length,
        )

        input_ids = full_encoding["input_ids"]
        attention_mask = full_encoding["attention_mask"]
        if len(input_ids) <= 1:
            return None

        prefix_length = min(len(prompt_ids), len(input_ids) - 1)
        labels = input_ids.copy()
        labels[:prefix_length] = [-100] * prefix_length

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Nemotron LoRA adapter for Homework 3.")
    parser.add_argument("--config", default="baseline_config.json", help="Path to the JSON config file.")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Create the train/validation split and exit without training.",
    )
    return parser.parse_args()


def build_model_and_tokenizer(config: dict[str, Any]) -> tuple[Any, Any]:
    bootstrap_kaggle_nemotron_runtime()
    model_name_or_path = maybe_download_model(config["model_name_or_path"])

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if config.get("use_4bit", True):
        compute_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        if torch.cuda.is_available():
            model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    if config.get("use_4bit", True):
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=int(config["lora_rank"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r".*\.(in_proj|out_proj|up_proj|down_proj)$",
    )
    model = get_peft_model(model, lora_config)
    return model, tokenizer


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_json(config_path)
    base_dir = config_path.parent

    train_csv = resolve_path(base_dir, config["train_csv"])
    split_dir = resolve_path(base_dir, config["split_dir"])
    output_dir = ensure_dir(resolve_path(base_dir, config["output_dir"]))

    set_seed(int(config["seed"]))
    train_df, validation_df, split_metadata = create_or_load_split(
        train_csv=train_csv,
        split_dir=split_dir,
        validation_size=float(config["validation_size"]),
        seed=int(config["seed"]),
    )

    save_json(output_dir / "split_metadata.json", split_metadata)
    if args.prepare_only:
        print(f"Prepared split with {len(train_df)} train rows and {len(validation_df)} validation rows.")
        return

    model, tokenizer = build_model_and_tokenizer(config)
    train_dataset = SupervisedReasoningDataset(
        frame=train_df,
        tokenizer=tokenizer,
        max_seq_length=int(config["max_seq_length"]),
    )
    eval_dataset = SupervisedReasoningDataset(
        frame=validation_df,
        tokenizer=tokenizer,
        max_seq_length=int(config["max_seq_length"]),
    )

    training_arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(config["num_train_epochs"]),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(config["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        learning_rate=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        warmup_ratio=float(config["warmup_ratio"]),
        logging_steps=int(config["logging_steps"]),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=int(config["save_total_limit"]),
        bf16=bool(torch.cuda.is_available()),
        gradient_checkpointing=True,
        report_to="none",
        optim=config.get("optim", "adamw_torch"),
        remove_unused_columns=False,
        label_names=["labels"],
    )

    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            padding=True,
            label_pad_token_id=-100,
            return_tensors="pt",
        ),
    )
    trainer.train()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    training_summary = {
        "train_examples": len(train_dataset),
        "eval_examples": len(eval_dataset),
        "output_dir": str(output_dir),
        "adapter_target": r".*\.(in_proj|out_proj|up_proj|down_proj)$",
    }
    save_json(output_dir / "training_summary.json", training_summary)
    print(f"Saved adapter to {output_dir}")


if __name__ == "__main__":
    main()