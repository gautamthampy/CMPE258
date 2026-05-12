from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from metric_utils import answer_type, extract_final_answer, score_predictions, verify_answer
from project_utils import (
    bootstrap_kaggle_nemotron_runtime,
    build_messages,
    ensure_dir,
    load_json,
    maybe_download_model,
    reasoning_family,
    render_messages,
    resolve_path,
    save_json,
    summarize_accuracy_by_column,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Nemotron LoRA adapter on a local validation split.")
    parser.add_argument("--config", default="baseline_config.json", help="Path to the JSON config file.")
    parser.add_argument(
        "--adapter-dir",
        default=None,
        help="Directory containing adapter_config.json. Defaults to the output_dir in the config.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on validation rows for a quick smoke test.",
    )
    return parser.parse_args()


def build_model_and_tokenizer(model_name_or_path: str, adapter_dir: Path, use_4bit: bool) -> tuple[Any, Any]:
    bootstrap_kaggle_nemotron_runtime()
    resolved_model = maybe_download_model(model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(resolved_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if use_4bit:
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

    base_model = AutoModelForCausalLM.from_pretrained(resolved_model, **model_kwargs)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()
    return model, tokenizer


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_json(config_path)
    base_dir = config_path.parent

    adapter_dir = Path(args.adapter_dir).resolve() if args.adapter_dir else resolve_path(base_dir, config["output_dir"])
    validation_csv = resolve_path(base_dir, config["validation_csv"])
    evaluation_dir = ensure_dir(adapter_dir / "evaluation")

    validation_df = pd.read_csv(validation_csv)
    if args.limit is not None:
        validation_df = validation_df.head(args.limit).copy()

    model, tokenizer = build_model_and_tokenizer(
        model_name_or_path=config["model_name_or_path"],
        adapter_dir=adapter_dir,
        use_4bit=bool(config.get("use_4bit", True)),
    )

    rendered_prompts = [
        render_messages(tokenizer, build_messages(prompt), add_generation_prompt=True)
        for prompt in validation_df["prompt"].tolist()
    ]
    encoded = tokenizer(
        rendered_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=int(config["max_prompt_length"]),
    )
    device = model.get_input_embeddings().weight.device
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=int(config["eval_max_new_tokens"]),
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    prompt_token_count = encoded["input_ids"].shape[1]
    generated_suffix = generated[:, prompt_token_count:]
    raw_outputs = tokenizer.batch_decode(generated_suffix, skip_special_tokens=True)
    extracted_predictions = [extract_final_answer(text) for text in raw_outputs]

    results = validation_df.copy()
    results["raw_output"] = raw_outputs
    results["prediction"] = extracted_predictions
    results["is_correct"] = [
        verify_answer(expected, predicted)
        for expected, predicted in zip(results["answer"].tolist(), extracted_predictions)
    ]
    results["answer_type"] = results["answer"].map(answer_type)
    results["reasoning_family"] = results["prompt"].map(reasoning_family)

    overall_accuracy = score_predictions(results["answer"].tolist(), results["prediction"].tolist())
    metrics = {
        "rows": int(len(results)),
        "overall_accuracy": overall_accuracy,
        "by_answer_type": summarize_accuracy_by_column(results, "answer_type"),
        "by_reasoning_family": summarize_accuracy_by_column(results, "reasoning_family"),
    }

    results.to_csv(evaluation_dir / "predictions.csv", index=False)
    save_json(evaluation_dir / "metrics.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()