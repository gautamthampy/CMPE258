from __future__ import annotations

import json
import random
import site
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from metric_utils import answer_type, summarize_answer_types


PROMPT_SUFFIX = (
    "Solve the reasoning problem. You may reason internally, but respond with the final answer only "
    "inside \\boxed{}."
)


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def resolve_path(base_dir: str | Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    return Path(base_dir) / candidate


def resolve_existing_data_path(path: str | Path) -> Path:
    """Resolve a data path, including Kaggle competition mounts.

    Kaggle competition data is commonly mounted under
    /kaggle/input/competitions/<competition-slug>/ rather than directly under
    /kaggle/input/<competition-slug>/. This helper accepts either layout and
    falls back to a narrow search for the requested file when needed.
    """
    candidate = Path(path)
    if candidate.exists():
        return candidate

    kaggle_specific_candidates = [
        Path("/kaggle/input/competitions/nvidia-nemotron-model-reasoning-challenge") / candidate.name,
        Path("/kaggle/input/nvidia-nemotron-model-reasoning-challenge") / candidate.name,
    ]
    for kaggle_candidate in kaggle_specific_candidates:
        if kaggle_candidate.exists():
            return kaggle_candidate

    for root in (Path("/kaggle/input/competitions"), Path("/kaggle/input")):
        if root.exists():
            matches = sorted(root.glob(f"**/{candidate.name}"))
            if matches:
                return matches[0]

    raise FileNotFoundError(f"Could not locate data file: {candidate}")


def maybe_download_model(model_name_or_path: str) -> str:
    candidate = Path(model_name_or_path)
    if candidate.exists():
        return str(candidate)

    if not model_name_or_path.startswith("metric/"):
        return model_name_or_path

    try:
        import kagglehub
    except ImportError:
        return model_name_or_path

    return kagglehub.model_download(model_name_or_path)


def bootstrap_kaggle_nemotron_runtime() -> None:
    """Prepare the Kaggle competition runtime for Nemotron loading.

    The official starter notebook adds NVIDIA's packaged cutlass/python path and
    imports ``mamba_ssm`` before loading the model. This helper mirrors that
    setup without requiring internet access.
    """
    candidate_paths: list[Path] = [
        Path("/kaggle/usr/lib/notebooks/ryanholbrook/nvidia-utility-script/nvidia_cutlass_dsl/python_packages/"),
        Path("/kaggle/usr/lib/notebooks/nvidia-utility-script/nvidia_cutlass_dsl/python_packages/"),
    ]

    notebooks_root = Path("/kaggle/usr/lib/notebooks")
    if notebooks_root.exists():
        dynamic_cutlass_paths = sorted(notebooks_root.glob("**/nvidia_cutlass_dsl/python_packages"))
        candidate_paths.extend(dynamic_cutlass_paths)
        candidate_paths.extend(path.parent.parent for path in dynamic_cutlass_paths)
        candidate_paths.extend(path.parent for path in notebooks_root.glob("**/mamba_ssm"))

    seen: set[str] = set()
    for candidate in candidate_paths:
        candidate_str = str(candidate)
        if candidate_str in seen or not candidate.exists():
            continue
        seen.add(candidate_str)
        site.addsitedir(candidate_str)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)

    try:
        import mamba_ssm  # noqa: F401
    except Exception as error:
        if Path("/kaggle").exists():
            raise ImportError(
                "mamba_ssm is unavailable in this Kaggle runtime. Start from the official Competition Notebook, or use 'Copy & Edit' on the NVIDIA Nemotron Submission Demo notebook. Generic offline Kaggle notebooks may not include the Nemotron vendor runtime needed by this model."
            ) from error


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def reasoning_family(prompt: str) -> str:
    lowered = prompt.lower()
    if any(keyword in lowered for keyword in ("bit", "binary", "xor", "ones", "zeros", "flip")):
        return "bit_reasoning"
    if any(keyword in lowered for keyword in ("roman", "numeral", "cipher", "secret word", "symbol")):
        return "symbolic_text"
    if any(keyword in lowered for keyword in ("equation", "algebra", "expression", "solve", "formula")):
        return "equation"
    return "general"


def stratify_label(prompt: str, answer: str) -> str:
    return f"{reasoning_family(prompt)}::{answer_type(answer)}"


def format_user_prompt(prompt: str) -> str:
    return f"{prompt.rstrip()}\n\n{PROMPT_SUFFIX}"


def format_assistant_answer(answer: str) -> str:
    return f"\\boxed{{{answer.strip()}}}"


def build_messages(prompt: str, answer: str | None = None) -> list[dict[str, str]]:
    messages = [{"role": "user", "content": format_user_prompt(prompt)}]
    if answer is not None:
        messages.append({"role": "assistant", "content": format_assistant_answer(answer)})
    return messages


def render_messages(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        except Exception:
            pass

    rendered_parts: list[str] = []
    for message in messages:
        role = message["role"].upper()
        rendered_parts.append(f"{role}: {message['content'].strip()}")
    if add_generation_prompt:
        rendered_parts.append("ASSISTANT:")
    return "\n\n".join(rendered_parts)


def create_or_load_split(
    train_csv: str | Path,
    split_dir: str | Path,
    validation_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    split_directory = ensure_dir(split_dir)
    train_split_path = split_directory / "train_split.csv"
    validation_split_path = split_directory / "validation_split.csv"
    metadata_path = split_directory / "split_metadata.json"

    if train_split_path.exists() and validation_split_path.exists() and metadata_path.exists():
        metadata = load_json(metadata_path)
        train_df = pd.read_csv(train_split_path)
        validation_df = pd.read_csv(validation_split_path)
        return train_df, validation_df, metadata

    resolved_train_csv = resolve_existing_data_path(train_csv)
    train_df = pd.read_csv(resolved_train_csv)
    if not {"prompt", "answer"}.issubset(train_df.columns):
        raise ValueError("train.csv must contain prompt and answer columns.")

    labels = train_df.apply(lambda row: stratify_label(row["prompt"], row["answer"]), axis=1)
    counts = labels.value_counts()
    safe_labels = labels.where(labels.map(counts) > 1, other="rare::rare")

    stratify = safe_labels if safe_labels.nunique() > 1 else None
    train_part, validation_part = train_test_split(
        train_df,
        test_size=validation_size,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )

    train_part = train_part.reset_index(drop=True)
    validation_part = validation_part.reset_index(drop=True)

    metadata = {
        "seed": seed,
        "validation_size": validation_size,
        "train_csv": str(resolved_train_csv),
        "train_rows": int(len(train_part)),
        "validation_rows": int(len(validation_part)),
        "train_answer_types": summarize_answer_types(train_part["answer"].tolist()),
        "validation_answer_types": summarize_answer_types(validation_part["answer"].tolist()),
    }

    train_part.to_csv(train_split_path, index=False)
    validation_part.to_csv(validation_split_path, index=False)
    save_json(metadata_path, metadata)
    return train_part, validation_part, metadata


def summarize_accuracy_by_column(
    frame: pd.DataFrame,
    column_name: str,
    correct_column: str = "is_correct",
) -> dict[str, dict[str, float | int]]:
    grouped = frame.groupby(column_name, dropna=False)
    summary: dict[str, dict[str, float | int]] = {}
    for group_name, group_df in grouped:
        total = int(len(group_df))
        correct = int(group_df[correct_column].sum())
        summary[str(group_name)] = {
            "count": total,
            "correct": correct,
            "accuracy": 0.0 if total == 0 else correct / total,
        }
    return dict(sorted(summary.items()))