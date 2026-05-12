from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


SUBMISSION_FILE_NAMES = {
    "adapter_config.json",
    "adapter_model.bin",
    "adapter_model.safetensors",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package a trained LoRA adapter into submission.zip.")
    parser.add_argument(
        "--adapter-dir",
        default="artifacts/baseline",
        help="Directory containing adapter_config.json and adapter weights.",
    )
    parser.add_argument(
        "--output",
        default="submission.zip",
        help="Path to the output zip file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adapter_dir = Path(args.adapter_dir).resolve()
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_dir}")

    files_to_package = [path for path in adapter_dir.iterdir() if path.is_file() and path.name in SUBMISSION_FILE_NAMES]
    present_names = {path.name for path in files_to_package}
    if "adapter_config.json" not in present_names:
        raise FileNotFoundError("adapter_config.json was not found in the adapter directory.")
    if not ({"adapter_model.bin", "adapter_model.safetensors"} & present_names):
        raise FileNotFoundError("No adapter weight file was found in the adapter directory.")

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for file_path in sorted(files_to_package):
            zip_file.write(file_path, arcname=file_path.name)

    print(f"Created {output_path}")


if __name__ == "__main__":
    main()