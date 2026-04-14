#!/usr/bin/env python3
"""Build a report-ready markdown comparison from two experiment summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

METRICS: Tuple[Tuple[str, str], ...] = (
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("map50", "mAP@0.50"),
    ("map75", "mAP@0.75"),
    ("map50_95", "mAP@0.50:0.95"),
    ("fitness", "Fitness"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Path to the baseline summary.json file.")
    parser.add_argument("improved", type=Path, help="Path to the improved summary.json file.")
    parser.add_argument("--output", type=Path, help="Optional output markdown path.")
    return parser.parse_args()


def load_summary(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_metric(summary: Dict[str, Any], key: str) -> float | None:
    value = summary.get("metrics", {}).get(key)
    return None if value is None else float(value)


def format_value(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def iter_rows(
    baseline: Dict[str, Any],
    improved: Dict[str, Any],
) -> Iterable[Tuple[str, float | None, float | None, float | None]]:
    for key, label in METRICS:
        baseline_value = get_metric(baseline, key)
        improved_value = get_metric(improved, key)
        if baseline_value is None or improved_value is None:
            delta = None
        else:
            delta = improved_value - baseline_value
        yield label, baseline_value, improved_value, delta


def build_markdown(baseline: Dict[str, Any], improved: Dict[str, Any]) -> str:
    lines = [
        f"# {baseline['experiment_name']} vs {improved['experiment_name']}",
        "",
        f"- Baseline config: `{baseline.get('config_path', 'n/a')}`",
        f"- Improved config: `{improved.get('config_path', 'n/a')}`",
        "",
        "| Metric | Baseline | Improved | Delta |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, baseline_value, improved_value, delta in iter_rows(baseline, improved):
        lines.append(
            f"| {label} | {format_value(baseline_value)} | {format_value(improved_value)} | {format_value(delta)} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    baseline = load_summary(args.baseline)
    improved = load_summary(args.improved)
    markdown = build_markdown(baseline, improved)
    print(markdown)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
