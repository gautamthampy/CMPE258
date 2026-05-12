from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable


BOXED_PATTERN = re.compile(r"\\boxed\{")
FINAL_ANSWER_PATTERNS = (
    re.compile(r"the final answer is\s*[:：]\s*([^\n]+)", re.IGNORECASE),
    re.compile(r"final answer is\s*[:：]\s*([^\n]+)", re.IGNORECASE),
    re.compile(r"final answer\s*[:：]\s*([^\n]+)", re.IGNORECASE),
)
NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
ROMAN_PATTERN = re.compile(r"(?i)^[ivxlcdm]+$")
BINARY_PATTERN = re.compile(r"[01]+")


def extract_final_answer(text: str | None) -> str:
    """Extract the final answer from a raw model response.

    Extraction order mirrors the public competition description:
    1. The last non-empty answer inside ``\boxed{...}``
    2. Explicit "final answer" patterns
    3. The last numeric value in the text
    4. The last non-empty line
    """
    if text is None:
        return "NOT_FOUND"

    boxed_answers = _extract_boxed_answers(text)
    if boxed_answers:
        return boxed_answers[-1]

    for pattern in FINAL_ANSWER_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            return matches[-1].strip()

    numeric_matches = NUMBER_PATTERN.findall(text)
    if numeric_matches:
        return numeric_matches[-1]

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        return lines[-1]

    return "NOT_FOUND"


def verify_answer(expected: str, predicted: str) -> bool:
    """Return whether a prediction should count as correct.

    Binary answers are matched exactly. Numeric answers receive a relative
    tolerance of 1e-2. Everything else is compared as a case-insensitive string.
    """
    expected_clean = expected.strip()
    predicted_clean = predicted.strip()

    if BINARY_PATTERN.fullmatch(expected_clean):
        return predicted_clean.lower() == expected_clean.lower()

    try:
        expected_value = float(expected_clean)
        predicted_value = float(predicted_clean)
    except ValueError:
        return predicted_clean.lower() == expected_clean.lower()

    return math.isclose(
        expected_value,
        predicted_value,
        rel_tol=1e-2,
        abs_tol=1e-5,
    )


def score_predictions(expected_answers: Iterable[str], predicted_answers: Iterable[str]) -> float:
    """Compute accuracy over aligned iterables of expected and predicted answers."""
    expected_list = list(expected_answers)
    predicted_list = list(predicted_answers)
    if len(expected_list) != len(predicted_list):
        raise ValueError("Expected and predicted answer counts must match.")
    if not expected_list:
        raise ValueError("Cannot score an empty prediction set.")

    correct = sum(
        1 for expected, predicted in zip(expected_list, predicted_list) if verify_answer(expected, predicted)
    )
    return correct / len(expected_list)


def answer_type(answer: str) -> str:
    stripped = answer.strip()
    if BINARY_PATTERN.fullmatch(stripped):
        return "binary"
    if ROMAN_PATTERN.fullmatch(stripped):
        return "roman"
    try:
        value = float(stripped)
    except ValueError:
        return "text"
    if value.is_integer():
        return "integer"
    return "float"


def summarize_answer_types(answers: Iterable[str]) -> dict[str, int]:
    counter = Counter(answer_type(answer) for answer in answers)
    return dict(sorted(counter.items()))


def _extract_boxed_answers(text: str) -> list[str]:
    matches = list(BOXED_PATTERN.finditer(text))
    answers: list[str] = []
    for index, match in enumerate(matches):
        segment_start = match.end()
        segment_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        segment = text[segment_start:segment_end]
        candidate = _best_boxed_candidate(segment)
        if candidate:
            answers.append(candidate)
    return answers


def _best_boxed_candidate(segment: str) -> str:
    balanced = _extract_balanced_content(segment)
    last_brace = _truncate_at_last_brace(segment)

    candidates = [candidate for candidate in (balanced, last_brace) if candidate]
    if not candidates:
        return ""

    candidates.sort(key=lambda value: (len(value.strip()), value.strip()))
    return candidates[-1].strip()


def _extract_balanced_content(segment: str) -> str:
    depth = 1
    collected: list[str] = []
    for character in segment:
        if character == "{":
            depth += 1
            collected.append(character)
            continue
        if character == "}":
            depth -= 1
            if depth == 0:
                return "".join(collected).strip()
            collected.append(character)
            continue
        collected.append(character)
    return ""


def _truncate_at_last_brace(segment: str) -> str:
    if "}" not in segment:
        return segment.strip()
    return segment[: segment.rfind("}")].strip()