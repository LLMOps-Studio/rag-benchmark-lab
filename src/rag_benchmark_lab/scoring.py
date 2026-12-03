"""Configurable scorers for /batch-evaluate.

Each scorer compares one model answer with the expected output of one
dataset item and returns True (pass) or False (fail). The scorer is chosen
per request, so the same endpoint serves extraction, classification and
free-text QA datasets.
"""

import json
import re
from typing import Literal

from pydantic import BaseModel, model_validator

ScorerName = Literal["contains", "exact", "label_set", "regex", "json_field"]


class ScorerConfig(BaseModel):
    """Scorer choice and its options.

    - ``contains``: the expected output occurs in the answer (case-insensitive).
    - ``exact``: the answer equals the expected output after trimming
      whitespace (case-insensitive).
    - ``label_set``: the expected label occurs in the answer and no other
      label from ``labels`` occurs (case-insensitive, whole words).
    - ``regex``: ``pattern`` matches the answer. If ``pattern`` is empty,
      the expected output is used as the pattern.
    - ``json_field``: the answer parses as a JSON object and ``field``
      equals the expected output (compared as strings).
    """

    name: ScorerName = "contains"
    labels: list[str] = []
    pattern: str = ""
    field: str = ""

    @model_validator(mode="after")
    def _check_options(self) -> "ScorerConfig":
        if self.name == "label_set" and not self.labels:
            raise ValueError("scorer 'label_set' needs a non-empty 'labels' list")
        if self.name == "json_field" and not self.field:
            raise ValueError("scorer 'json_field' needs 'field'")
        if self.name == "regex" and self.pattern:
            try:
                re.compile(self.pattern)
            except re.error as e:
                raise ValueError(f"invalid regex pattern: {e}") from e
        return self


def _has_word(text: str, word: str) -> bool:
    return (
        re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE) is not None
    )


def _extract_json_object(answer: str) -> dict | None:
    """Return the first JSON object in the answer, also inside a code fence."""
    start = answer.find("{")
    end = answer.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(answer[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def score(answer: str, expected: str, config: ScorerConfig) -> bool:
    """Return True if the answer passes the configured check."""
    if config.name == "contains":
        return expected.strip().lower() in answer.lower()

    if config.name == "exact":
        return answer.strip().lower() == expected.strip().lower()

    if config.name == "label_set":
        if not _has_word(answer, expected.strip()):
            return False
        others = [
            label
            for label in config.labels
            if label.lower() != expected.strip().lower()
        ]
        return not any(_has_word(answer, label) for label in others)

    if config.name == "regex":
        pattern = config.pattern or expected
        try:
            return re.search(pattern, answer) is not None
        except re.error:
            return False

    # json_field
    obj = _extract_json_object(answer)
    if obj is None or config.field not in obj:
        return False
    return str(obj[config.field]).strip().lower() == expected.strip().lower()
