"""Trajectory reward used by VideoDoubt-o3 reinforcement learning."""

from __future__ import annotations

import re
from typing import Any


ANSWER_WEIGHT = 1.0
FORMAT_WEIGHT = 0.3
CHALLENGE_BONUS = 0.1
JUMP_BACK_BONUS = 0.1
TIMING_WEIGHT = 0.3

_ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.IGNORECASE | re.DOTALL)
_ANSWER_RE = re.compile(r"^ANSWER\s*:\s*(.+)$", re.IGNORECASE | re.DOTALL)
_JUMP_RE = re.compile(
    r'^JUMP_BACK\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*["\'](.*?)["\']\s*\)\s*$',
    re.IGNORECASE | re.DOTALL,
)
_OPEN_RE = re.compile(r"\[Open\]\s*(.*?)(?=\n\s*\[[A-Za-z]+\]|\Z)", re.IGNORECASE | re.DOTALL)


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "".join(_as_text(item) for item in value)
    if isinstance(value, dict):
        for key in ("content", "text", "response"):
            if key in value:
                return _as_text(value[key])
    return str(value)


def _option_letter(text: str) -> str:
    text = text.strip()
    patterns = (
        r"\b(?:option|answer)\s*:?\s*\(?([A-Z])\)?\b",
        r"^\s*\(?([A-Z])\)?(?:[.,:]|\s|$)",
        r"\b([A-Z])\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return ""


def _extract_actions(response: str) -> list[str]:
    return [match.strip() for match in _ACTION_RE.findall(response)]


def _extract_final_answer(actions: list[str]) -> str:
    if not actions:
        return ""
    match = _ANSWER_RE.match(actions[-1])
    return match.group(1).strip() if match else ""


def _well_formed_terminal_answer(response: str, actions: list[str]) -> bool:
    if not response or not actions or not _ANSWER_RE.match(actions[-1]):
        return False
    return bool(re.search(r"</action>\s*$", response, re.IGNORECASE))


def _has_challenge_before_answer(actions: list[str]) -> bool:
    if len(actions) < 2 or not _ANSWER_RE.match(actions[-1]):
        return False
    return any(action.strip().upper() == "CHALLENGE" for action in actions[:-1])


def _normalized_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 2 and token not in {"what", "when", "where", "which", "that", "this", "from"}
    }


def _query_matches_open_item(query: str, notes: str) -> bool:
    open_match = _OPEN_RE.search(notes)
    if not open_match:
        return False
    open_text = open_match.group(1).strip()
    if not open_text:
        return False
    if query.lower().strip() in open_text.lower():
        return True
    query_tokens = _normalized_tokens(query)
    open_tokens = _normalized_tokens(open_text)
    if not query_tokens:
        return False
    return len(query_tokens & open_tokens) / len(query_tokens) >= 0.35


def _has_open_grounded_jump_back(response: str) -> bool:
    # Each generated turn contains notes followed by one or more action tags.
    turn_pattern = re.compile(
        r"<notes>\s*(.*?)\s*</notes>\s*(.*?)(?=<think>|\Z)",
        re.IGNORECASE | re.DOTALL,
    )
    for notes, suffix in turn_pattern.findall(response):
        for action in _ACTION_RE.findall(suffix):
            jump = _JUMP_RE.match(action.strip())
            if not jump:
                continue
            start, end, query = float(jump.group(1)), float(jump.group(2)), jump.group(3).strip()
            if start < end and query and _query_matches_open_item(query, notes):
                return True
    return False


def _correct_answer(prediction: str, ground_truth: Any) -> bool:
    predicted_letter = _option_letter(prediction)
    target_letter = _option_letter(_as_text(ground_truth))
    if predicted_letter and target_letter:
        return predicted_letter == target_letter
    return prediction.strip().casefold() == _as_text(ground_truth).strip().casefold()


def _metadata_value(extra_info: dict[str, Any], metadata: dict[str, Any], key: str, default: Any = None) -> Any:
    aliases = (key, f"workflow_{key}")
    for alias in aliases:
        if alias in extra_info:
            return extra_info[alias]
        if alias in metadata:
            return metadata[alias]
    return default


def _forward_chunks(extra_info: dict[str, Any], metadata: dict[str, Any], response: str) -> int:
    explicit = _metadata_value(extra_info, metadata, "chunks_viewed", None)
    if explicit is not None:
        try:
            return max(0, int(explicit))
        except (TypeError, ValueError):
            pass
    return len(re.findall(r"\bCONTINUE\b", response, re.IGNORECASE)) + 1


def compute_score(
    data_source: str | None = None,
    solution_str: Any = None,
    ground_truth: Any = None,
    extra_info: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, float]:
    """Compute the composite trajectory reward reported in the paper.

    The complete reward is gated to zero unless the trajectory terminates with
    a well-formed answer. Behavior bonuses are awarded at most once. Timing
    compares forward-reading coverage and does not count revisited chunks.
    """

    del data_source
    response = _as_text(solution_str if solution_str is not None else kwargs.get("response", ""))
    extra_info = dict(extra_info or kwargs.get("extra_info") or {})
    metadata = dict(kwargs.get("metadata") or extra_info.get("metadata") or {})
    for key in (
        "chunks_viewed",
        "workflow_chunks_viewed",
        "has_open_grounded_jump_back",
        "workflow_has_open_grounded_jump_back",
        "teacher_chunks_viewed",
    ):
        if key in kwargs:
            extra_info[key] = kwargs[key]

    actions = _extract_actions(response)
    answer = _extract_final_answer(actions)
    format_ok = _well_formed_terminal_answer(response, actions)

    if not format_ok:
        return {
            "score": 0.0,
            "reward": 0.0,
            "answer_reward": 0.0,
            "format_reward": 0.0,
            "challenge_bonus": 0.0,
            "jump_back_bonus": 0.0,
            "timing_reward": 0.0,
            "timing_iou": 0.0,
        }

    correct = _correct_answer(answer, ground_truth)
    answer_reward = ANSWER_WEIGHT if correct else 0.0
    format_reward = FORMAT_WEIGHT
    challenge_bonus = CHALLENGE_BONUS if _has_challenge_before_answer(actions) else 0.0

    grounded_flag = _metadata_value(extra_info, metadata, "has_open_grounded_jump_back", None)
    if grounded_flag is None:
        grounded_flag = _has_open_grounded_jump_back(response)
    jump_back_bonus = JUMP_BACK_BONUS if bool(grounded_flag) else 0.0

    teacher_chunks = _metadata_value(extra_info, metadata, "teacher_chunks_viewed", 0)
    try:
        teacher_chunks = max(0, int(teacher_chunks))
    except (TypeError, ValueError):
        teacher_chunks = 0
    agent_chunks = _forward_chunks(extra_info, metadata, response)

    if correct and teacher_chunks > 0 and agent_chunks > 0:
        timing_iou = min(agent_chunks, teacher_chunks) / max(agent_chunks, teacher_chunks)
    else:
        timing_iou = 0.0
    timing_reward = TIMING_WEIGHT * timing_iou

    total = answer_reward + format_reward + challenge_bonus + jump_back_bonus + timing_reward
    return {
        "score": float(total),
        "reward": float(total),
        "answer_reward": float(answer_reward),
        "format_reward": float(format_reward),
        "challenge_bonus": float(challenge_bonus),
        "jump_back_bonus": float(jump_back_bonus),
        "timing_reward": float(timing_reward),
        "timing_iou": float(timing_iou),
    }
