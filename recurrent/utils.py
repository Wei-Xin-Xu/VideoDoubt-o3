"""Tensor and message helpers for recurrent VideoDoubt-o3 rollouts."""

from __future__ import annotations

from typing import Any

import torch


def pad_tensor_list_to_length(
    tensors: list[torch.Tensor],
    pad_token_id: int,
    max_length: int | None = None,
    left_pad: bool = True,
    return_mask: bool = False,
):
    """Pad one-dimensional tensors to a common length."""
    if not tensors:
        raise ValueError("At least one tensor is required.")
    observed = max(tensor.numel() for tensor in tensors)
    target = max(observed, max_length or 0)
    padded = torch.full((len(tensors), target), pad_token_id, dtype=tensors[0].dtype)
    mask = torch.zeros((len(tensors), target), dtype=torch.bool)
    for index, tensor in enumerate(tensors):
        length = tensor.numel()
        if left_pad:
            padded[index, target - length :] = tensor
            mask[index, target - length :] = True
        else:
            padded[index, :length] = tensor
            mask[index, :length] = True
    return (padded, mask) if return_mask else padded


def create_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """Create monotonically increasing position identifiers for non-padding tokens."""
    return torch.clamp_min(torch.cumsum(attention_mask, dim=1) - 1, min=0)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def msg(choice: Any) -> dict[str, Any]:
    """Convert one completion choice into a chat-template message."""
    message = _field(choice, "message", {})
    stop_reason = _field(choice, "stop_reason", "")
    content = _field(message, "content", "") or ""
    if isinstance(stop_reason, str):
        content += stop_reason
    return {
        "role": _field(message, "role", "assistant"),
        "content": content,
        "finished": _field(choice, "finish_reason", "") == "stop",
    }
