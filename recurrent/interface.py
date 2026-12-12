"""Minimal recurrent-rollout interfaces required by VideoDoubt-o3."""

from __future__ import annotations

import importlib.util
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Type
from uuid import uuid4

import numpy as np
from omegaconf import DictConfig
from transformers import PreTrainedTokenizer, ProcessorMixin
from verl.protocol import DataProto, DataProtoItem
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn


@dataclass
class RConfig:
    """Base configuration for a recurrent rollout agent."""


class RDataset(RLHFDataset):
    """Parquet-backed dataset interface used by the recurrent trainer."""

    def __init__(
        self,
        recurrent_config: RConfig,
        data_files: str | list[str],
        tokenizer: PreTrainedTokenizer,
        data_config: DictConfig,
        processor: Optional[ProcessorMixin] = None,
    ) -> None:
        self.recurrent_config = recurrent_config
        super().__init__(data_files=data_files, tokenizer=tokenizer, config=data_config, processor=processor)

    def __getitem__(self, item: int) -> dict[str, Any]:
        try:
            row = dict(self.dataframe[item])
        except Exception:
            row = dict(self.dataframe.iloc[item])
        row["sample_uuid"] = uuid4().hex
        return row

    def get_bactch_keys(self) -> tuple[list[str], list[str]]:
        """Return tensor and non-tensor fields consumed before rollout.

        The method name preserves the recurrent trainer API used for the
        reported experiments.
        """
        return ["input_ids", "attention_mask", "position_ids"], []

    def get_batch_keys(self) -> tuple[list[str], list[str]]:
        """Correctly spelled alias for integrations that use the public name."""
        return self.get_bactch_keys()

    @staticmethod
    def get_collate_fn():
        return collate_fn


class AsyncOutput:
    """Container returned by one asynchronous recurrent rollout."""

    def __init__(
        self,
        conversations: list[list[dict[str, Any]]],
        sample_index: Any,
        final_mask: Any,
        timing_raw: dict[str, float],
        metrics: Optional[dict[str, float]] = None,
    ) -> None:
        self.conversations = conversations
        self.sample_index = sample_index
        self.final_mask = final_mask
        self.timing_raw = timing_raw
        self.metrics = dict(metrics or {})
        self.metrics.setdefault("workflow/num_conv", len(conversations))
        self.batch = None


class AsyncRAgent(ABC):
    """Interface for an asynchronous recurrent rollout agent."""

    def __init__(self, proxy: Any, tokenizer: PreTrainedTokenizer, config: RConfig, rollout_config: DictConfig):
        self.proxy = proxy
        self.tokenizer = tokenizer
        self.config = config
        self.rollout_config = rollout_config
        self.timing_raw: dict[str, float] = {}

    def start(self, gen_batch: DataProto, timing_raw: dict[str, float]) -> None:
        del gen_batch
        self.timing_raw = timing_raw

    def end(self) -> None:
        self.timing_raw = {}

    @abstractmethod
    async def rollout(self, gen_item: DataProtoItem) -> AsyncOutput:
        raise NotImplementedError

    def sampling_params(self, meta_info: dict[str, Any]) -> dict[str, Any]:
        params = {
            "n": 1,
            "temperature": self.rollout_config.temperature,
            "top_p": self.rollout_config.top_p,
        }
        if not meta_info.get("do_sample", True):
            params.update({"best_of": 1, "top_p": 1.0, "min_p": 0.0, "temperature": 0, "n": 1})
        elif meta_info.get("validate", False):
            params.update(
                {
                    "top_p": self.rollout_config.val_kwargs.top_p,
                    "temperature": self.rollout_config.val_kwargs.temperature,
                    "n": 1,
                }
            )
        return params

    @staticmethod
    def reduce_timings(timing_raws: list[dict[str, float]]) -> dict[str, float]:
        if not timing_raws:
            return {}
        reduced: dict[str, float] = {}
        for key in timing_raws[0]:
            values = [timing.get(key, 0.0) for timing in timing_raws]
            reduced[key] = float(np.mean(values) if "async" in key else np.sum(values))
        return reduced

    @staticmethod
    def reduce_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
        if not metrics:
            return {}
        reduced: dict[str, float] = {}
        for key in metrics[0]:
            values = [metric.get(key, 0.0) for metric in metrics]
            reduced[f"{key}_mean"] = float(np.mean(values))
            reduced[f"{key}_min"] = float(np.min(values))
            reduced[f"{key}_max"] = float(np.max(values))
        return reduced


@dataclass
class RRegister:
    """Registration record loaded by the recurrent trainer."""

    config_cls: Type[RConfig]
    dataset_cls: Type[RDataset]
    agent_cls: Type[AsyncRAgent]

    @classmethod
    def from_filename(cls, file_path: str, object_name: str) -> "RRegister":
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError("The recurrent implementation file was not found.")
        spec = importlib.util.spec_from_file_location("videodoubt_o3_recurrent_impl", path)
        if spec is None or spec.loader is None:
            raise ImportError("Unable to load the recurrent implementation.")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        value = getattr(module, object_name, None)
        if not isinstance(value, cls):
            raise TypeError("The recurrent registration object has an incompatible type.")
        return value
