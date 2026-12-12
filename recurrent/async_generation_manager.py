"""Generation manager that converts recurrent conversations into PPO batches."""

from __future__ import annotations

import asyncio
import logging
from typing import Type

import numpy as np
import torch
from omegaconf import DictConfig
from tensordict import TensorDict
from transformers import PreTrainedTokenizerFast
from verl import DataProto
from verl.trainer.ppo.ray_trainer import _timer
from verl.workers.rollout.async_server import AsyncLLMServerManager

from .async_utils import ChatCompletionProxy, run_coroutine_in_chat_scheduler_loop
from .chat_template.utils import set_chat_template
from .interface import AsyncOutput, AsyncRAgent, RConfig
from .utils import create_position_ids, pad_tensor_list_to_length

logger = logging.getLogger(__name__)
_STARTING_MESSAGE = [{"role": "user", "content": "padding"}]
_WORKFLOW_KEYS = (
    "workflow/num_conv",
    "workflow/n_jump_back",
    "workflow/num_chunks",
    "workflow/n_challenge",
    "workflow/has_open_grounded_jump_back",
    "workflow/num_malformed",
    "workflow/chunks_viewed",
)


class AsyncLLMGenerationManager:
    """Run method-specific asynchronous rollouts and assemble trainable tokens."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast,
        async_server: AsyncLLMServerManager,
        config: RConfig,
        rollout_config: DictConfig,
        agent_cls: Type[AsyncRAgent],
    ) -> None:
        set_chat_template(tokenizer)
        self.tokenizer = tokenizer
        self.async_server = async_server
        self.config = config
        self.rollout_config = rollout_config
        if "generation" not in self.tokenizer.chat_template:
            raise ValueError("The tokenizer template must expose an assistant generation mask.")
        if not isinstance(self.async_server.chat_scheduler, ChatCompletionProxy):
            raise TypeError("The recurrent rollout requires ChatCompletionProxy.")
        self.agent = agent_cls(self.async_server.chat_scheduler, tokenizer, config, rollout_config)

    def run_llm_loop(
        self,
        gen_batch: DataProto,
        timing_raw: dict,
    ) -> tuple[DataProto, torch.BoolTensor, torch.LongTensor]:
        """Generate all recurrent trajectories in a trainer batch."""
        with _timer("mt_engine", timing_raw):
            self.async_server.wake_up()
            self.agent.start(gen_batch, timing_raw)
            if gen_batch.batch is None:
                gen_batch.batch = TensorDict({}, batch_size=(len(gen_batch),))
            gen_batch.batch["sample_index"] = torch.arange(len(gen_batch), dtype=torch.long)

        async def rollout_all():
            async def rollout_one(item):
                output = await self.agent.rollout(item)
                with _timer("mt_output", output.timing_raw):
                    output.batch = self.tokenize_output(output)
                return output

            return await asyncio.gather(*(rollout_one(item) for item in gen_batch))

        outputs = run_coroutine_in_chat_scheduler_loop(self.async_server, rollout_all())
        with _timer("mt_gather", timing_raw):
            generated = self.concat_output([output.batch for output in outputs])
            sample_index = torch.cat([output.sample_index for output in outputs])
            final_mask = torch.cat([output.final_mask for output in outputs])
            if int(final_mask.sum()) != len(gen_batch):
                raise RuntimeError("Every rollout must expose exactly one final turn.")
            timing_raw.update(self.agent.reduce_timings([output.timing_raw for output in outputs]))
            if generated.meta_info is None:
                generated.meta_info = {}
            generated.meta_info["metrics"] = self.agent.reduce_metrics([output.metrics for output in outputs])
            if generated.non_tensor_batch is None:
                generated.non_tensor_batch = {}

            for key in _WORKFLOW_KEYS:
                values: list[int] = []
                for output in outputs:
                    values.extend([int(output.metrics.get(key, 0))] * len(output.sample_index))
                generated.non_tensor_batch[key.replace("/", "_")] = np.asarray(values, dtype=np.int64)

        with _timer("mt_engine", timing_raw):
            self.agent.end()
            self.async_server.sleep()
        return generated, final_mask, sample_index

    def concat_output(self, batch_list: list[dict]) -> DataProto:
        """Pad and concatenate tokenized conversations from all rollouts."""
        if not batch_list:
            raise ValueError("At least one rollout batch is required.")
        starting = self.tokenizer.apply_chat_template(_STARTING_MESSAGE, add_generation_prompt=True)
        starting_length = len(starting)
        for index in range(starting_length):
            if batch_list[0]["responses"][0][index] != starting[index]:
                raise RuntimeError("The response prefix does not match the chat template.")

        concatenated = {
            key: np.concatenate([batch[key] for batch in batch_list], axis=0)
            for key in batch_list[0]
        }
        prompts, prompt_mask = pad_tensor_list_to_length(
            [torch.from_numpy(value) for value in concatenated["prompts"]],
            self.tokenizer.pad_token_id,
            left_pad=True,
            return_mask=True,
        )
        responses, response_attention = pad_tensor_list_to_length(
            [torch.from_numpy(value) for value in concatenated["responses"]],
            self.tokenizer.pad_token_id,
            left_pad=False,
            return_mask=True,
        )
        response_mask = pad_tensor_list_to_length(
            [torch.from_numpy(value) for value in concatenated["response_mask"]],
            0,
            left_pad=False,
        )
        responses = responses[:, starting_length:]
        response_attention = response_attention[:, starting_length:]
        response_mask = response_mask[:, starting_length:]
        trajectory_limit = int(getattr(self.config, "max_response_length", 8192))
        if responses.shape[1] > trajectory_limit:
            responses = responses[:, -trajectory_limit:]
            response_attention = response_attention[:, -trajectory_limit:]
            response_mask = response_mask[:, -trajectory_limit:]
        input_ids = torch.cat([prompts, responses], dim=1)
        attention_mask = torch.cat([prompt_mask, response_attention], dim=1)
        return DataProto(
            batch=TensorDict(
                {
                    "prompts": prompts,
                    "responses": responses,
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "position_ids": create_position_ids(attention_mask),
                    "response_mask": response_mask,
                },
                batch_size=len(prompts),
            )
        )

    def tokenize_output(self, output: AsyncOutput) -> dict[str, np.ndarray]:
        """Tokenize prompts and assistant messages while preserving loss masks."""

        def split_conversation(conversation):
            prompt_size = 2 if conversation[0]["role"] == "system" else 1
            prompts = conversation[:prompt_size]
            responses = conversation[prompt_size:]
            if not responses:
                raise ValueError("A recurrent conversation must contain an assistant response.")
            return prompts, _STARTING_MESSAGE + responses

        pairs = [split_conversation(conversation) for conversation in output.conversations]
        encoded_prompts = self.tokenizer.apply_chat_template(
            [prompt for prompt, _ in pairs],
            add_generation_prompt=True,
            return_tensors="np",
            padding="do_not_pad",
            return_dict=True,
        )
        encoded_responses = self.tokenizer.apply_chat_template(
            [response for _, response in pairs],
            add_generation_prompt=False,
            return_tensors="np",
            padding="do_not_pad",
            return_dict=True,
            return_assistant_tokens_mask=True,
        )

        def object_array(values):
            if len(values.shape) <= 1:
                return values
            result = np.empty(values.shape[0], dtype=object)
            result[:] = [value for value in values]
            return result

        return {
            "prompts": object_array(encoded_prompts["input_ids"]),
            "responses": object_array(encoded_responses["input_ids"]),
            "response_mask": object_array(encoded_responses["assistant_masks"]),
        }
