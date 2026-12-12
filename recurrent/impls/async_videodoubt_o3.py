"""Asynchronous recurrent video agent used for VideoDoubt-o3 RL rollouts.

The agent reads unseen chunks in temporal order, maintains compact structured
memory, revisits a previous interval when a live open question requires visual
verification, and performs a terminal self-challenge before answering.
"""
import asyncio
import base64
import concurrent.futures
import json
import logging
import os
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Union
from uuid import uuid4

import torch
from omegaconf import DictConfig
from transformers import PreTrainedTokenizer, ProcessorMixin
from typing_extensions import override

from recurrent.async_utils import ChatCompletionProxy
from recurrent.interface import AsyncOutput, AsyncRAgent, RConfig, RDataset, RRegister
from recurrent.utils import msg
from verl.protocol import DataProtoItem

try:
    from verl.trainer.ppo.ray_trainer import _timer
except ImportError:
    from contextlib import contextmanager

    @contextmanager
    def _timer(name, timing_raw):
        import time
        start = time.time()
        yield
        timing_raw[name] = timing_raw.get(name, 0) + time.time() - start


logger = logging.getLogger(__name__)
logger.setLevel("INFO")

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]

def _resolve_video_path(video_path: str) -> str:
    path = Path(video_path).expanduser()
    return str(path if path.is_absolute() else (_PACKAGE_ROOT / path).resolve())

# Shared thread pool for CPU-heavy decord decode subprocess dispatch, sized for
# many concurrent rollouts.
_FRAME_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=64)

SYSTEM_PROMPT_PATH = str(_PACKAGE_ROOT / "prompts" / "system_prompt.txt")


def _load_system_prompt() -> str:
    with open(SYSTEM_PROMPT_PATH) as f:
        return f.read()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class VideoDoubtO3Config(RConfig):
    """Configuration for the method-specific recurrent rollout."""

    max_turn_tokens: int = 1024
    max_final_response_length: int = 1024
    max_response_length: int = 8192
    max_turns: Optional[int] = None
    max_chunks: Optional[int] = None
    video_fps: float = 1.0
    max_frames_per_chunk: int = 20
    max_pixels: int = 200704


# Response parsing for the published reasoning, memory, and action grammar.
_JUMP_BACK_RE = re.compile(
    r'JUMP_BACK\s*\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*["\']?(.*?)["\']?\s*\)', re.DOTALL,
)


def _parse_response(text: str) -> Dict[str, Any]:
    """Parse one generated turn and enforce the published action grammar."""
    result: Dict[str, Any] = {
        "think": None,
        "notes": None,
        "answer": None,
        "jb_start": None,
        "jb_end": None,
        "jb_query": None,
        "action": "unknown",
    }

    think_match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    notes_match = re.search(r"<notes>(.*?)</notes>", text, re.DOTALL)
    if think_match:
        result["think"] = think_match.group(1).strip()
    if notes_match:
        result["notes"] = notes_match.group(1).strip()

    # Exactly one action per turn. Responses that stack several action tags are
    # treated as malformed so that none of them is executed.
    action_blocks = [block.strip() for block in re.findall(r"<action>(.*?)</action>", text, re.DOTALL)]
    if len(action_blocks) != 1:
        result["action"] = "malformed"
        return result

    action_text = action_blocks[0]
    answer_match = re.fullmatch(r"ANSWER\s*:?\s*(.+)", action_text, re.DOTALL | re.IGNORECASE)
    jump_match = _JUMP_BACK_RE.fullmatch(action_text)
    if answer_match:
        result["answer"] = answer_match.group(1).strip()
        result["action"] = "answer"
    elif jump_match:
        result["jb_start"] = float(jump_match.group(1))
        result["jb_end"] = float(jump_match.group(2))
        result["jb_query"] = jump_match.group(3).strip()
        result["action"] = "jump_back"
    elif action_text.upper() == "CHALLENGE":
        result["action"] = "challenge"
    elif action_text.upper() == "CONTINUE":
        result["action"] = "continue"
    else:
        result["action"] = "malformed"
    return result


def _challenge_verdict_passed(think: str) -> bool:
    """A challenge passes when its reasoning reports no remaining flaw."""
    text = (think or "").lower()
    if re.search(r"\bverdict\s*:?\s*pass\b", text):
        return True
    return any(phrase in text for phrase in ("no flaw", "no contradiction", "cannot find", "no remaining"))


def _jump_query_is_open_grounded(query: str, notes: str) -> bool:
    open_match = re.search(r"\[Open\]\s*(.*?)(?=\n\s*\[[A-Za-z]+\]|\Z)", notes, re.DOTALL | re.IGNORECASE)
    if not query or not open_match:
        return False
    open_text = open_match.group(1).strip().lower()
    query_text = query.strip().lower()
    if query_text in open_text:
        return True
    query_tokens = {token for token in re.findall(r"[a-z0-9]+", query_text) if len(token) > 2}
    open_tokens = set(re.findall(r"[a-z0-9]+", open_text))
    return bool(query_tokens) and len(query_tokens & open_tokens) / len(query_tokens) >= 0.35


# Per-turn prompt shared by RL rollouts and the turn-level SFT data.
TURN_TEMPLATE = """Question: {question}

Current notes:
{notes}

You are now viewing {scene_label} ({start_time:.1f}s - {end_time:.1f}s).{rewatch_hint}{challenge_hint}{last_scene_hint}"""

FORCE_TEMPLATE = """Question: {question}

Current notes:
{notes}

You have watched the video. Do a final self-challenge and then give your answer.
Output <action>ANSWER: X</action> with the final answer now."""

EMPTY_NOTES = (
    "[Entities] (none yet)\n\n"
    "[Timeline] (none yet)\n\n"
    "[Evidence] (none yet)\n\n"
    "[Open] (none yet)"
)


# Frame decoding runs in a short-lived subprocess to bound native decoder state.
_DECODE_SUBPROCESS_CODE = r"""
import sys, os, base64, json, math, gc
from io import BytesIO

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "DECORD_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import decord
from PIL import Image

decord.bridge.set_bridge("native")


def _smart_resize(h, w, factor=28, min_pixels=28 * 28, max_pixels=448 * 448, max_side=448):
    scale = min(1.0, max_side / max(h, w), math.sqrt(max_pixels / (h * w)))
    h_bar = max(factor, math.floor(h * scale / factor) * factor)
    w_bar = max(factor, math.floor(w * scale / factor) * factor)
    if h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / max(h_bar * w_bar, 1))
        h_bar = min(max_side, max(factor, math.ceil(h_bar * beta / factor) * factor))
        w_bar = min(max_side, max(factor, math.ceil(w_bar * beta / factor) * factor))
    return h_bar, w_bar


def _decode(video_path, start_time, end_time, fps, max_frames, max_pixels):
    vr = decord.VideoReader(video_path, num_threads=1)
    total = len(vr)
    avg_fps = float(vr.get_avg_fps()) or 25.0

    start_f = max(0, int(round(start_time * avg_fps)))
    end_f = min(total, int(round(end_time * avg_fps))) if end_time and end_time > 0 else total
    if end_f <= start_f:
        end_f = min(total, start_f + 1)

    duration = (end_f - start_f) / avg_fps
    n_target = int(round(duration * fps))
    n_target = max(2, min(max_frames, n_target))
    if (end_f - start_f) < n_target:
        n_target = max(1, end_f - start_f)

    if n_target == 1:
        idx = [start_f]
    else:
        idx = [start_f + int(round(i * (end_f - start_f - 1) / (n_target - 1)))
               for i in range(n_target)]
    idx = [min(max(0, i), total - 1) for i in idx]

    batch = vr.get_batch(idx).asnumpy()
    del vr

    _, H, W, _ = batch.shape
    rh, rw = _smart_resize(H, W, factor=28, max_pixels=max_pixels)

    frames_b64 = []
    for i in range(batch.shape[0]):
        img = Image.fromarray(batch[i])
        if (img.height, img.width) != (rh, rw):
            img = img.resize((rw, rh), Image.BICUBIC)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=80)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        frames_b64.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })
        buf.close()
        img.close()
    del batch
    return frames_b64


def main():
    args = json.loads(sys.argv[1])
    out = {"success": False, "frames": [], "error": None}
    try:
        out["frames"] = _decode(**args)
        out["success"] = True
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()
    gc.collect()


if __name__ == "__main__":
    main()
"""


def _decode_frames_decord_subprocess(
    video_path: str, start_time: float, end_time: float,
    fps: int = 1, max_frames: int = 20, max_pixels: int = 200704,
) -> List[Dict]:
    """Decode one interval in a short-lived subprocess; return no frames on failure."""
    import subprocess
    import sys

    video_path = _resolve_video_path(video_path)

    args_json = json.dumps({
        "video_path": video_path,
        "start_time": float(start_time),
        "end_time": float(end_time),
        "fps": int(fps),
        "max_frames": int(max_frames),
        "max_pixels": int(max_pixels),
    })

    try:
        result = subprocess.run(
            [sys.executable, "-c", _DECODE_SUBPROCESS_CODE, args_json],
            capture_output=True, text=True, timeout=120,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "DECORD_NUM_THREADS": "1",
            },
        )
        if result.returncode != 0:
            logger.warning("Frame decoding failed for the requested interval.")
            return []
        parsed = json.loads(result.stdout.strip())
        if parsed.get("success"):
            return parsed["frames"]
        logger.warning("Frame decoding returned no usable frames.")
        return []
    except subprocess.TimeoutExpired:
        logger.warning("Frame decoding exceeded the time limit.")
        return []
    except Exception:
        logger.warning("Frame decoding failed for the requested interval.")
        return []


# Duration-adaptive chunking shared by data construction, training, and inference.
_CHUNK_DURATION_RULES = [
    (30, 10),
    (120, 15),
    (300, 20),
    (900, 30),
    (float("inf"), 45),
]


def _get_chunk_duration(video_length: float) -> float:
    for max_len, chunk_dur in _CHUNK_DURATION_RULES:
        if video_length < max_len:
            return chunk_dur
    return _CHUNK_DURATION_RULES[-1][1]


def _split_video_by_duration(video_length: float, min_last_chunk: float = 3.0) -> List[Dict[str, float]]:
    if video_length <= 0:
        return []
    chunk_duration = _get_chunk_duration(video_length)
    chunks = []
    t = 0.0
    while t < video_length:
        end = min(t + chunk_duration, video_length)
        chunks.append({"start_time": round(t, 2), "end_time": round(end, 2)})
        t = end
    if len(chunks) >= 2:
        last = chunks[-1]
        if (last["end_time"] - last["start_time"]) < min_last_chunk:
            chunks[-2]["end_time"] = last["end_time"]
            chunks.pop()
    if len(chunks) == 1 and video_length > 5.0:
        mid = round(video_length / 2, 2)
        chunks = [
            {"start_time": 0.0, "end_time": mid},
            {"start_time": mid, "end_time": round(video_length, 2)},
        ]
    return chunks


def _compute_chunk_boundaries_from_video(video_path: str) -> List[Dict[str, float]]:
    """Derive complete chunk boundaries from the local video's duration."""
    real_path = _resolve_video_path(video_path)
    try:
        import decord

        reader = decord.VideoReader(real_path)
        video_length = len(reader) / reader.get_avg_fps()
    except Exception:
        logger.warning("Unable to derive chunk boundaries from the local video.")
        return []
    return _split_video_by_duration(video_length)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class VideoDoubtO3Dataset(RDataset):
    """Dataset for VideoDoubt-o3 RL training.

    Reads parquet with columns: prompt, videos, extra_info, reward_model.
    extra_info contains: question, answer, options, n_options, video_path,
    chunk_boundaries, num_chunks, teacher_chunks_viewed, sample_id.
    """

    def __init__(
        self,
        recurrent_config: VideoDoubtO3Config,
        data_files: Union[str, List[str]],
        tokenizer: PreTrainedTokenizer,
        data_config: DictConfig,
        processor: Optional[ProcessorMixin] = None,
    ):
        self.agent_config = recurrent_config
        super().__init__(
            recurrent_config=recurrent_config,
            data_files=data_files,
            tokenizer=tokenizer,
            data_config=data_config,
            processor=processor,
        )

    @override
    def __getitem__(self, item):
        row_dict: dict = self.dataframe[item]

        extra_info = row_dict.get("extra_info", {})
        if isinstance(extra_info, str):
            extra_info = json.loads(extra_info)

        question = extra_info.get("question", "")
        video_path = extra_info.get("video_path", "")
        chunk_boundaries = extra_info.get("chunk_boundaries", [])
        options = extra_info.get("options", None)
        n_options = int(extra_info.get("n_options", 4) or 4)
        teacher_chunks_viewed = int(extra_info.get("teacher_chunks_viewed", -1) or -1)
        sample_id = extra_info.get("sample_id", "")

        prompt = row_dict.get("prompt", [])
        if isinstance(prompt, str):
            prompt = json.loads(prompt)
        if not chunk_boundaries:
            for msg_item in prompt:
                if isinstance(msg_item, dict) and "chunk_boundaries" in msg_item:
                    chunk_boundaries = msg_item["chunk_boundaries"]
                    break

        # Recompute the deterministic schedule from video duration when possible.
        fresh_chunk_boundaries = _compute_chunk_boundaries_from_video(video_path)
        if fresh_chunk_boundaries:
            chunk_boundaries = fresh_chunk_boundaries

        _max_chunks = self.agent_config.max_chunks
        if _max_chunks is not None and len(chunk_boundaries) > _max_chunks:
            chunk_boundaries = chunk_boundaries[: _max_chunks]

        # Build the full question text (with MCQ options appended, if any) once
        # here so the agent doesn't need to re-derive it per turn.
        full_question = question
        if options is not None and len(options) > 0:
            opts_text = "\n".join(str(o) for o in options)
            full_question = f"{question}\n{opts_text}"

        row_dict["question"] = full_question
        row_dict["video_path"] = video_path
        row_dict["chunk_boundaries"] = json.dumps(chunk_boundaries)
        row_dict["num_chunks"] = len(chunk_boundaries)
        row_dict["n_options"] = n_options
        row_dict["teacher_chunks_viewed"] = teacher_chunks_viewed
        row_dict["sample_id"] = sample_id
        row_dict["index"] = extra_info.get("index", 0)
        row_dict["sample_uuid"] = str(uuid4())

        return row_dict

    @override
    def get_bactch_keys(self) -> Tuple[List[str], List[str]]:
        return [], [
            "question",
            "video_path",
            "chunk_boundaries",
            "num_chunks",
            "n_options",
            "teacher_chunks_viewed",
            "sample_id",
        ]

    def get_batch_keys(self) -> Tuple[List[str], List[str]]:
        return self.get_bactch_keys()


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class AsyncVideoDoubtO3(AsyncRAgent):
    """Sequential VideoDoubt-o3 agent used for trajectory-level RL rollouts."""

    _system_prompt: ClassVar[Optional[str]] = None

    def __init__(self, proxy: ChatCompletionProxy, tokenizer: PreTrainedTokenizer,
                 config: VideoDoubtO3Config, rollout_config: DictConfig):
        super().__init__(proxy, tokenizer, config, rollout_config)
        if AsyncVideoDoubtO3._system_prompt is None:
            AsyncVideoDoubtO3._system_prompt = _load_system_prompt()
        self.system_prompt = AsyncVideoDoubtO3._system_prompt

    @override
    async def rollout(self, gen_item: DataProtoItem) -> AsyncOutput:
        timing_raw = {}
        sample_index_val = gen_item.batch["sample_index"].item()
        conversations = []

        with _timer("mt_mics", timing_raw):
            question = gen_item.non_tensor_batch["question"]
            video_path = gen_item.non_tensor_batch["video_path"]
            chunk_boundaries = json.loads(gen_item.non_tensor_batch["chunk_boundaries"])
            num_chunks = len(chunk_boundaries)
            video_length = chunk_boundaries[-1]["end_time"] if chunk_boundaries else 0.0

        kwargs = self.sampling_params(gen_item.meta_info)
        kwargs["max_completion_tokens"] = self.config.max_turn_tokens

        cursor = 0
        frontier = 0
        is_rewatch_turn = False
        rewatch_start = rewatch_end = None
        jumped_regions: set = set()
        # A passing CHALLENGE unlocks ANSWER for the immediately following turn,
        # which reuses the same visual observation.
        challenge_pending = False
        n_jump_back = 0
        n_challenge = 0
        has_open_grounded_jump_back = False
        num_malformed = 0
        chunks_viewed = 0  # max forward frontier reached (rewatch excluded)
        did_answer = False

        notes_text = EMPTY_NOTES
        max_frames = self.config.max_frames_per_chunk
        max_pixels = self.config.max_pixels
        fps = self.config.video_fps

        # An optional strict cap is supported; otherwise use a generous safety cap.
        configured_max_turns = self.config.max_turns
        max_turns = (configured_max_turns if configured_max_turns is not None
                     else max(num_chunks * 10, 200))
        turn = 0

        while turn < max_turns:
            turn += 1

            if is_rewatch_turn:
                start_time, end_time = rewatch_start, rewatch_end
                scene_label = f"Re-view ({start_time:.1f}s-{end_time:.1f}s)"
                is_last = False
            else:
                if cursor >= num_chunks:
                    break
                if cursor > frontier:
                    frontier = cursor
                start_time = chunk_boundaries[cursor]["start_time"]
                end_time = chunk_boundaries[cursor]["end_time"]
                scene_label = f"Scene {cursor + 1}/{num_chunks}"
                is_last = cursor >= num_chunks - 1

            with _timer("mt_mics", timing_raw):
                rewatch_hint = " [JUMP_BACK re-view at 1x]" if is_rewatch_turn else ""
                challenge_hint = (
                    "\nYour previous CHALLENGE passed; you may ANSWER now."
                    if challenge_pending
                    else ""
                )
                last_hint = (
                    "\nThis is the LAST segment. You MUST CHALLENGE now "
                    "(or ANSWER if your previous CHALLENGE passed)."
                    if is_last
                    else ""
                )
                turn_text = TURN_TEMPLATE.format(
                    question=question,
                    notes=notes_text,
                    scene_label=scene_label,
                    start_time=start_time,
                    end_time=end_time,
                    rewatch_hint=rewatch_hint,
                    challenge_hint=challenge_hint,
                    last_scene_hint=last_hint,
                )

                loop = asyncio.get_event_loop()
                frame_content = await loop.run_in_executor(
                    _FRAME_EXECUTOR, _decode_frames_decord_subprocess,
                    video_path, start_time, end_time, fps, max_frames, max_pixels,
                )

                if frame_content:
                    user_content = frame_content + [{"type": "text", "text": turn_text}]
                else:
                    user_content = turn_text

                conversation = [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_content},
                ]

            if not frame_content:
                # Frame extraction failed for this range — skip the turn without
                # penalizing the trajectory (same fallback as the eval script).
                if is_rewatch_turn:
                    cursor = frontier + 1
                    is_rewatch_turn = False
                else:
                    cursor += 1
                continue

            with _timer("mt_async_gen", timing_raw):
                completions, err = await self.proxy.get_chat_completions(
                    messages=conversation, **kwargs,
                )
                if err:
                    logger.warning("Generation failed for one rollout turn.")
                    if is_rewatch_turn:
                        cursor = frontier + 1
                        is_rewatch_turn = False
                    else:
                        cursor += 1
                    continue

            with _timer("mt_mics", timing_raw):
                choice = completions.choices[0]
                response_text = choice.message.content or ""
                parsed = _parse_response(response_text)

                if parsed["action"] == "malformed":
                    num_malformed += 1

                text_conversation = [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": turn_text},
                ]
                text_conversation.append(msg(choice))
                conversations.append(text_conversation)

                if parsed.get("notes"):
                    notes_text = parsed["notes"]

                if sample_index_val == 0:
                    logger.info(f"[VideoDoubt-o3] {scene_label} ({start_time:.1f}s-{end_time:.1f}s) "
                                f"-> {parsed['action']}")

                # Execute the published action protocol.
                if parsed["action"] == "answer":
                    did_answer = True
                    chunks_viewed = max(chunks_viewed, frontier + 1)
                    break

                if parsed["action"] == "challenge":
                    n_challenge += 1
                    # The verdict decides whether ANSWER becomes available at the
                    # next turn; the observation is left unchanged either way.
                    challenge_pending = _challenge_verdict_passed(parsed.get("think"))
                    if is_rewatch_turn:
                        cursor = frontier + 1
                        is_rewatch_turn = False
                    continue

                if parsed["action"] == "jump_back":
                    challenge_pending = False
                    jb_s, jb_e = parsed.get("jb_start"), parsed.get("jb_end")
                    query = parsed.get("jb_query") or ""
                    if jb_s is not None:
                        jb_s = min(max(0.0, jb_s), video_length)
                    if jb_e is not None:
                        jb_e = min(max(0.0, jb_e), video_length)
                    region = (
                        (int(round(jb_s)), int(round(jb_e)))
                        if jb_s is not None and jb_e is not None and jb_e > jb_s
                        else None
                    )
                    grounded = _jump_query_is_open_grounded(query, notes_text)
                    observed_end = chunk_boundaries[frontier]["end_time"] if chunk_boundaries else 0.0
                    previously_observed = jb_e is not None and jb_e <= observed_end + 1e-6
                    if (
                        region is not None
                        and grounded
                        and previously_observed
                        and not is_rewatch_turn
                        and region not in jumped_regions
                    ):
                        jumped_regions.add(region)
                        n_jump_back += 1
                        has_open_grounded_jump_back = True
                        rewatch_start, rewatch_end = jb_s, jb_e
                        is_rewatch_turn = True
                    elif is_rewatch_turn:
                        cursor = frontier + 1
                        is_rewatch_turn = False
                    else:
                        cursor += 1
                    continue

                # CONTINUE, unknown, and malformed actions advance the frontier.
                challenge_pending = False
                if is_rewatch_turn:
                    cursor = frontier + 1
                    is_rewatch_turn = False
                else:
                    cursor += 1
                chunks_viewed = max(chunks_viewed, cursor)

        # If no natural ANSWER, force one final turn (same fallback as eval script).
        if not did_answer and conversations:
            with _timer("mt_mics", timing_raw):
                final_text = FORCE_TEMPLATE.format(question=question, notes=notes_text)
                conversation = [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": final_text},
                ]
                kwargs["max_completion_tokens"] = self.config.max_final_response_length

            with _timer("mt_async_gen", timing_raw):
                completions, err = await self.proxy.get_chat_completions(
                    messages=conversation, **kwargs,
                )

            with _timer("mt_mics", timing_raw):
                if not err:
                    choice = completions.choices[0]
                    response_text = choice.message.content or ""
                    parsed = _parse_response(response_text)
                    if parsed["action"] == "answer":
                        did_answer = True
                    elif parsed["action"] == "challenge":
                        n_challenge += 1
                    elif parsed["action"] == "malformed":
                        num_malformed += 1
                    text_conversation = [
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": final_text},
                    ]
                    text_conversation.append(msg(choice))
                    conversations.append(text_conversation)
                    chunks_viewed = max(chunks_viewed, frontier + 1)

        with _timer("mt_mics", timing_raw):
            n_convs = len(conversations)
            sample_index = torch.full((n_convs,), sample_index_val, dtype=torch.long)
            final_mask = torch.full((n_convs,), False, dtype=torch.bool)
            if n_convs > 0:
                final_mask[-1] = True

        metrics = {
            "workflow/num_conv": n_convs,
            "workflow/n_jump_back": n_jump_back,
            "workflow/n_challenge": n_challenge,
            "workflow/has_open_grounded_jump_back": int(has_open_grounded_jump_back),
            "workflow/num_chunks": num_chunks,
            "workflow/num_malformed": num_malformed,
            "workflow/chunks_viewed": min(chunks_viewed, num_chunks),
        }

        return AsyncOutput(conversations, sample_index, final_mask, timing_raw, metrics)


# Register for the recurrent framework
REGISTER = RRegister(
    config_cls=VideoDoubtO3Config,
    dataset_cls=VideoDoubtO3Dataset,
    agent_cls=AsyncVideoDoubtO3,
)
