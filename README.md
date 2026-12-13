<h1 align="center">VideoDoubt-o3（AAAI 2027）</h1>
<p align="center"><strong>Doubt-Driven Agentic Reasoning for Active Evidence Seeking in Long Video Understanding</strong></p>
<p align="center"><a href="#news">📰 News</a> · <a href="#overview">🔎 Overview</a> · <a href="#getting-started">🚀 Getting Started</a> · <a href="#training">🛠️ Training</a> · <a href="#reward-and-action-protocol">🎯 Reward</a> · <a href="#citation">📖 Citation</a></p>

## News

- **2026-11-30:** 🔥 **Paper Accepted:** Our paper *VideoDoubt-o3* has been accepted to the **AAAI 2027 Main Technical Track**! Explore the [framework](#overview) and [training code](#training).

## Overview

A long video may show the clue needed to answer a question only once. VideoDoubt-o3 reads video segments in order, keeps track of what remains unknown, and can return to a previously viewed interval to check a specific detail. It builds on [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct).

[![VideoDoubt-o3 framework: the agent revisits a food hygiene sign to check which score is circled, updates its memory, and answers after verifying the evidence.](assets/framework.png)](assets/framework.png)

| Signal | How the agent uses it |
| --- | --- |
| Structured memory | Rewrites four fields after an observation: **Entities**, **Timeline**, **Evidence**, and **Open** questions. |
| `JUMP_BACK` | Revisits an observed interval to resolve a live question rather than repeating a full scan. |
| `CHALLENGE` | Checks a draft against the evidence. A failed check allows more viewing; after a pass, the normal protocol generates `ANSWER` in a separate model call. |

This repository contains the [rollout implementation](recurrent/impls/async_videodoubt_o3.py), [interaction prompt](prompts/system_prompt.txt), [reward function](custom_rewards/videodoubt_o3_reward.py), data preparation code, and training configurations. It **does not include datasets, videos, model checkpoints, teacher-trajectory generation, or the benchmark evaluation harness**.

## Getting Started

Clone the repository and install the packages listed in [requirements.txt](requirements.txt) in a GPU training environment:

```bash
git clone https://github.com/Wei-Xin-Xu/VideoDoubt-o3.git
cd VideoDoubt-o3
python -m pip install -r requirements.txt
```

The launchers expect `lmms_engine.launch.cli` for SFT and a `verl.trainer.main_ppo` installation with recurrent rollouts and async SGLang support for RL. Dependencies are not version-pinned; a stock installation of `verl` may not provide the required interfaces. Run the commands below from the repository root.

### Prepare local data

Set your local model and data paths in [configs/sft.yaml](configs/sft.yaml) and [configs/rl.yaml](configs/rl.yaml). The paths in the example configs are placeholders.

The SFT parquet represents 137,888 turn-level instances unrolled from 9,911 verified trajectories. Each record supplies the current video segment and question, the preceding four-field memory, and the target reasoning, updated memory, and action.

The RL metadata parquet contains one record per video-question pair. Required values are `question`, `answer`, `video_path`, `chunk_boundaries`, and `teacher_chunks_viewed`; `options`, `sample_id`, and `extra_info` are optional. `video_path` must refer to a local file. The conversion script produces the 4,000-example RL parquet used by the configuration:

```bash
python data/prepare_rl_data.py \
  --input data/local_trajectory_metadata.parquet \
  --output data/videodoubt_o3_rl_train.parquet \
  --size 4000 \
  --seed 42
```

An optional local JSONL file may be supplied with `--teacher-coverage`. Each line then contains `sample_id` and `teacher_chunks_viewed`.

## Training

### 1. Supervised fine-tuning

The reported SFT stage initializes from Qwen2.5-VL-7B-Instruct and runs for three epochs. It uses AdamW with zero weight decay, learning rate `1.5e-5`, cosine decay, warmup ratio `0.05`, global batch size 48, and maximum sequence length 16,384. Each chunk is sampled at 1 fps with at most 20 frames and at most 200,704 pixels per frame.

Place the local model and SFT parquet at the paths configured in `configs/sft.yaml`, then run:

```bash
bash scripts/run_sft.sh
```

### 2. Trajectory-level reinforcement learning

Set `actor_rollout_ref.model.path` in `configs/rl.yaml` to the checkpoint actually saved by SFT (the example uses `outputs/videodoubt_o3_sft/final`). Both launchers default to 24 GPUs on a single node. `NUM_GPUS` overrides the count, but changing it may also require adjusting batch sizes and parallelism.

The RL stage initializes from the final SFT checkpoint and uses DAPO for 200 optimizer updates. Each update contains 40 prompt groups with eight sampled rollouts per prompt. The actor uses AdamW, learning rate `2e-6`, weight decay `0.01`, gradient clipping `1.0`, a constant schedule without warmup, PPO mini-batch size 40, and one PPO epoch. The rollout temperature is `0.8`; asymmetric clipping uses `0.20` and `0.28`; low-variance KL uses coefficient `0.05`. The prompt limit is 24,000 tokens. The 8,192-token response limit applies to the concatenated multi-turn trajectory, while an individual turn is capped at 1,024 tokens.

```bash
bash scripts/run_rl.sh
```

The recurrent trainer must import the top-level `recurrent` package in this directory. `scripts/run_rl.sh` places the package root on `PYTHONPATH` before launching the trainer.

## Reward and action protocol

```text
R = R_answer + R_format + R_bonus + R_timing
```

- `R_answer` is `1.0` for a correct terminal answer and `0.0` otherwise.
- `R_format` is `0.3` for a well-formed terminal answer. A missing or malformed terminal answer gates the full reward to zero.
- `R_bonus` contains two one-time `0.1` terms: at least one self-challenge before answering and at least one `JUMP_BACK` grounded in a live `[Open]` item.
- `R_timing` is `0.3` times the intersection-over-union of agent and teacher forward-reading chunk counts, and is awarded only for a correct answer. Revisited chunks are not counted again.

A `CHALLENGE` and the subsequent `ANSWER` are separate model calls. Passing a challenge is a learned protocol, not a hard requirement for every terminal answer. `JUMP_BACK` targets a previously observed interval and a live `[Open]` item; the prompt asks the agent not to revisit the same interval twice.

## Citation

```bibtex
@inproceedings{xu2027videodoubt,
  title     = {{VideoDoubt-o3}: Doubt-Driven Agentic Reasoning for Active Evidence Seeking in Long Video Understanding},
  author    = {Xu, Weixin and Yang, Zhenyu and Hu, Yuhang and Zhong, Zhisheng and Qian, Shengsheng and Xu, Changsheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
