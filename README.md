<h1 align="center">LLM-jp-4.1 VL</h1>

<p align="center">
  <img src="assets/llmjp_logo.png" alt="LLM-jp" width="72">
</p>

<p align="center">
  <a href="https://huggingface.co/llm-jp/llm-jp-4.1-vl-9b"><img alt="Model: LLM-jp-4.1 VL 9B" src="https://img.shields.io/badge/Model-LLM--jp--4.1_VL_9B-FFD21E?logo=huggingface"></a>
  <a href="https://huggingface.co/llm-jp/llm-jp-4.1-vl-9b-sft"><img alt="Model: SFT checkpoint" src="https://img.shields.io/badge/Model-SFT_checkpoint-FFD21E?logo=huggingface"></a>
  <a href="https://huggingface.co/datasets/llm-jp/llm-jp-4.1-vl-sft-data"><img alt="Dataset: SFT data" src="https://img.shields.io/badge/Dataset-SFT_data-FFD21E?logo=huggingface"></a>
  <a href="https://huggingface.co/datasets/llm-jp/llm-jp-4.1-vl-rl-data"><img alt="Dataset: RL data" src="https://img.shields.io/badge/Dataset-RL_data-FFD21E?logo=huggingface"></a><br>
  <a href="https://llm-jp.github.io/llm-jp-4.1-vl/paper/"><img alt="Paper" src="https://img.shields.io/badge/Paper-B31B1B?logo=arxiv&logoColor=fff"></a>
  <a href="https://llm-jp.github.io/llm-jp-4.1-vl/"><img alt="Blog" src="https://img.shields.io/badge/Blog-257DE0?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cGF0aCBkPSJNNiAyaDhsNSA1djE1SDZ6Ii8%2BPHBhdGggZD0iTTkgMTFoN005IDE1aDdNOSAxOWg0Ii8%2BPC9zdmc%2B"></a>
  <a href="https://llm-jp.github.io/llm-jp-4.1-vl/log/"><img alt="Training log" src="https://img.shields.io/badge/Training_log-257DE0?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cGF0aCBkPSJNMyAzdjE4aDE4Ii8%2BPHBhdGggZD0iTTYgN2MzIDkgNyAxMCAxNCAxMCIvPjwvc3ZnPg%3D%3D"></a>
  <a href="https://llm-jp.github.io/simple-evals-mm"><img alt="Leaderboard" src="https://img.shields.io/badge/Leaderboard-257DE0?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjIuMiIgc3Ryb2tlLWxpbmVjYXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIj48cGF0aCBkPSJNNCAyMXYtOGg1djhNOS41MDAgMjFWNGg1djE3TTE1IDIxdi01aDV2NXoiLz48L3N2Zz4%3D"></a><br>
  <a href="https://github.com/llm-jp/TitanVLM"><img alt="GitHub: TitanVLM" src="https://img.shields.io/badge/GitHub-TitanVLM-181717?logo=github"></a>
  <a href="https://github.com/llm-jp/simple-evals-mm"><img alt="GitHub: simple-evals-mm" src="https://img.shields.io/badge/GitHub-simple--evals--mm-181717?logo=github"></a>
</p>

## Introduction

**LLM-jp-4.1 VL 9B** is a fully open reasoning vision-language model (VLM) developed by [LLM-jp](https://llm-jp.nii.ac.jp/).
Its weights, training data, training code and training recipe are all released.

- **Fully open.** Built on the fully open language model [LLM-jp-4.1 8B thinking](https://huggingface.co/llm-jp/llm-jp-4.1-8b-thinking)
  and the SigLIP 2 vision encoder. The SFT and RL data, the training code ([TitanVLM](https://github.com/llm-jp/TitanVLM))
  and the full [training logs](https://llm-jp.github.io/llm-jp-4.1-vl) are public.
- **Controllable reasoning.** Three reasoning efforts (`low`, `medium`, `high`) let you trade accuracy for
  inference cost.
- **Long context.** Up to 64k tokens, with up to 12 image tiles plus a thumbnail per image.
- **Japanese and English.** Strong on chart understanding, visual perception, single-turn instruction following,
  and Japanese cultural knowledge and document understanding.
- **Two-stage multimodal post-training.** SFT on 239B tokens, including 24.7M new multimodal examples with
  effort-controlled reasoning traces, then effort-controlled mixed-task RL on 37k curated questions for 1.2M rollouts.

<p align="center"><img src="assets/model-flow-simple.png" width="85%" alt="Training pipeline"></p>

## News

- **2027-01 (planned)**: release of LLM-jp-4.1 VL 9B, its SFT checkpoint, the SFT and RL data, the training logs and the tech report.

## Models

| Model | Description |
|---|---|
| [llm-jp/llm-jp-4.1-vl-9b](https://huggingface.co/llm-jp/llm-jp-4.1-vl-9b) | Final model (SFT + RL). Recommended. |
| [llm-jp/llm-jp-4.1-vl-9b-sft](https://huggingface.co/llm-jp/llm-jp-4.1-vl-9b-sft) | SFT checkpoint, before RL. A starting point for your own RL. |

## Performance

<p align="center"><img src="assets/teaser.png" width="95%" alt="Scores during SFT and RL"></p>

Scores of LLM-jp-4.1 VL 9B throughout SFT and RL on representative benchmarks. Results on all 37 benchmarks, with
other fully open and open-weight VLMs, are in the tech report and on the
[simple-evals-mm leaderboard](https://llm-jp.github.io/simple-evals-mm), which also shows every model's outputs.

Compared with the state-of-the-art open-weight models Qwen3.5-9B and Gemma-4-12B, the model is still behind on STEM,
reasoning and coding, factual and professional knowledge, languages other than English and Japanese, GUI grounding, and
multi-turn instruction following.

## Quickstart

### Transformers

Install the dependencies (tested: Python 3.13, `torch==2.8.0`, `transformers==4.57.0`, `flash-attn==2.8.3`).
Transformers 5 (tested with 5.27.1 and torch 2.16) also works. Without flash-attn the model falls back to eager
attention, which is slower and uses more memory on long inputs:

```bash
uv sync
```

```python
import torch
from transformers import AutoModel, AutoProcessor

model_id = "llm-jp/llm-jp-4.1-vl-9b"
model = AutoModel.from_pretrained(
    model_id, dtype=torch.bfloat16, trust_remote_code=True, use_flash_attn=True
).eval().cuda()
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

messages = [{"role": "user", "content": [
    {"type": "image", "image": "assets/tokyo_station.png"},
    {"type": "text", "text": "この建物の名前と特徴を教えてください。"},
]}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
    reasoning_effort="high",  # "low", "medium" or "high"
).to(model.device)
inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
out = model.generate(**inputs, max_new_tokens=32768, do_sample=False)  # returns only the new tokens
print(processor.decode(out[0], skip_special_tokens=False))
```

The output follows the [Harmony](https://github.com/openai/harmony) format:
`<|channel|>analysis<|message|>{reasoning}<|end|><|start|>assistant<|channel|>final<|message|>{answer}<|return|>`.
[`cookbooks/transformers_chat.py`](cookbooks/transformers_chat.py) splits it into the reasoning and the answer and
covers text-only, single-image, multi-image and multi-turn inputs.

### Reasoning effort

| Effort | Use |
|---|---|
| `low` | Short reasoning, lowest latency. |
| `medium` | Balanced accuracy and cost. |
| `high` | Default. Longest reasoning and best scores, most clearly on math, coding and other hard text tasks. |

Pass it as `reasoning_effort` to `apply_chat_template` (Transformers) or in `chat_template_kwargs` (vLLM / SGLang).

### System prompt

The chat template writes the system message in the Harmony format of LLM-jp-4.1 8B thinking:

```
You are LLM-jp-4, a large language model trained by LLM-jp.
Knowledge cutoff: 2025-12
Current date: 2026-12-21

Reasoning: medium
...
```

`Current date` is today's date by default, as in gpt-oss and LLM-jp-4.1. The template takes these arguments, passed
the same way as `reasoning_effort` (to `apply_chat_template`, or in `chat_template_kwargs`):

| Argument | Default | Use |
|---|---|---|
| `conversation_start_date` | today | A fixed date (`"2026-10-28"`), e.g. for reproducible evaluation. `""` drops the line. |
| `model_identity` | `You are LLM-jp-4, a large language model trained by LLM-jp.` | The first line of the system message. |
| `knowledge_cutoff` | `2025-12` | The `Knowledge cutoff` line. |

For example, `extra_body={"chat_template_kwargs": {"reasoning_effort": "high", "conversation_start_date": "2026-10-28"}}`.
Both cookbooks take `--date`. A `system` (or `developer`) message in `messages` is rendered as a developer message
(`# Instructions`), after the system message, as in LLM-jp-4.1 8B thinking.

## Deployment

vLLM and SGLang serve the model through plugins in [`serving/`](serving): no file of vLLM or SGLang is modified.
Both expose an OpenAI-compatible API.

### vLLM

Tested with vLLM 0.35.0 (and 0.32.0).

```bash
pip install ./serving/vllm
vllm serve llm-jp/llm-jp-4.1-vl-9b --trust-remote-code \
    --media-io-kwargs '{"image": {"image_mode": null}}' \
    --max-model-len 65536 --limit-mm-per-prompt '{"image": 16}' --port 8000
```

`--media-io-kwargs` keeps the image conversion identical to Transformers (vLLM otherwise composites transparent
images on white). See [`serving/vllm/README.md`](serving/vllm/README.md).

### SGLang

Tested with SGLang 1.0.1 (and 0.5.23).

```bash
export PYTHONPATH=$PWD/serving/sglang:$PYTHONPATH   # registers the model in every SGLang process
python -m sglang.launch_server --model-path llm-jp/llm-jp-4.1-vl-9b --trust-remote-code --port 30000
```

See [`serving/sglang/README.md`](serving/sglang/README.md).

### Request example

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
r = client.chat.completions.create(
    model="llm-jp/llm-jp-4.1-vl-9b",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
        {"type": "text", "text": "この画像を説明してください。"},
    ]}],
    max_tokens=32768, temperature=0,
    extra_body={"chat_template_kwargs": {"reasoning_effort": "high"}, "skip_special_tokens": False},
)
print(r.choices[0].message.content)
```

[`cookbooks/openai_client.py`](cookbooks/openai_client.py) sends local images and splits the reasoning from the answer.

Transformers, vLLM and SGLang give matching scores and log-probs, see the
[backend comparison](serving/README.md#backend-consistency).

## Cookbooks

| Cookbook | Description |
|---|---|
| [`transformers_chat.py`](cookbooks/transformers_chat.py) | Text-only, single-image, multi-image and multi-turn chat with Transformers, at a chosen reasoning effort. |
| [`openai_client.py`](cookbooks/openai_client.py) | The same through a vLLM or SGLang server and the OpenAI client. |

## Training log

The full logs of the SFT run (60k steps, 239B tokens) and the RL run (200 steps, 1.2M rollouts) are at
**https://llm-jp.github.io/llm-jp-4.1-vl**: loss by domain and effort, optimization, data composition, throughput,
RL rewards and response lengths per effort, and benchmark scores during training. The page is built from
[`docs/`](docs).

## Evaluation reproduction

All scores are measured with [simple-evals-mm](https://github.com/llm-jp/simple-evals-mm), our evaluation framework
for VLMs. Its leaderboard reports the same model with the same settings.

## License

The code in this repository is released under the Apache License 2.0. The serving plugins in `serving/` are ported
from LLM-jp-VL's training code ([TitanVLM](https://github.com/llm-jp/TitanVLM), Apache License 2.0).
See the model and dataset cards for the licenses of the weights and data.

## Citation

```bibtex
@misc{llmjp2027llmjp41vl,
  title  = {{LLM-jp-4.1 VL 9B}: Pushing the Frontier of Fully Open Reasoning {VLMs}},
  author = {{LLM-jp Team} and Issa Sugiura and Junnosuke Hamamoto and Atsushi Yanagisawa and Keisuke Nakao and Koki Maeda and Zhishen Yang and Zhengdong Yang and Yun-Ang Wu and Koichi Akabe and Kouta Nakayama and Takashi Kodama and Shuhei Kurita and Yusuke Oda and Ryoko Tokuhisa and Daisuke Kawahara and Sadao Kurohashi and Naoaki Okazaki},
  year   = {2027},
  url    = {https://llm-jp.github.io/llm-jp-4.1-vl/paper/}
}
```
