# SGLang plugin for LLM-jp-VL

Registers `LLMjpVLModel` (the architecture of `llm-jp/llm-jp-4.1-vl-9b`, `llm-jp/llm-jp-4.1-vl-9b-sft` and
`llm-jp/llm-jp-4-vl-9b`) with SGLang. No SGLang file is modified. Tested with SGLang 1.0.1 and 0.5.23.

```bash
export PYTHONPATH=$PWD/serving/sglang:$PYTHONPATH
python -m sglang.launch_server --model-path llm-jp/llm-jp-4.1-vl-9b --trust-remote-code --port 30000
```

- `sitecustomize.py` is imported by every Python process, including the scheduler, tokenizer manager and
  detokenizer that SGLang spawns, and imports `llmjpvl_sglang/register.py`. That module sets
  `SGLANG_EXTERNAL_MODEL_PACKAGE` and installs post-import hooks that mark the model as multimodal, register its
  image processor and fix the prompt round trip of the llm-jp tokenizer.
- `llmjpvl_sglang/models/llmjpvl.py`: SGLang's `SiglipVisionModel` -> pixel shuffle -> MLP projector -> SGLang's
  `LlamaForCausalLM`, with the checkpoint's weight names mapped.
- `llmjpvl_sglang/processors/llmjpvl.py`: the same tiling as the Transformers processor.
- Reasoning effort: `chat_template_kwargs: {"reasoning_effort": "low" | "medium" | "high"}`.
- Output: request `skip_special_tokens: false` and split the Harmony channels on the client
  (`cookbooks/openai_client.py`).
- Data parallelism: add `--dp-size N`.
