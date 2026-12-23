# vLLM plugin for LLM-jp-VL

An out-of-tree [vLLM plugin](https://docs.vllm.ai/en/latest/design/plugin_system.html) that registers
`LLMjpVLModel` (the architecture of `llm-jp/llm-jp-4.1-vl-9b`, `llm-jp/llm-jp-4.1-vl-9b-sft` and `llm-jp/llm-jp-4-vl-9b`).
No vLLM file is modified. Tested with vLLM 0.35.0 and 0.32.0.

```bash
pip install ./serving/vllm
vllm serve llm-jp/llm-jp-4.1-vl-9b --trust-remote-code \
    --media-io-kwargs '{"image": {"image_mode": null}}' \
    --max-model-len 65536 --limit-mm-per-prompt '{"image": 16}' --port 8000
```

- `pyproject.toml` registers the `vllm.general_plugins` entry point `llmjpvl = llmjpvl_vllm:register`. vLLM calls it
  in every process.
- `llmjpvl_vllm/model.py`: vLLM's `SiglipVisionModel` -> pixel shuffle -> MLP projector -> vLLM's `LlamaForCausalLM`.
  The checkpoint's weight names load unchanged. The multimodal processor reproduces the Transformers processor
  (dynamic tiling with a thumbnail, the tile budget from the text length), and the prompt token ids equal the
  Transformers processor's.
- `--media-io-kwargs '{"image": {"image_mode": null}}'`: by default vLLM composites transparent images on a white
  background. With this option the image reaches the processor unchanged and is converted like in Transformers.
- Reasoning effort: `chat_template_kwargs: {"reasoning_effort": "low" | "medium" | "high"}`.
- Output: request `skip_special_tokens: false` and split the Harmony channels on the client
  (`cookbooks/openai_client.py`).
- Limits: image inputs only (no video).
