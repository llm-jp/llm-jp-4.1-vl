"""vLLM plugin for LLM-jp-VL (``architectures: ["LLMjpVLModel"]``).

Registered through the ``vllm.general_plugins`` entry point (see pyproject.toml), which
vLLM calls in every process (API server, engine core, workers). The model module is
registered lazily ("module:Class") so importing this package never initializes CUDA.
"""

ARCH = "LLMjpVLModel"


def register() -> None:
    from vllm import ModelRegistry

    if ARCH not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCH, "llmjpvl_vllm.model:LLMjpVLForConditionalGeneration")
