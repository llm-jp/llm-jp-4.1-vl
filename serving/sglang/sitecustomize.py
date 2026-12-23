"""Registers LLM-jp-VL with SGLang in every Python process (SGLang spawns subprocesses), without modifying sglang.

Put this directory on PYTHONPATH before launching the server:  export PYTHONPATH=$PWD/serving/sglang:$PYTHONPATH
"""

import llmjpvl_sglang.register  # noqa: F401
