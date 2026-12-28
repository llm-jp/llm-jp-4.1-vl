# Serving

Plugins that serve LLM-jp-4.1 VL without modifying any file of the engine:

- [vLLM](vllm/README.md)
- [SGLang](sglang/README.md)

## Backend consistency

The three backends give matching mean scores. We evaluated the SFT checkpoint with
[simple-evals-mm](https://github.com/llm-jp/simple-evals-mm) on 8 benchmarks (100 items each, greedy decoding,
`medium` effort), serving it with each backend:

| Benchmark | Transformers 4.57 | SGLang 0.5.23 | vLLM 0.32.0 |
|---|---:|---:|---:|
| CharXiv (reasoning) | 74.0 | 73.7 | 75.3 |
| CC-OCR-JA | 81.0 | 81.3 | 80.7 |
| JDocQA | 90.7 | 89.7 | 89.0 |
| CVQA-JA | 76.0 | 75.7 | 74.3 |
| RealWorldQA | 78.0 | 78.7 | 77.0 |
| CountBenchQA | 83.0 | 84.3 | 84.0 |
| GPQA Diamond (text) | 45.0 | 49.7 | 49.3 |
| IFBench (text) | 57.0 | 48.2 | 48.4 |
| **Mean** | **73.1** | **72.7** | **72.3** |

Scores are the mean over attempts (3 per benchmark, 5 for IFBench). The prompts are token-identical on all three
backends. Greedy decoding is not bit-identical across them (different kernels and batching), so individual answers
can differ. The means agree within 1 point. The largest gap is IFBench: on a few prompts the SGLang and vLLM runs
fell into a repetition loop and hit the 64k-token limit (about 6% of IFBench trials, against 1% with Transformers),
which counts as a failure.

The log-probs show that the implementations themselves agree. Each backend scored the same 34 prompt + response pairs
(24 single-image, 8 text-only, one two-image and one two-turn conversation, with the SFT checkpoint's own responses,
11,392 response tokens) without generating, and we compare the log-prob of every response token with Transformers 4.57:

| Backend | Same input tokens | Mean \|Δ log-prob\| | p99 | Max | Top-1 agreement |
|---|---:|---:|---:|---:|---:|
| Transformers 5.27.1 | 34/34 | 0.012 | 0.11 | 0.28 | 99.0% |
| SGLang 0.5.23 | 34/34 | 0.011 | 0.10 | 0.29 | 99.2% |
| SGLang 1.0.1 | 34/34 | 0.011 | 0.11 | 0.29 | 99.2% |
| vLLM 0.35.0 | 34/34 | 0.011 | 0.11 | 0.27 | 99.2% |

All backends build the same input tokens (chat template, image tokens, image tiling), and the log-prob differences
are at the level of bf16 kernel noise: SGLang and vLLM differ from each other by the same amount (0.010), and image
conversations differ no more than text-only ones.
