"""Chat with LLM-jp-4.1 VL 9B through Hugging Face Transformers.

    python cookbooks/transformers_chat.py [--model llm-jp/llm-jp-4.1-vl-9b] [--effort medium]

Covers text-only, single-image, multi-image and multi-turn inputs. The model is a reasoning model: it first writes
a reasoning trace (Harmony "analysis" channel) and then the answer ("final" channel). `generate()` returns both.
"""

import argparse
import re

import torch
from transformers import AutoModel, AutoProcessor

ANALYSIS_RE = re.compile(r"<\|channel\|>\s*analysis\s*<\|message\|>(.*?)<\|end\|>", re.S)
FINAL_RE = re.compile(r"<\|channel\|>\s*final\s*<\|message\|>")


def load(model_id):
    model = AutoModel.from_pretrained(
        model_id, dtype=torch.bfloat16, trust_remote_code=True, use_flash_attn=True
    ).eval().cuda()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    return model, processor


def generate(model, processor, messages, reasoning_effort="medium", max_new_tokens=16384, temperature=0.0, date=None):
    """reasoning_effort: "low", "medium" or "high". date: the "Current date" of the system message (YYYY-MM-DD,
    default today, "" for none). Returns (reasoning, answer)."""
    kwargs = {} if date is None else {"conversation_start_date": date}
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        reasoning_effort=reasoning_effort,
        **kwargs,
    ).to(model.device)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model.dtype)
    out = model.generate(  # returns only the generated tokens (the prompt is passed as embeddings)
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
    )
    text = processor.decode(out[0], skip_special_tokens=False)
    m = ANALYSIS_RE.search(text)
    reasoning = m.group(1).strip() if m else ""
    finals = list(FINAL_RE.finditer(text))
    answer = text[finals[-1].end():] if finals else text
    answer = re.sub(r"<\|[^|]*\|>", "", answer).replace(processor.tokenizer.eos_token, "").strip()
    return reasoning, answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llm-jp/llm-jp-4.1-vl-9b")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--date", default=None, help='"Current date" in the system message (YYYY-MM-DD, default: today, "" for none)')
    args = ap.parse_args()
    model, processor = load(args.model)

    examples = {
        "text-only": [
            {"role": "user", "content": [{"type": "text", "text": "富士山について簡潔に説明してください。"}]},
        ],
        "single image": [
            {"role": "user", "content": [
                {"type": "image", "image": "assets/tokyo_station.png"},
                {"type": "text", "text": "この建物の名前と特徴を教えてください。"},
            ]},
        ],
        "multi-image": [
            {"role": "user", "content": [
                {"type": "image", "image": "assets/Shiba_inu.jpg"},
                {"type": "image", "image": "assets/yesoensis.jpg"},
                {"type": "text", "text": "それぞれの画像に写っている動物の名前を教えてください。"},
            ]},
        ],
        "multi-turn": [
            {"role": "user", "content": [
                {"type": "image", "image": "assets/kaonashi.jpg"},
                {"type": "text", "text": "このキャラクターが登場する映画のタイトルは何ですか？"},
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": "千と千尋の神隠しです。"}]},
            {"role": "user", "content": [{"type": "text", "text": "監督は誰ですか？"}]},
        ],
    }
    for name, messages in examples.items():
        reasoning, answer = generate(model, processor, messages, reasoning_effort=args.effort, date=args.date)
        print(f"=== {name} ({args.effort}) ===")
        print(f"[reasoning] {reasoning[:300]}{' ...' if len(reasoning) > 300 else ''}")
        print(f"[answer] {answer}\n")


if __name__ == "__main__":
    main()
