"""Query an LLM-jp-4.1 VL 9B server (vLLM or SGLang, see the README) through the OpenAI-compatible chat API.

    python cookbooks/openai_client.py --base-url http://localhost:8000/v1 [--effort medium]

Images are sent as base64 data URLs. The reasoning effort goes to the chat template through `chat_template_kwargs`.
The Harmony special tokens are kept in the output (`skip_special_tokens: false`) and split here into the reasoning
trace (analysis channel) and the answer (final channel).
"""

import argparse
import base64
import mimetypes
import re

from openai import OpenAI

ANALYSIS_RE = re.compile(r"<\|channel\|>\s*analysis\s*<\|message\|>(.*?)<\|end\|>", re.S)
FINAL_RE = re.compile(r"<\|channel\|>\s*final\s*<\|message\|>")


def image_part(path):
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def split_harmony(text):
    m = ANALYSIS_RE.search(text)
    reasoning = m.group(1).strip() if m else ""
    finals = list(FINAL_RE.finditer(text))
    answer = text[finals[-1].end():] if finals else text
    return reasoning, re.sub(r"<\|[^|]*\|>", "", answer).strip()


def chat(client, model, messages, effort="medium", max_tokens=16384, temperature=0.0, date=None):
    """date: the "Current date" of the system message (YYYY-MM-DD, default today, "" for none)."""
    kwargs = {"reasoning_effort": effort}
    if date is not None:
        kwargs["conversation_start_date"] = date
    r = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        extra_body={"chat_template_kwargs": kwargs, "skip_special_tokens": False},
    )
    return split_harmony(r.choices[0].message.content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default=None, help="served model name (default: the first one the server lists)")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--date", default=None, help='"Current date" in the system message (YYYY-MM-DD, default: today, "" for none)')
    args = ap.parse_args()
    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    model = args.model or client.models.list().data[0].id

    examples = {
        "text-only": [{"role": "user", "content": "富士山について簡潔に説明してください。"}],
        "single image": [{"role": "user", "content": [
            image_part("assets/tokyo_station.png"),
            {"type": "text", "text": "この建物の名前と特徴を教えてください。"},
        ]}],
        "multi-image": [{"role": "user", "content": [
            image_part("assets/Shiba_inu.jpg"),
            image_part("assets/yesoensis.jpg"),
            {"type": "text", "text": "それぞれの画像に写っている動物の名前を教えてください。"},
        ]}],
    }
    for name, messages in examples.items():
        reasoning, answer = chat(client, model, messages, effort=args.effort, date=args.date)
        print(f"=== {name} ({args.effort}) ===")
        print(f"[reasoning] {reasoning[:300]}{' ...' if len(reasoning) > 300 else ''}")
        print(f"[answer] {answer}\n")


if __name__ == "__main__":
    main()
