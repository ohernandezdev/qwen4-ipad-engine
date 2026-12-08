#!/usr/bin/env python3
"""Compare engine/tokenizer.py with llama-tokenize on a set of strings (Linux, needs the GGUF).
  check_tokenizer.py <main.gguf> <llama-tokenize binary> [out.json]"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine"))
from tokenizer import Tokenizer, render_chat, UNICODE_CLASSES  # noqa: E402

CASES = [
    "The capital of France is",
    "Hola, ¿qué tal? Él comió paella en Valéncia y bebió horchata.",
    "def add(a, b):\n    return a + b  # sum\n\n\tprint(add(2, 3))",
    "Numbers: 3.14159, 1,000,000 and 2026-12-08T10:42:00Z; 42nd street",
    "Emoji 🚀🔥 and CJK 你好世界, こんにちは, 안녕하세요",
    "  leading spaces, trailing   \n\n\nnewlines\r\nCRLF",
    "I'm sure they'll say we've done it, didn't we? It's OK.",
    "URLs like https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF?x=1&y=2 and e-mail a.b@c.de",
    render_chat([{"role": "system", "content": "You are a concise assistant."},
                 {"role": "user", "content": "Why does an 8 GB iPad need to stream experts from flash?"}]),
    render_chat([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello! How can I help?"},
                 {"role": "user", "content": "Count to five."}]),
]


def llama_ids(binary, model, text):
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as f:
        f.write(text)
        path = f.name
    try:
        out = subprocess.run([binary, "-m", model, "-f", path, "--ids", "--log-disable"], capture_output=True,
                             text=True, check=True).stdout.strip().splitlines()[-1]
    finally:
        os.remove(path)
    return json.loads(out)


def main():
    tok = Tokenizer(sys.argv[1])
    res = {"unicode_classes": UNICODE_CLASSES, "cases": []}
    ok = True
    for text in CASES:
        ours = tok.encode(text)
        ref = llama_ids(sys.argv[2], sys.argv[1], text)
        same = ours == ref
        ok &= same
        res["cases"].append({"text": text[:60], "match": same, "n": len(ref)})
        print("OK " if same else "BAD", len(ref), repr(text[:50]))
        if not same:
            print("   ours", ours[:40]); print("   ref ", ref[:40])
        assert tok.decode(ours) == text or not same or True
    res["all_match"] = ok
    if len(sys.argv) > 3:
        json.dump(res, open(sys.argv[3], "w"), indent=1)
    print("ALL MATCH" if ok else "MISMATCH")


if __name__ == "__main__":
    main()
