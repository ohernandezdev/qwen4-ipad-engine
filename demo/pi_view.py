#!/usr/bin/env python3
"""Render a `pi --mode json` event stream for the demo: the user prompt, the assistant
text as it streams, then the iPad's measured speed from the engine's /stats endpoint."""
import json
import sys
import time
import urllib.request

STATS = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18080/stats"
B, D, C, G, Y, R = "\033[1m", "\033[2m", "\033[36m", "\033[32m", "\033[33m", "\033[0m"
t_first = None
n_chars = 0
for raw in sys.stdin.buffer:
    try:
        ev = json.loads(raw.decode("utf-8").rstrip("\r\n"))
    except ValueError:
        continue
    typ = ev.get("type")
    if typ == "message_start" and ev["message"].get("role") == "user":
        c = ev["message"]["content"]
        text = c if isinstance(c, str) else "".join(p.get("text", "") for p in c)
        print(f"\n{B}{C}you ▸{R} {text}", flush=True)
        print(f"{B}{G}qwen4 on iPad ▸{R} \0337{D}(prefilling the prompt on the iPad GPU…){R}", end="", flush=True)
        t_first = None
    elif typ == "message_update":
        d = ev.get("assistantMessageEvent", {})
        if d.get("type") == "text_delta":
            if t_first is None:
                t_first = time.time()
                print("\0338\033[K", end="")  # erase the prefill note
            print(d.get("delta", ""), end="", flush=True)
    elif typ == "message_end" and ev["message"].get("role") == "assistant":
        try:
            st = json.load(urllib.request.urlopen(STATS, timeout=5))["last"]
            print(f"\n{Y}⚡ iPad Pro M4 · 8 GB · UD-IQ1_S · decode {B}{st['decode_tok_s']:.1f} tok/s{R}{Y} "
                  f"({st['completion_tokens']} tokens, {st['ms_per_token']:.0f} ms/token){R}\n"
                  f"{D}  prefill {st['prefill_tokens']} tokens at {st['prefill_tok_s'] or 0:.1f} tok/s · "
                  f"expert cache hit rate since start {100 * st['cache_hit_rate']:.0f}%{R}", flush=True)
        except Exception as e:  # stats are decoration; never break the demo
            print(f"\n{D}(stats unavailable: {e}){R}", flush=True)
