#!/usr/bin/env python3
"""OpenAI-compatible chat server for the iPad engine (runs inside a-Shell, stdlib only).

  chat_server.py --main main.gguf --engram engram.gguf [--port 8080] [--cache-mb -1]

Endpoints (127.0.0.1 on the iPad; reach them from the PC with
`pymobiledevice3 usbmux forward 18080 8080`):
  GET  /v1/models
  POST /v1/chat/completions      OpenAI chat format, "stream": true -> SSE chunks
  GET  /stats                    last request: prefill / decode tok/s, ms per token
  GET  /health
  POST /shutdown

Generation is greedy unless the request sets temperature > 0 (then top-k 20 /
top-p sampling). The conversation prefix already in the engine's state is
reused when the new prompt extends it. Every request is appended to
out/chat/transcript.jsonl with its timings.
"""
import argparse
import codecs
import http.server
import json
import os
import queue
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Qwen4Model  # noqa: E402
from tokenizer import Tokenizer, render_chat  # noqa: E402
from forward_gpu import Qwen4GPUEngine, available_memory, thermal_state  # noqa: E402

MODEL_ID = "qwen4-35b-a3b-ipad"


class Engine:
    def __init__(self, a, log=None):
        """log(step, seconds, **info), if given, is called after each loading step (used by demo_tui)."""
        log = log or (lambda *_, **__: None)
        t0 = t = time.perf_counter()

        def step(name, **info):
            nonlocal t
            now = time.perf_counter()
            log(name, now - t, **info)
            t = now
        self.m = Qwen4Model(a.main, a.engram, nocache=True)
        step("model")
        self.tok = Tokenizer(a.main)
        step("tokenizer", vocab=len(self.tok.vocab))
        self.eng = Qwen4GPUEngine(self.m, max_t=a.ubatch)
        step("metal", gpu=self.eng.gpu.name, compile_s=self.eng.gpu.compile_s)
        self.eng.preload()
        step("preload")
        avail = available_memory()
        cache = max(0, avail - (a.headroom_mb << 20)) if (a.cache_mb < 0 and avail) else max(0, a.cache_mb) << 20
        self.eng.set_cache(cache)
        step("cache", avail=avail or 0, cache=self.eng.stats.get("cache_bytes", cache))
        v = self.tok.vocab
        self.stop = {i for i in (v.get("<|im_end|>"), v.get("<|endoftext|>"), self.tok.eos) if i is not None}
        self.ubatch = a.ubatch
        self.lock = threading.Lock()
        self.jobs = queue.Queue()
        self.last = {}
        self.live = {"tokens": 0, "start": None}
        self.totals = {"requests": 0, "completion_tokens": 0, "decode_s": 0.0}
        self.load_s = time.perf_counter() - t0
        self.transcript = a.transcript
        os.makedirs(os.path.dirname(self.transcript), exist_ok=True)

    def call(self, fn, *args, **kw):
        """Run fn on the main thread and wait for it. Driving the engine (Metal via
        ctypes) from an HTTP worker thread froze the whole a-Shell process on the
        iPad, while the same call on the main thread works, so all engine work is
        funnelled through this queue."""
        box, done = {}, threading.Event()

        def job():
            try:
                box["ok"] = fn(*args, **kw)
            except BaseException as e:  # noqa: BLE001 - re-raised in the caller's thread
                box["err"] = e
            finally:
                done.set()
        self.jobs.put(job)
        done.wait()
        if "err" in box:
            raise box["err"]
        return box["ok"]

    def serve_jobs(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            job()

    def _ev(self, event, **kw):
        print(json.dumps({"event": event, "t": round(time.time(), 3), "avail_mb": (available_memory() or 0) >> 20, **kw}), flush=True)

    def generate(self, messages, max_tokens, temperature=0.0, top_p=0.8, on_text=None):
        tok, eng = self.tok, self.eng
        ids = tok.encode(render_chat(messages))
        self._ev("tokenized", n=len(ids))
        hist = eng.history
        if len(ids) + max_tokens > eng.max_ctx:
            raise ValueError(f"prompt {len(ids)} + max_tokens {max_tokens} exceeds the {eng.max_ctx}-token context")
        if len(hist) <= len(ids) and ids[:len(hist)] == hist and len(hist) < len(ids):
            todo, reused = ids[len(hist):], len(hist)
        else:
            eng.reset()
            todo, reused = ids, 0
        t0 = time.perf_counter()
        for i in range(0, len(todo), self.ubatch):
            logits = eng.forward(todo[i:i + self.ubatch])
            self._ev("prefill_chunk", done=min(len(todo), i + self.ubatch), of=len(todo))
        t1 = time.perf_counter()
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        out_ids, text = [], []
        self.live = {"tokens": 0, "start": t1}
        rng = np.random.default_rng()
        finish = "length"
        while len(out_ids) < max_tokens:
            z = logits[-1].astype(np.float64)
            if temperature and temperature > 0:
                z = z / temperature
                top = np.argpartition(-z, 20)[:20]
                p = np.exp(z[top] - z[top].max())
                p /= p.sum()
                order = np.argsort(-p)
                keep = order[: max(1, int(np.searchsorted(np.cumsum(p[order]), top_p)) + 1)]
                nxt = int(top[keep[rng.choice(len(keep), p=p[keep] / p[keep].sum())]])
            else:
                nxt = int(np.argmax(z))
            if nxt in self.stop:
                finish = "stop"
                break
            out_ids.append(nxt)
            self.live["tokens"] = len(out_ids)
            piece = dec.decode(tok.token_bytes(nxt))
            if piece:
                text.append(piece)
                if on_text:
                    on_text(piece)
            logits = eng.forward([nxt])
            if len(out_ids) in (1, 8) or len(out_ids) % 32 == 0:
                self._ev("decode", n=len(out_ids))
        t2 = time.perf_counter()
        n = len(out_ids)
        self.live = {"tokens": 0, "start": None}
        stats = {"prompt_tokens": len(ids), "reused_tokens": reused, "prefill_tokens": len(todo),
                 "prefill_s": t1 - t0, "prefill_tok_s": len(todo) / (t1 - t0) if todo else None,
                 "completion_tokens": n, "decode_s": t2 - t1,
                 "decode_tok_s": n / (t2 - t1) if n else None, "ms_per_token": 1000 * (t2 - t1) / n if n else None,
                 "finish_reason": finish, "thermal": thermal_state(),
                 "cache_hit_rate": self.eng.stats["cache_hits"] / max(1, self.eng.stats["cache_hits"] + self.eng.stats["cache_misses"])}
        self.last = stats
        self.totals["requests"] += 1
        self.totals["completion_tokens"] += n
        self.totals["decode_s"] += t2 - t1
        with open(self.transcript, "a") as f:
            f.write(json.dumps({"t": time.time(), "messages": messages, "response": "".join(text), **stats}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return "".join(text), stats


def make_handler(E):
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path in ("/v1/models", "/models"):
                self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "ipad-a2836"}]})
            elif path == "/stats":
                tot = dict(E.totals)
                tot["decode_tok_s"] = tot["completion_tokens"] / tot["decode_s"] if tot["decode_s"] else None
                lv = E.live
                live = None
                if lv["start"] and lv["tokens"]:
                    live = {"tokens": lv["tokens"], "tok_s": lv["tokens"] / (time.perf_counter() - lv["start"])}
                self._json(200, {"last": E.last, "live": live, "totals": tot, "load_s": E.load_s, "busy": E.lock.locked(),
                                 "cache_mb": E.eng.stats.get("cache_bytes", 0) >> 20})
            elif path == "/health":
                self._json(200, {"ok": True})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            path = self.path.split("?")[0].rstrip("/")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._json(400, {"error": {"message": "invalid JSON"}})
            if path == "/shutdown":
                self._json(200, {"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                E.jobs.put(None)
                return
            if path not in ("/v1/chat/completions", "/chat/completions"):
                return self._json(404, {"error": {"message": "not found"}})
            msgs = req.get("messages") or []
            max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or 256)
            temperature = float(req.get("temperature") or 0.0)
            top_p = float(req.get("top_p") or 0.8)
            cid = f"chatcmpl-ipad-{int(time.time() * 1000)}"
            created = int(time.time())
            with E.lock:
                if not req.get("stream"):
                    try:
                        text, st = E.call(E.generate, msgs, max_tokens, temperature, top_p)
                    except ValueError as e:
                        return self._json(400, {"error": {"message": str(e)}})
                    return self._json(200, {
                        "id": cid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                     "finish_reason": st["finish_reason"]}],
                        "usage": {"prompt_tokens": st["prompt_tokens"], "completion_tokens": st["completion_tokens"],
                                  "total_tokens": st["prompt_tokens"] + st["completion_tokens"]},
                        "ipad_stats": st})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def send(obj):
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                    self.wfile.flush()

                def chunk(delta, finish=None):
                    send({"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                          "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

                chunk({"role": "assistant", "content": ""})
                try:
                    text, st = E.call(E.generate, msgs, max_tokens, temperature, top_p,
                                      on_text=lambda s: chunk({"content": s}))
                except ValueError as e:
                    chunk({"content": f"[error: {e}]"}, "stop")
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                chunk({}, st["finish_reason"])
                if (req.get("stream_options") or {}).get("include_usage"):
                    send({"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                          "choices": [], "usage": {"prompt_tokens": st["prompt_tokens"],
                                                   "completion_tokens": st["completion_tokens"],
                                                   "total_tokens": st["prompt_tokens"] + st["completion_tokens"]}})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--engram", required=True)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ubatch", type=int, default=64)
    ap.add_argument("--cache-mb", type=int, default=-1)
    ap.add_argument("--headroom-mb", type=int, default=700)
    ap.add_argument("--selftest", action="store_true", help="generate once in the main thread before serving")
    ap.add_argument("--transcript", default=os.path.join(HERE, "..", "out", "chat", "transcript.jsonl"))
    a = ap.parse_args()
    E = Engine(a)
    E._ev("loaded", load_s=round(E.load_s, 2))
    if a.selftest:
        text, st = E.generate([{"role": "user", "content": "What is the capital of France? Answer in one sentence."}], 24)
        print(json.dumps({"event": "selftest", "text": text, "decode_tok_s": st["decode_tok_s"]}), flush=True)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(E))
    print(json.dumps({"event": "listening", "port": a.port, "load_s": E.load_s,
                      "cache_mb": E.eng.stats.get("cache_bytes", 0) >> 20}), flush=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    E.serve_jobs()  # engine work stays on the main thread
    print("stopped", flush=True)


if __name__ == "__main__":
    main()
