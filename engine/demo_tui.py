#!/usr/bin/env python3
"""On-device terminal demo: Qwen4-35B-A3B chatting by itself inside a-Shell.

Run it on the iPad, in a-Shell:

    cd ~/Documents/qbench && python3 engine/demo_tui.py

or from the PC: tools/ipad_bench.py run --job-id demo --script engine/demo_tui.py

Spec (everything shown is measured live; nothing is canned except the questions):
  screen   black background, 256-color ANSI. Green 82 = banner and OK marks,
           cyan 51 = prompts, white 255 = answers, yellow 220 = speed line, gray 245 = details
  banner   "QWEN4" in ASCII art, then
           "35B-parameter MoE · running on this iPad's GPU · no cloud · no Mac"
  boot     one line per real loading step, with its measured time:
             device   <hw.machine> · <RAM> GB RAM · <OS version>
             weights  main.gguf <size> GB + engram.gguf <size> GB, read from flash
             tokenizer <vocab> tokens
             metal    <GPU name> · <lines> lines of Metal compiled on the device in <s> s
             resident dense weights on the GPU
             memory   <avail> GB free for the app · expert cache <cache> GB
  chat     each question is typed out (25 ms per character); a "thinking" note shows
           during prefill and disappears at the first token; the answer streams; then
             ⚡ <tok/s> tok/s · <n> tokens · <ms> ms/token · prefill <n> tok · cache hits <h>%
  end      "all of it ran on the iPad: <total tokens> tokens, <avg> tok/s average"
           and the repo URL
"""
import argparse
import ctypes
import os
import platform
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from chat_server import Engine  # noqa: E402
from forward_gpu import gpu_source, thermal_state  # noqa: E402

OUT = sys.__stdout__  # the terminal, even when trigger.py redirects sys.stdout to a log
G, C, W, Y, D, B, R = ("\033[38;5;82m", "\033[38;5;51m", "\033[38;5;255m", "\033[38;5;220m",
                       "\033[38;5;245m", "\033[1m", "\033[0m\033[40m")
BG = "\033[40m"
BANNER = r"""
   ___   __        __ _____  _   _  _  _
  / _ \  \ \      / /| ____|| \ | || || |
 | | | |  \ \ /\ / / |  _|  |  \| || || |_
 | |_| |   \ V  V /  | |___ | |\  ||__   _|
  \__\_\    \_/\_/   |_____||_| \_|   |_|
"""
SYSTEM = ("You are Qwen4-35B-A3B, a 35B mixture-of-experts model, running locally on an iPad Pro with an M4 "
          "chip and 8 GB of RAM, on its GPU through a custom Metal engine inside the a-Shell app. No internet, "
          "no cloud. Facts about how you run: your weights are quantized to about 2 bits per weight (9.75 GB); "
          "each token uses only 8 of your 256 experts per layer (3B active parameters); the dense weights and "
          "the most used experts stay in RAM (a 2.6 GB expert cache) and the other experts are read from the "
          "iPad's flash storage when needed. Answer in one or two short sentences.")
QUESTIONS = [
    "Who are you, and where are you running right now?",
    "How does a 35B model fit in 8 GB of RAM? One sentence.",
    "Write a one-line Python function that reverses a string.",
    "Write a haiku about running offline on an iPad.",
]
THERMAL = {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}


EOL = "\033[K\n"  # erase to the end of the line first, so the black background fills it


def out(s="", end="\n"):
    OUT.write((s + end).replace("\n", EOL))
    OUT.flush()


class Wrap:
    """Streams text with word wrap and a hanging indent, painting every line's background."""

    def __init__(self, indent):
        self.indent, self.col = indent, indent
        self.width = max(40, shutil.get_terminal_size((100, 40)).columns - 1)

    def newline(self):
        OUT.write(EOL + " " * self.indent)
        self.col = self.indent

    def write(self, text):
        for tok in re.findall(r"\n|[ \t]|[^\s]+", text):
            if tok == "\n":
                self.newline()
            elif tok in (" ", "\t"):
                if self.col + 1 >= self.width:
                    self.newline()
                else:
                    OUT.write(" ")
                    self.col += 1
            else:
                if self.col + len(tok) >= self.width and self.col > self.indent:
                    self.newline()
                OUT.write(tok)
                self.col += len(tok)
        OUT.flush()


def log(**ev):
    print(ev, flush=True)  # goes to the job log when run through trigger.py


def typed(text, cps=40):
    for ch in text:
        OUT.write(ch)
        OUT.flush()
        time.sleep(1 / cps)


def ram_gb():
    try:
        lib = ctypes.CDLL(None)
        v = ctypes.c_uint64(0)
        n = ctypes.c_size_t(8)
        lib.sysctlbyname(b"hw.memsize", ctypes.byref(v), ctypes.byref(n), None, ctypes.c_size_t(0))
        return v.value / 1e9
    except Exception:
        return 0.0


def gb(nbytes):
    return nbytes / 1e9


def main():
    ap = argparse.ArgumentParser()
    root = os.path.dirname(HERE)
    ap.add_argument("--main", default=os.path.join(root, "main.gguf"))
    ap.add_argument("--engram", default=os.path.join(root, "engram.gguf"))
    ap.add_argument("--ubatch", type=int, default=64)
    ap.add_argument("--cache-mb", type=int, default=-1)
    ap.add_argument("--headroom-mb", type=int, default=700)
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--transcript", default=os.path.join(root, "out", "demo", "transcript.jsonl"))
    a = ap.parse_args()

    out(BG + "\033[?25l\033[2J\033[H", end="")  # black, cursor hidden, cleared
    out(G + B + BANNER.rstrip("\n") + R)
    out(W + " 35B-parameter MoE · running on this iPad's GPU · no cloud · no Mac" + R)
    out(D + " " + "─" * 66 + R)

    def row(tag, text, secs=None):
        t = f"{secs:6.2f}s" if secs is not None else "       "
        out(f" {G}[ ok ]{R} {D}{t}{R}  {W}{tag:<9}{R} {D}{text}{R}")

    ios = platform.ios_ver() if hasattr(platform, "ios_ver") else None
    osname = f"{ios.system} {ios.release}" if ios and ios.release else f"{platform.system()} {platform.release()}"
    row("device", f"{os.uname().machine} · {ram_gb():.0f} GB RAM · {osname}")
    msl_lines = gpu_source().count("\n")

    def on_step(name, secs, **i):
        log(event="boot", step=name, s=round(secs, 3), **i)
        if name == "model":
            row("weights", f"{os.path.basename(a.main)} {gb(os.path.getsize(a.main)):.2f} GB + "
                f"{os.path.basename(a.engram)} {gb(os.path.getsize(a.engram)):.2f} GB, read from flash", secs)
        elif name == "tokenizer":
            row("tokenizer", f"{i['vocab']:,} tokens", secs)
        elif name == "metal":
            how = f"in {i['compile_s']:.1f} s" if i["compile_s"] >= 0.1 else "(iPadOS shader cache)"
            row("metal", f"{i['gpu']} · {msl_lines:,} lines of Metal compiled on the device {how}", secs)
        elif name == "preload":
            row("resident", "dense weights on the GPU", secs)
        elif name == "cache":
            row("memory", f"{i['avail'] / 2**30:.1f} GB free for the app · expert cache "
                f"{i['cache'] / 2**30:.1f} GB", secs)

    E = Engine(a, log=on_step)
    out(D + " " + "─" * 66 + R)

    msgs = [{"role": "system", "content": SYSTEM}]
    total_n, total_s = 0, 0.0
    for q in QUESTIONS:
        out()
        out(f" {C}{B}you ▸{R} {W}", end="")
        typed(q)
        out(R)
        msgs.append({"role": "user", "content": q})
        out(f" {G}{B}qwen4 ▸{R} \0337{D}thinking on the GPU…{R}", end="")
        first = [True]
        wrap = Wrap(len(" qwen4 ▸ "))

        def on_text(piece):
            if first[0]:
                OUT.write("\0338\033[K" + W)
                first[0] = False
            wrap.write(piece)
        text, st = E.generate(msgs, a.max_tokens, on_text=on_text)
        msgs.append({"role": "assistant", "content": text})
        log(event="answer", q=q, text=text, **{k: st[k] for k in ("prompt_tokens", "prefill_tokens", "prefill_s",
                                                                   "completion_tokens", "decode_s", "decode_tok_s")})
        n, s = st["completion_tokens"], st["decode_s"]
        total_n, total_s = total_n + n, total_s + s
        out(R)
        out(f" {Y}⚡ {B}{st['decode_tok_s'] or 0:.1f} tok/s{R}{Y} · {n} tokens · {st['ms_per_token'] or 0:.0f} ms/token"
            f" · prefill {st['prefill_tokens']} tok · cache hits {100 * st['cache_hit_rate']:.0f}%"
            f" · thermal {THERMAL.get(st['thermal'], st['thermal'])}{R}")
    out()
    out(D + " " + "─" * 66 + R)
    out(f" {G}{B}all of it ran on this iPad:{R} {W}{total_n} tokens at {total_n / total_s:.1f} tok/s average,"
        f" no network{R}")
    out(f" {D}github.com/ohernandezdev/qwen4-ipad-engine{R}")
    OUT.write("\033[J\033[0m\033[?25h\n")  # paint the rest black, then restore the terminal
    OUT.flush()
    log(event="done", tokens=total_n, tok_s=total_n / total_s)


if __name__ == "__main__":
    main()
