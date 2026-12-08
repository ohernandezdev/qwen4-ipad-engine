#!/usr/bin/env python3
"""Small-model head-to-head on public benchmarks, through llama.cpp (llama-server, CPU).

  eval_small_models.py sample  out/questions.json [--en 80] [--es 60] [--seed 7]
  eval_small_models.py run     out/questions.json <model.gguf> <label> out/results.jsonl

`sample` (with EVAL_PARQUET_EN / EVAL_PARQUET_ES pointing at the downloaded test parquet files)
draws a fixed random sample from MMLU-Pro (English, TIGER-Lab/MMLU-Pro test) and
MMLU-ProX (Spanish, li-lab/MMLU-ProX es test) via the Hugging Face datasets-server API.
`run` starts llama-server on the model, asks every question with greedy decoding and
reasoning off, and records the chosen letter. Accuracy is printed per language.
Stdlib only.
"""
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request

API = "https://datasets-server.huggingface.co"
LLAMA_SERVER = os.environ.get("LLAMA_SERVER", os.path.expanduser("~/tools/llama.cpp-unsloth-b12966/llama-server"))
PORT = int(os.environ.get("EVAL_PORT", "18112"))
LETTERS = "ABCDEFGHIJ"


def get(url, timeout=60):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.load(r)
        except Exception:
            time.sleep(2 + attempt * 3)
    raise RuntimeError(f"GET failed: {url}")


def rows(dataset, config, split, offset, length=1):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    return [r["row"] for r in get(f"{API}/rows?{q}")["rows"]]


def size(dataset, config, split):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config})
    d = get(f"{API}/size?{q}")
    for s in d["size"]["splits"]:
        if s["split"] == split and s["config"] == config:
            return s["num_rows"]
    raise KeyError((dataset, config, split))


def norm_row(r, lang):
    opts = r.get("options")
    if opts is None:  # MMLU-ProX keeps option_0..option_9
        opts = [r[f"option_{i}"] for i in range(10) if r.get(f"option_{i}") not in (None, "", "N/A")]
    return {"lang": lang, "question": r["question"], "options": opts, "answer": r["answer"], "category": r.get("category", "")}


def local_rows(path):
    """All rows of a downloaded parquet file (needs pyarrow); the datasets-server API rate-limits per-row reads."""
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def sample(out, n_en=80, n_es=60, seed=7):
    rnd = random.Random(seed)
    qs = []
    local = {"en": os.environ.get("EVAL_PARQUET_EN"), "es": os.environ.get("EVAL_PARQUET_ES")}
    for ds, cfg, lang, n in (("TIGER-Lab/MMLU-Pro", "default", "en", n_en), ("li-lab/MMLU-ProX", "es", "es", n_es)):
        if local[lang]:
            allr = local_rows(local[lang])
            for off in rnd.sample(range(len(allr)), n):
                qs.append(norm_row(allr[off], lang) | {"src": f"{ds}:{off}"})
            continue
        total = size(ds, cfg, "test")
        for off in rnd.sample(range(total), n):
            qs.append(norm_row(rows(ds, cfg, "test", off)[0], lang) | {"src": f"{ds}:{off}"})
    json.dump(qs, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"{len(qs)} questions -> {out}")


def prompt(q):
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(q["options"]))
    if q["lang"] == "es":
        return (f"Responde a la siguiente pregunta de opción múltiple. Contesta solo con la letra de la opción correcta.\n\n"
                f"Pregunta: {q['question']}\nOpciones:\n{opts}\nRespuesta:")
    return (f"Answer the following multiple choice question. Reply with only the letter of the correct option.\n\n"
            f"Question: {q['question']}\nOptions:\n{opts}\nAnswer:")


def parse_letter(text, n):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\b([A-J])\b", text)
    return m.group(1) if m and LETTERS.index(m.group(1)) < n else None


def run(qfile, model, label, out):
    qs = json.load(open(qfile))
    # EVAL_WRAP="local-ai run --" keeps the server inside a capped systemd scope (never load a model bare from a shell);
    # EVAL_NGL=99 puts every layer on the GPU when it is free.
    wrap = os.environ.get("EVAL_WRAP", "").split()
    srv = subprocess.Popen(wrap + [LLAMA_SERVER, "-m", model, "-ngl", os.environ.get("EVAL_NGL", "0"), "-t", "16", "-c", "4096",
                                   "--jinja", "--host", "127.0.0.1", "--port", str(PORT)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(180):
            try:
                if get(f"http://127.0.0.1:{PORT}/health", timeout=2).get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(1)
        ok = {"en": [0, 0], "es": [0, 0]}
        t0 = time.time()
        with open(out, "a") as fo:
            for q in qs:
                body = json.dumps({"messages": [{"role": "user", "content": prompt(q)}], "temperature": 0, "max_tokens": 16,
                                   "chat_template_kwargs": {"enable_thinking": False}}).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    text = json.load(r)["choices"][0]["message"]["content"] or ""
                got = parse_letter(text, len(q["options"]))
                hit = got == q["answer"]
                ok[q["lang"]][0] += hit
                ok[q["lang"]][1] += 1
                fo.write(json.dumps({"model": label, "src": q["src"], "lang": q["lang"], "answer": q["answer"], "got": got,
                                     "hit": hit, "raw": text[:80]}, ensure_ascii=False) + "\n")
                fo.flush()
        dt = time.time() - t0
        print(f"{label}: en {ok['en'][0]}/{ok['en'][1]}  es {ok['es'][0]}/{ok['es'][1]}  "
              f"total {(ok['en'][0] + ok['es'][0]) / max(1, ok['en'][1] + ok['es'][1]):.1%}  ({dt:.0f} s)")
    finally:
        srv.terminate()
        srv.wait(30)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "sample":
        kw = {"n_en": 80, "n_es": 60, "seed": 7}
        for k, v in zip(a[2::2], a[3::2]):
            kw[{"--en": "n_en", "--es": "n_es", "--seed": "seed"}[k]] = int(v)
        sample(a[1], **kw)
    elif a and a[0] == "run":
        run(*a[1:5])
    else:
        print(__doc__)
