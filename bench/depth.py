#!/usr/bin/env python3
"""Prompt reads and decode speed against depth on a running llama-server, the method of the recipe's depth table.

From an empty slot, for each depth D: fill to D with data/corpus-depth-v1.txt (token ids, no chat template; a fill is
a long read like a cold prompt), then a 2K and an 8K chunk on top (each timed), then decode at that depth: the first code
and the first prose prompt of speed-prompts.json, rendered with the chat template (thinking off) and appended to the
cached tokens, 256 tokens each, temperature 1 / top-p 0.95 / top-k 20, 2 runs each. Only the appended prompt is read;
decode tok/s is the server's own timing.

Start the server as for the recipe's numbers (no n-gram drafting, no host prompt cache) at a context that holds the
deepest point:  NGRAM= CACHE_RAM=0 CTX=393216 ./qwen4-server
usage: bench/depth.py [--url ...] [--api-key KEY] [--depths 0,131072,262144,368640] [--out depth.json]"""
import argparse
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
ap.add_argument("--depths", default="0,131072,262144,368640")
ap.add_argument("--chunks", default="2048,8192")
ap.add_argument("--decode-tokens", type=int, default=256)
ap.add_argument("--out", default="depth.json")
a = ap.parse_args()
HEAD = {"Content-Type": "application/json", **({"Authorization": f"Bearer {a.api_key}"} if a.api_key else {})}
depths = sorted(int(x) for x in a.depths.split(","))
chunks = [int(x) for x in a.chunks.split(",") if x]


def post(path, body):
    req = urllib.request.Request(a.url + path, json.dumps(body).encode(), HEAD)
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def completion(tokens, n_predict=1, **fields):
    t = post("/completion", {"prompt": tokens, "n_predict": n_predict, "cache_prompt": True, "seed": 1, **fields}).get("timings", {})
    return {k: t.get(k) for k in ("prompt_n", "cache_n", "prompt_per_second", "predicted_n", "predicted_per_second",
                                  "draft_n", "draft_n_accepted")}


spec = json.load(open(HERE / "speed-prompts.json"))
prompts = [next(i for i in spec["decode"]["items"] if i["category"] == c) for c in ("code", "prose")]
tokens = post("/tokenize", {"content": (HERE / "data/corpus-depth-v1.txt").read_text()})["tokens"]
assert len(tokens) >= depths[-1] + sum(chunks), "the corpus is shorter than the deepest point"
suffix = {}
for p in prompts:
    r = post("/apply-template", {"messages": [{"role": "user", "content": p["prompt"]}],
                                 "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}})
    suffix[p["id"]] = post("/tokenize", {"content": "\n\n" + r["prompt"], "parse_special": True})["tokens"]
completion(tokens[:2048])  # warm-up
completion(post("/tokenize", {"content": "Reset. 0 1 2 3"})["tokens"])  # empty the slot
rows, cur = [], 0
for d in depths:
    if d > cur:
        rows.append({"kind": "fill", "from": cur, "to": d, **completion(tokens[:d])})
        cur = d
        print(f"fill {rows[-1]['from']:>7} -> {d:>7}: {rows[-1]['prompt_per_second']:7.0f} tok/s", flush=True)
    for c in chunks:
        rows.append({"kind": "chunk", "depth": d, "chunk": c, **completion(tokens[:cur + c])})
        cur += c
        print(f"chunk {c:5d} at {d:>7}: {rows[-1]['prompt_per_second']:7.0f} tok/s", flush=True)
    for p in prompts:
        for run in range(2):
            r = completion(tokens[:cur] + suffix[p["id"]], a.decode_tokens, ignore_eos=True, seed=100 + run,
                           temperature=1.0, top_p=0.95, top_k=20, min_p=0.0)
            rows.append({"kind": "decode", "depth": cur, "category": p["category"], "run": run + 1, **r})
            print(f"decode {p['category']:5s} at {cur:>7}: {r['predicted_per_second']:7.1f} tok/s", flush=True)
summary = {}
for r in rows:
    if r["kind"] == "fill":
        summary[f"fill {r['from']}-{r['to']}"] = [r["prompt_per_second"]]
    elif r["kind"] == "chunk":
        summary[f"chunk {r['chunk']} at {r['depth']}"] = [r["prompt_per_second"]]
    else:
        summary.setdefault(f"decode {r['category']} at {r['depth']}", []).append(r["predicted_per_second"])
summary = {k: round(statistics.median(v), 0 if k.startswith(("fill", "chunk")) else 1) for k, v in summary.items()}
json.dump({"summary": summary, "rows": rows, "date": time.strftime("%Y-%m-%d %H:%M:%S")}, open(a.out, "w"), indent=1)
print(json.dumps(summary, indent=1))
