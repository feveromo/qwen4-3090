#!/usr/bin/env python3
"""Decode and prompt-read speed against a running llama-server, the method of the recipe's speed numbers.

Prompts: speed-prompts.json (3 code and 3 prose decode prompts, 768 tokens each; two 8K-token prompts read cold).
Thinking off, the server's own sampler (qwen4-server: temperature 1, top-p 0.95, top-k 20), no prompt cache, a fixed
seed per run. Two warm-up requests first (CUDA and graph setup), then RUNS rounds over all prompts, round-robin so
thermal drift spreads over all of them. Per prompt the median of the runs; per category the mean of those medians.
A decode run that stopped before 768 tokens is left out of the median.

Start the server as for the recipe's numbers: no n-gram copy drafting (its table outlives a request, so a repeated prompt
copies the earlier output) and no host prompt cache:
    NGRAM= CACHE_RAM=0 ./qwen4-server
usage: bench/speed.py [--url http://127.0.0.1:8080] [--api-key KEY] [--runs 3] [--out speed.json]
Peak VRAM of the server process is sampled with nvidia-smi while the bench runs."""
import argparse
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--out", default="speed.json")
a = ap.parse_args()
HEAD = {"Content-Type": "application/json", **({"Authorization": f"Bearer {a.api_key}"} if a.api_key else {})}


def chat(content, **fields):
    body = {"messages": [{"role": "user", "content": content}], "cache_prompt": False, "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False}, **fields}
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), HEAD)
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


class Peak(threading.Thread):
    """Largest nvidia-smi used_memory of any llama-server process while the bench runs."""
    def __init__(self):
        super().__init__(daemon=True)
        self.mib, self.stop = 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                pids = set(subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True).stdout.split())
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                for line in out.splitlines():
                    pid, used = (x.strip() for x in line.split(","))
                    if pid in pids:
                        self.mib = max(self.mib, int(used))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stop.wait(1.0)


spec = json.load(open(HERE / "speed-prompts.json"))
items = [{**i, "kind": "decode", "max_tokens": spec["decode"]["max_tokens"], "text": i["prompt"]} for i in spec["decode"]["items"]]
items += [{**i, "kind": "prefill", "max_tokens": spec["prefill"]["max_tokens"],
           "text": (HERE / i["corpus"]).read_text() + "\n\n" + i["question"]} for i in spec["prefill"]["items"]]
peak = Peak()
peak.start()
for item in items[:1] + items[3:4]:
    chat(item["text"], max_tokens=32)
rows = []
for n in range(a.runs):
    for item in items:
        t = chat(item["text"], max_tokens=item["max_tokens"], seed=3407 + n).get("timings", {})
        drafted, accepted = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
        valid = t.get("predicted_n") == item["max_tokens"] if item["kind"] == "decode" else \
            not t.get("cache_n") and (t.get("prompt_n") or 0) > 1000
        rows.append({"run": n + 1, "id": item["id"], "kind": item["kind"], "category": item["category"], "valid": valid,
                     "decode_tps": t.get("predicted_per_second"), "prefill_tps": t.get("prompt_per_second"),
                     "prompt_n": t.get("prompt_n"), "predicted_n": t.get("predicted_n"),
                     "acceptance": accepted / drafted if drafted else None})
        r = rows[-1]
        print(f"run {n + 1} {item['id']:20s} decode {r['decode_tps'] or 0:7.1f}  prefill {r['prefill_tps'] or 0:7.0f}  "
              f"accept {r['acceptance'] or 0:.3f}{'' if valid else '  (invalid, not counted)'}", flush=True)
peak.stop.set()
summary = {}
for cat in ("code", "prose"):
    dec = [statistics.median(r["decode_tps"] for r in rows if r["id"] == i["id"] and r["valid"])
           for i in items if i["kind"] == "decode" and i["category"] == cat]
    acc = [statistics.median(r["acceptance"] for r in rows if r["id"] == i["id"] and r["valid"] and r["acceptance"])
           for i in items if i["kind"] == "decode" and i["category"] == cat]
    pre = [statistics.median(r["prefill_tps"] for r in rows if r["id"] == i["id"] and r["valid"])
           for i in items if i["kind"] == "prefill" and i["category"] == cat]
    summary[cat] = {"decode_tps": round(statistics.mean(dec), 1), "acceptance": round(statistics.mean(acc), 3),
                    "prefill_8k_tps": round(statistics.mean(pre))}
summary["peak_mib"] = peak.mib
json.dump({"summary": summary, "rows": rows}, open(a.out, "w"), indent=1)
print(json.dumps(summary))
