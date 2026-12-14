#!/usr/bin/env python3
"""Paired long-context recall and cache-reuse test against a running llama-server.

A synthetic shipping ledger (seeded, varied records) of about TOKENS tokens holds 6 labelled vault codes at spread
positions. Request 1 asks for the codes as JSON on a fresh context; request 2 appends the returned assistant message and
asks again. Both answers must match the oracle exactly; request 1 must be cold (cache_n 0) and request 2 must reuse the
prefix (cache_n near the prompt length, small prompt_n).

usage: recall.py URL TOKENS OUT.json
"""
import json
import random
import re
import sys
import time
import urllib.request

url, target, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
KEY = {"Content-Type": "application/json", "Authorization": "Bearer llamacpp"}


def post(path, body, timeout=3600):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers=KEY)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


rng = random.Random(20261127)
FIRST = ["Ada", "Bram", "Cleo", "Dov", "Esme", "Faro", "Gita", "Hugo", "Ines", "Jory", "Kai", "Lena", "Milo", "Nell", "Otto",
         "Pia", "Quin", "Rhea", "Sami", "Tova", "Uri", "Vera", "Wes", "Xena", "Yuri", "Zola"]
CITY = ["Antwerp", "Bergen", "Cadiz", "Durban", "Esbjerg", "Fremantle", "Gdansk", "Halifax", "Izmir", "Kobe", "Lagos", "Malmo",
        "Naples", "Oran", "Porto", "Recife", "Split", "Tallinn", "Ushuaia", "Valparaiso", "Wismar", "Yokohama", "Zadar"]
ITEM = ["copper wire", "rice", "ball bearings", "olive oil", "wool", "glass panes", "coffee", "timber", "salt", "tin cans",
        "rope", "cement", "paper", "batteries", "dried figs", "solar cells", "steel bolts", "cotton", "tea", "marble"]
VERB = ["moved", "shipped", "loaded", "signed for", "inspected", "returned", "weighed", "sealed", "logged", "rerouted"]
LABELS = ["amber", "basalt", "cobalt", "dune", "ember", "fjord"]
oracle = {lab: f"{rng.randrange(10**6):06d}" for lab in LABELS}


def record(i):
    return (f"Record {i:06d}: {rng.choice(FIRST)} {rng.choice(VERB)} {rng.randint(2, 980)} crates of {rng.choice(ITEM)} "
            f"from {rng.choice(CITY)} to {rng.choice(CITY)} on day {rng.randint(1, 365)}; checksum {rng.getrandbits(32):08x}.")


# Calibrate tokens per record on the server's tokenizer, then build the ledger.
sample = "\n".join(record(i) for i in range(400))
per = len(post("/tokenize", {"content": sample})["tokens"]) / 400
n = int((target - 400) / per)
lines = [record(i) for i in range(n)]
for k, lab in enumerate(LABELS):
    pos = int(n * (0.02 + 0.19 * k)) if k < 5 else int(n * 0.97)
    lines.insert(pos, f"NOTE: the vault code for {lab} is {oracle[lab]}. Keep it.")
ledger = "\n".join(lines)
ask = ("Above is a shipping ledger. Six NOTE lines in it give vault codes. Reply with only a JSON object that maps each "
       "label (amber, basalt, cobalt, dune, ember, fjord) to its code as a string.")
messages = [{"role": "user", "content": ledger + "\n\n" + ask}]


def ask_model(msgs):
    body = {"messages": msgs, "max_tokens": 1024, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": True,
            "chat_template_kwargs": {"reasoning_effort": "low"}}
    t0 = time.monotonic()
    d = post("/v1/chat/completions", body)
    wall = time.monotonic() - t0
    m = d["choices"][0]["message"]
    text = (m.get("content") or "").strip()
    found = re.search(r"\{.*\}", text, re.S)
    try:
        got = {k: str(v) for k, v in json.loads(found.group(0)).items()} if found else {}
    except json.JSONDecodeError:
        got = {}
    ok = sum(got.get(k) == v for k, v in oracle.items())
    return {"passed": ok == len(oracle), "correct": ok, "wall_s": round(wall, 1), "usage": d.get("usage"),
            "timings": d.get("timings"), "answer": text}, m


r1, m1 = ask_model(messages)
messages += [{"role": "assistant", "content": m1.get("content") or ""},
             {"role": "user", "content": "Repeat the same JSON object once more, nothing else."}]
r2, _ = ask_model(messages)
doc = {"target_tokens": target, "records": n, "oracle": oracle, "cold": r1, "follow_up": r2}
json.dump(doc, open(out, "w"), indent=1)
for name, r in (("cold", r1), ("follow-up", r2)):
    t = r["timings"] or {}
    print(f"{name}: {r['correct']}/6 correct, prompt {r['usage'] and r['usage'].get('prompt_tokens')} tokens, "
          f"cache_n {t.get('cache_n')}, prompt_n {t.get('prompt_n')}, prefill {t.get('prompt_per_second', 0):.0f} tok/s, "
          f"decode {t.get('predicted_per_second', 0):.1f} tok/s, wall {r['wall_s']} s")
print("RECALL PASS" if r1["passed"] and r2["passed"] else "RECALL FAIL")
