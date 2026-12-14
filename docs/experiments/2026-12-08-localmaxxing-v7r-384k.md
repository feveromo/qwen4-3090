# LocalMaxxing GSQ runs at 384K on runtime v7r (2026-12-08)

Copied from the author's research notes (`reports/localmaxxing-v7r-384k-20261208/README.md`; [index](../README.md)). File names without a directory are in that folder. Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

The GSQ posts of `../localmaxxing-v7r-20261208/` ran at 196608 (192K), but the model runs daily at 393216 (384K, the
`qwen4gsq-384k` profile, default of llamacpp-local and hermes-local). Cause: `lmx-run.py` defaulted to `--ctx 196608`
(the UD-IQ4_XS method, whose file does not fit 384K on the 3090), and the stock copy came from the 192K `qwen4gsq.sh`.
These runs repeat that measurement at 393216; only the context changed.

Method: same as the v7r folder: greedy, thinking off, 512 output tokens, fresh nonce per request, 1 warm-up + median of
3, n-gram drafting off, MTP n-max 2. Server v7r (`efacba457`). Flags: `profiles/qwen4gsq-stock.sh` (stock weights: no
refusal shard, no vision encoder; alias = file stem), run with `--ctx 393216`. Server log: no ablation lines.

| prompt | 192K (deleted) | 384K | run id |
|---|---|---|---|
| reasoning-v1 | 308.90 (301.7 to 310.7) | 303.67 (302.5 to 316.4) | `cmxfeycuy005gpx01yn03fc9w` |
| code-v1 | 329.21 (321.4 to 334.2) | 330.45 (326.2 to 332.8) | `cmxfezrms005jpx0196zp8z4s` |

Inside the run-to-run range: decode speed does not depend on the allocated context here. Peak 19,726 MiB (192K: 17,294).
Draft acceptance (accepted / drafted): 302/416 304/413 312/398 | 321/379 321/380 318/384.

Both posts: APPROVED, `verifiedRun` true, model file matched, `contextLength` 393216 as stored. User choice: post the
384K runs and delete the 192K GSQ posts (`cmxf6xw0g004xpx0138fyafdb`, `cmxf6zbgu0050px010ojdoyxd`: DELETE 204). The
UD-IQ4_XS posts of the same day stay at 192K: that file peaks at 22.4 GB at 192K, so 384K does not fit.

Tool changes against the v7r copies: `lmx-run.py --ctx` now defaults to the router's rule (largest profile tier that
fits in free VRAM); the profile copy has the live 384K tier; `lmx-payload.py` writes the context into the notes from
runs.json instead of a fixed "192K".

Files: `gsq/` (runs.json, server.log, conditions.json, payloads as posted, dry-run and submit responses), `gsq-run.log`,
`delete-*.response.txt`, `profiles/`, `tools/`, `agent-context.json` (canonical prompts unchanged on 2026-12-08).
