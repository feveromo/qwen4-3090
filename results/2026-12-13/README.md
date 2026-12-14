# Result files of 2026-12-13 (runtime `qwen4-3090-20261213`)

Raw output of the lab tools for the numbers in the top-level README, as the tools wrote them, with home-folder paths
shortened to `~`. Each run records its command, model file, build and the GPU's state before it started
(`conditions.json`). All runs were made on 2026-12-13 on an idle GPU (24,095 MiB free, nothing else on the card).

| folder | what | arm |
|---|---|---|
| `speed/20261213-221419-recipe-e6-cyber-384k` | decode (6 prompts x 768 tokens) and two 8K prompt reads, 3 runs, 384K server | recipe |
| `speed/20261213-222348-stock-0f8f3d7-e6-262144` | the same at 256K, the largest context upstream loads | upstream `0f8f3d7b9` |
| `depth/depth-recipe-384k` | fill to 0 / 128K / 256K / 360K, a 2K and an 8K read on top, decode 2 x 256 tokens per prompt; peak VRAM | recipe |
| `depth/depth-recipe-384k-b` | the 0 and 128K points again (the first walk's 128K point ran while the host was busy) | recipe |
| `depth/depth-stock-262144` | the same walk to 240K | upstream |
| `depth/depth-stock-393216` | upstream at 384K: out of memory while creating the MTP context (`server-log-tail.txt`) | upstream |
| `depth/tier-recipe-*` | peak VRAM of the 192K / 128K / 64K tiers, filled to within 6K of their size | recipe |
| `quality/recipe-e6-cyber-q3090` | the 46-request quality eval (23 tasks x 2 seeds, thinking at xhigh), 45/46; `rows.jsonl` has a hash of each answer, not its text | recipe |
| `probe-384k` | 6 codes in a 378K prompt, cold and from the cache (`recall.json`); refusal set counts; peak | recipe |
| `localmaxxing/iq3s-384k` | LocalMaxxing canonical prompts on ISTA's stock `IQ3_S` (`runs.json`) and the payloads | stock weights |
| `real-use/workload-since-2026-12-11.json` | counts and times from the author's request log, 2026-12-11 to 2026-12-13; no text | daily use |
| `donor-check.log` | Unsloth's re-uploaded `UD-IQ4_XS` file 1 against the earlier one: header and the 18 grafted tensors | - |

Reading them:
- `speed/*/summary.json`: `categories.code` / `.prose`: `decode_tps`, `prefill_tps` (the 8K reads), `acceptance`
  (draft tokens kept per draft token), `decode_noise_pct`. `runs.jsonl` has every request.
- `depth/*/result.json`: `summary` in tokens per second: `fill A-B` (a long read from A to B), `chunk C at D` (C tokens
  read on top of D), `decode code|prose at D` (median of 2 runs, with the runs). `peak_mib` is the server's peak.
- `real-use/*.json`: `bands` per prompt depth (requests, decode tok/s, `mean_accept_len` = tokens per verify step,
  `share_of_time`); `full_reads`: requests that read more than half of a prompt over 8K tokens, `cold` = the first
  request of a model process.
- Upstream ran the recipe's flags less `--cache-type-k-idx`, `--spec-draft-vocab`, `--shard` and `--mmproj`; both arms
  ran without n-gram drafting and without the host prompt cache.
