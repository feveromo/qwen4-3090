# 2026-12-08 Lab tooling: measure real use first

Copied from the author's research notes ([index](../README.md)). Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

The lab measured synthetic prompts only. This round adds instruments for real use, then uses them to re-rank the leads
of the seppia / qwen4_fast survey (author's notes, not copied here). Runtime v7q, profile `qwen4gsq`.

## What was built

| Piece | Where | What it gives |
|---|---|---|
| `reqlog` line | runtime v7q (`tools/server/server-context.cpp`) | one JSON line per finished request: cached / new prompt tokens and time, generated tokens and time, draft counts, cumulative counters per drafter |
| Request log | `~/Dev/ai/llamacpp-local/bin/request-log` -> `~/.local/state/llamacpp-local/requests.jsonl` | every real request kept for good (numbers only), with the harness (`pi2`, `omp2`, ...) and model loads; runs after every service stop; back-filled from the journal to 2026-12-07 |
| `workload.py` | `tools/` | server time per depth band, re-reads, drafter counts; `--gain` prices a speedup in seconds saved on real use |
| `verify-cost.py` | `tools/` | ms per verify pass of W draft tokens at depth D, in the real decode loop |
| `draft-sim.py` | `tools/` | real pi2 / omp2 sessions replayed through copy-drafting policies, priced with `verify-cost.py` |
| NVTX node ranges | runtime v7q (`GGML_CUDA_NVTX=1`), `speed-bench.py profile --nvtx`, `tools/nsys_stages.py` | GPU time per model stage and the bandwidth roofline of each weight product |
| `conditions.json` | `benchlib.Server`, every run | governor, load, other GPU processes; SM clock, temperature, power, throttle reasons once a second |
| `build-tree.sh`, `greedy-cmp.py`, `greedy-diff.py` | `tools/` (the last two promoted from `reports/qwen4-upstream-20261207/tools/`) | a worktree built like the live runtime; same-output check |

v7q = v7p + the `reqlog` line and the NVTX ranges. Greedy text with MTP drafting is identical to v7p on 6 prompts and
the speed is within noise; adopted (README of llamacpp-local, Runtime).

## 1. Real use is decode

Request log, 2026-12-07 to 2026-12-08: 343 requests, mostly pi2 and omp2 coding sessions 64K-192K deep.

| Depth | Requests | New prompt tokens | Prefill s | Prefill tok/s | Generated | Decode s | Decode tok/s | Accept length | Share of time |
|---|---|---|---|---|---|---|---|---|---|
| 0-8K | 52 | 113,025 | 32.8 | 3,450 | 17,584 | 82.6 | 212.8 | 2.14 | 4.8% |
| 8K-32K | 13 | 79,279 | 21.5 | 3,683 | 32,352 | 171.0 | 189.2 | 2.09 | 8.0% |
| 32K-64K | 19 | 49,377 | 17.1 | 2,881 | 65,979 | 305.7 | 215.8 | 2.67 | 13.4% |
| 64K-128K | 111 | 232,883 | 84.4 | 2,758 | 182,940 | 877.3 | 208.5 | 2.57 | 39.8% |
| 128K-192K | 100 | 61,167 | 36.8 | 1,662 | 93,131 | 539.9 | 172.5 | 2.48 | 23.9% |
| 192K+ | 48 | 27,966 | 17.9 | 1,558 | 40,077 | 229.0 | 175.0 | 2.58 | 10.2% |

Decode is 2,206 s of 2,416 (91%); prefill 211 s (9%). The median new prompt of a turn is 200-300 tokens: the prompt
cache works (7 full re-reads, 19 s in all). What a gain is worth on this workload (`workload.py --gain`):

| Gain | Server time saved |
|---|---|
| prefill +17% at every depth (the survey's leads 2-6 together, at their estimate) | 1.3% |
| prefill +17% at 64K and deeper | 0.8% |
| decode +10% at every depth | 8.3% |
| decode +10% at 128K and deeper | 2.9% |

So the survey's prefill leads are worth about a sixth of what a decode gain of half their size is worth. Caveat: two
days and a few sessions; the log grows with every session, rerun `workload.py` before ranking again.

## 2. Verify-pass cost

`verify-cost.py`: the model copies a 1,100-token code block verbatim (greedy), with ngram-mod at n-min = n-max = W, so
each draft is W tokens and all are accepted; t(W) = (decode time - plain steps x t1) / cycles. ms per pass:

| Draft W | depth 0 | 64K | 128K | ms per token at full accept (0K) |
|---|---|---|---|---|
| plain (1 token) | 6.07 | 6.20 | 6.37 | 6.07 |
| 4 | 15.97 | 16.75 | 16.92 | 3.19 |
| 8 | 22.55 | 24.36 | 24.81 | 2.51 |
| 16 | 27.57 | 29.80 | 30.03 | 1.62 |
| 32 | 39.25 | 41.97 | 42.32 | 1.19 |
| 64 | 54.17 | 58.31 | 59.66 | 0.83 |
| 128 | 77.19 | 85.05 | 86.43 | 0.60 |
| MTP (3 per cycle) on the same text | | | | 2.87 (3.15 at 128K) |

A short pass is dear because each extra token brings its own 8 experts: 5 tokens cost 2.6 plain steps. The wide end
matches qwen4_fast's figure (0.6 ms per token at 128). Depth adds little (3-12%).

The prompt path is not a proxy for this: a 1-token chunk at 64K through `speed-bench.py depth` takes 28 ms against 6.2
ms in decode, also on a shape's third repeat.

**The checkpoint.** With MTP at n-max 2 the recurrent rollback slots are 2 (`n_rs_seq`). A longer draft (every
ngram-mod draft) copies the recurrent state to the host before its pass, and a partial accept copies it back and
decodes the accepted tokens a second time (`server-context.cpp`, `use_ckpt_tgt`). `LLAMA_TEST_N_RS_SEQ=128` gives
128 slots, so drafts roll back by v7p's replay instead: W=4 16.0 -> 12.7 ms, W=16 27.6 -> 25.4, but the plain step
6.07 -> 7.23 ms (+19%) and W=64 54.2 -> 58.1, W=128 77.2 -> 91.0. Greedy text identical. The checkpoint costs about
4.4 ms per long draft; more slots are not the fix.

## 3. Copy drafting on real sessions

`draft-sim.py`, 10 sessions since 2026-12-01 (pi2 and omp2), 750,563 generated tokens. Saved time is a share of the
MTP-only decode time, with MTP priced at its verbatim-code rate (lo, the conservative end) and at the request log's
average rate (hi). "now" is the live runtime with the checkpoint and its restore; "ideal" is a free rollback.

| Policy | Drafts | Accept rate | Accepted per draft | Tokens covered | Saved, now | Saved, ideal |
|---|---|---|---|---|---|---|
| ngram 24/16-64 (live) | 3,548 | 0.36 | 22.8 | 11.2% | -0.7 .. +3.9% | +1.8 .. +6.3% |
| ngram 12/4-64 | 9,414 | 0.20 | 12.6 | 17.1% | -9.1 .. -2.2% | -2.8 .. +4.1% |
| copy 4/8-128 (qwen4_fast) | 81,812 | 0.25 | 2.6 | 38.8% | -56 .. -40% | -23 .. -7% |
| copy 8/8-128, match >= 12 | 10,541 | 0.50 | 11.0 | 16.8% | -2.5 .. +4.3% | +2.3 .. +9.0% |

qwen4_fast's short-key drafter covers the most tokens and loses the most: most of its drafts are short and fail, and
here a short pass costs 2.6-3.7 plain steps. The live ngram-mod is about break-even. The best policy tried is worth
+2 to +9% of decode only with a free rollback. Survey lead 1 is rejected as written.

Model limits: accepts are counted against the realized output (at temperature 1 this is the acceptance chance of a
fixed draft in expectation); the system prompt and tool schemas are a fixed 15,000-token offset; MTP's cost on the
tokens a copy draft would cover lies between the two references.

## 4. Where decode time goes at 128K

`speed-bench.py profile --profile qwen4gsq --depth 131072 --decode --tokens 128 --nvtx` (greedy, MTP; 128 tokens in
43 cycles; CUDA graphs off for the ranges. The GPU kernel time per cycle, 9.4 ms, matches the wall time of an MTP cycle
with graphs on in `verify-cost.py` at 128K, 9.45 ms, so launch gaps are not the cost). 404.5 ms of kernels, 3.16 ms per token:

| Stage | ms | Share | Roofline |
|---|---|---|---|
| expert gate + up (fused) | 52.0 | 12.9% | <= 69% |
| expert down | 37.2 | 9.2% | <= 54% |
| attention input (`attn_qkv_gate`) | 30.1 | 7.4% | 74% |
| output (lm_head) | 21.9 | 5.4% | 92% |
| hyper-connection inject (attn + ffn) | 22.8 | 5.6% | 40% |
| shared expert (gate, up, down) | 21.3 | 5.3% | 28-32% |
| indexer top-k | 16.1 | 4.0% | - |
| router (`ffn_gate_inp`) | 15.7 | 3.9% | 28% |
| delta-net output (`ssm_out`) | 15.6 | 3.9% | 53% |
| elementwise (SCALE, RMS_NORM, GET_ROWS, SIGMOID, MUL, ADD) | 94 | 23% | about 21K launches, 5 us each |

Expert bytes are upper bounds for multi-token passes (tokens of one pass can share experts), so their roofline is too.
All weight products: 251 ms for at most 134 GB, 534 GB/s; at 90% of 936 GB/s, 160 ms. The GPU sat at its 350 W
power cap in 94% of the samples (SM 1,725 of 2,100 MHz), as in the verify runs.

## Leads, ranked by `workload.py`

1. **Small decode products (router, shared expert, hyper-connection injects): 60 ms per 128 tokens at 28-40% of the
   roofline.** Each reads only 1-2 MB per layer visit, too little to fill the GPU. The router and the shared expert's
   gate and up read the same normalized input and could be one kernel; the two injects sit at different points of a
   layer and need a better small-matrix kernel instead. At the dense products' 70% they would take about 28 ms:
   ceiling about 31 ms of 404 (8% of decode kernel time; the weights do not depend on depth, so it holds at every
   depth: about 7% of server time). Next: `test-backend-ops` perf of these shapes, then the kernel.
2. **Elementwise chains: 94 ms in about 21K launches.** Find which chains remain unfused per layer visit (`--by label`
   on the same capture) and fold them into the neighbouring kernels. Ceiling maybe half of it.
3. **Expert products at <= 54-69%.** Decode-side counterpart of survey lead 2.
4. **Indexer top-k at 128K: 16 ms** (survey lead 6, one-pass top-k), now weighted for decode, not prefill.
5. **Power cap.** Decode is memory-bound but draws 340 W; a locked or lower SM clock might hold decode speed at less
   power (and fewer cap stalls). Test with `nvidia-smi -lgc` against `speed-bench.py run`.
6. Copy drafting: only with a cheap rollback; ceiling +2 to +9% of decode. Behind 1-3.
7. The survey's prefill leads 2-6: together about 1.3% of server time on current use. Behind everything above unless
   use shifts to long cold prompts.

## Round 2: decide better, test in real use, find the real kernel costs

### Added

- `tools/ab.py`: paired A/B. Blocks in ABBA BAAB order, a fresh server per block, one unrecorded lead-in block. It
  prints the effect per category with a 95% t interval over the pairs and the minimum detectable effect (MDE), and
  gives a verdict only when the interval excludes 0 and the effect reaches a 1% margin. It also checks greedy text
  identity, records conditions and peak VRAM per arm, and takes `pre=`/`post=` host hooks (clock locks) and `--depth`.
  A/A: MDE 0.93% (code) and 1.15% (prose) at depth 0 with 4 pairs, 2 GPU minutes. At 128K the MDE is about 4%: greedy
  text does not repeat between blocks there, even within one arm, so each block decodes different text.
- `llamacpp-local-try` (in llamacpp-local): the next service start runs a candidate build, with env variables and
  server flags, for real pi2 / omp2 sessions. The request log tags each request with the build (`v7r+env`), so
  `workload.py --refresh --by runtime` compares real decode speed per build and depth band. `--off` goes back.
- `workload.py --by runtime|profile|harness|day` and `--sessions` (time per turn from the session files).
- `nsys_stages.py --kernels`: splits each graph node by the CUDA kernel that ran in it.
- `ncu-kernels.py`: Nsight Compute at decode shapes on the real server (DRAM and SM % of peak, occupancy, grid),
  with `--kernel REGEX` (kernel replay costs 1-3 s per launch here, so profile only suspects).
- `quality-eval.py`: flips (pass -> fail, fail -> pass of the same task and seed) and an exact McNemar p.
- `session-corpus.py` + `llama-perplexity --parse-special` (v7r): KLD on real agent text.
- `draft-sim.py`: prices a replay runtime from a measured curve (`--replay-cost`, `--rs-n`).

### What it showed

1. **Clock lock rejected.** `-lgc 1500` cut power from 340 to 222 W but decode by 13.5%.
2. **Agent text has a high KLD floor on Qwen4.** Two equivalent computations differ by mean KLD 0.36-0.45 at 8K and
   32K, median 0.01, PPL ratio 1.00 +- 0.01. At 2K (no top-k key choice) it is 0.075. The sparse attention's top-2048
   key choice flips under rounding on repetitive tool output. On agent text, judge a change by the median and the PPL
   ratio, not by the mean.
3. **The checkpoint can go cheaply.** The old 128-slot replay ring cost +19% on every plain step. v7r folds the ring
   once 3 rows are pending (`LLAMA_RS_FOLD`, default 3), so the ring's size no longer costs per step: with 64 slots the
   plain step is 6.14 ms (v7q 6.07, not resolved by ab.py) and a 4-token pass drops from 16.0 to 11.6 ms. Long replay
   rings still cost in the pass itself (W=64: 58.1 against 54.2 ms with the checkpoint). Hence 16 slots with n-gram
   drafts of at most 16. On real sessions (`draft-sim.py`) that saves 1.9-6.5% of decode, against -0.7..+3.9% for
   the live setting. On the bench it shows no difference (+0.5% at depth 0, -1.1% at 128K, both inside the
   interval): the bench prompts rarely draft by n-gram. The test that can decide it is real use.
4. **The "elementwise" decode time is fused chains with hidden products.** Split by kernel (128K, 404.5 ms per 128
   tokens):

| Kernel (node it runs in) | ms | per launch | why it is a lead |
|---|---|---|---|
| `mul_mat_vec_q` (dense quantized products, 3 columns) | 91.1 | 8.1 us | 56% of bandwidth; at 80% about 27 ms less |
| `mul_mat_vec_q_moe_glu` / `_moe_rg` (experts) | 48.7 / 31.8 | 27 / 18 us | 70% / 60% |
| `hc_up_pre_multi_kernel` (SCALE: hc_up 256 -> 8192 Q8_0, sigmoid, stream mean) | 24.9 | 7.2 us | 2.2 MB of weights in 7.2 us: about 33% |
| `inkling_router_topk_f32` (router + top-k) | 15.7 | 8.1 us | F32 weights at 28%; one block per expert, then a serial top-k |
| `dsv4_hc_post_norm_f32` | 14.3 | 3.9 us | tiny data; launch-bound |
| `gated_delta_net_replay_cuda` (RMS_NORM node) | 14.1 | 10.4 us | about 4 MB of state per layer: about 40% |
| `mul_mat_vec_f_few_bf16` | 12.8 | 3.8 us | 32% |
| indexer top-k / attention / indexer | 16.1 / 15.1 / 7.6 | | grow with depth |

5. **Nsight Compute says why** (`ncu-kernels.py --kernel ...`, depth 0, 150 launches of layers 18-27, 2-column
   passes; kernel replay times, cold):

| Kernel | us | DRAM % of peak | grid x block | finding |
|---|---|---|---|---|
| `mul_mat_vec_q`, large (attn_qkv_gate 2048 x 12288) | 23-28 | 79-81 | 3072 x 32 | at its roofline |
| `mul_mat_vec_q`, all 63 | 9.5 avg | 58 | | the small dense products pull the average down |
| `mul_mat_vec_q_moe_glu` | 23.7 | 61 | 2048 x 64 | 109 registers, occupancy 31% |
| `mul_mat_vec_q_moe_rg` (down) | 16.0 | 52 | 2048 x 64 | |
| `hc_up_pre_multi_kernel` | 7.4 | 41 | **64** x 1024 | 64 blocks for 82 SMs, one block per SM (launch bounds): 18 SMs idle |
| `dsv4_hc_post_norm_f32` | 4.9 | 4 | **32** x 256 | 32 blocks: latency-bound |
| `inkling_router_topk_f32` | 9.7 | 28 | 256 x 256 | the serial top-k tail in the last block |
| `mul_mat_vec_f_few_bf16` | 4.7 | 36 | 175 x 128 | occupancy 18% |
| `gated_delta_net_replay_cuda` | 7.5 | 27 | 256 x 128 | |

### Leads now (decode kernel time at 128K, 404.5 ms per 128 tokens)

1. **The two hyper-connection kernels are underfilled** (`hc_up_pre_multi_kernel` 24.9 ms, `dsv4_hc_post_norm_f32`
   14.3 ms). More, smaller blocks: the up kernel maps lane to column for the token mix, so this is a rewrite of its
   tail, not a launch change. Ceiling about 15-20 ms (4-5%), exact arithmetic possible.
   **Done** in v7r: 15% faster per call, same output; the cause was code generation and load scheduling, not
   underfill ([hc kernels](2026-12-08-hc-kernels.md)).
2. **Real-use test of 16 replay slots + n-gram n-max 16** (`llamacpp-local-try`): simulated +1.9..6.5% of decode,
   no cost on the bench.
3. **Router + top-k at 28%** (15.7 ms): split the top-k tail off the logits pass, or overlap it. Ceiling about 9 ms.
4. **Small dense products and BF16 few-column products at 32-58%** (about 25 ms of headroom together).
5. **Expert products at 52-61%** under replay (70% / 60% in the nsys timing).
6. Indexer top-k and attention grow with depth (16 + 15 ms at 128K).

### Skipped, and why

- Cost-aware MTP draft length (research lead 1): p-min thresholds and adaptive MTP length were measured and rejected
  on 2026-12-06 (n-max 2 plain was best). The new simulator could re-price it, but MTP acceptance is already 0.6-0.75
  at 2 tokens and the 3-column pass is the cheapest wide pass.
- A megakernel or persistent decode kernel: very high effort. The per-kernel table above gives cheaper first steps.
- Locking clocks for repeatability: it changes what is measured (-13.5%); paired blocks handle drift instead.
- A large agentic eval suite: the 23-task gate with flips and McNemar is the routine check; agentic suites stay
  occasional anchors (research note).

## Evidence

- Request log: `~/.local/state/llamacpp-local/requests.jsonl` (`workload.py` reproduces the tables).
- Greedy v7p / v7q: `reports/lab-tooling-20261208/greedy-v7p`, `greedy-v7q`; patch `reports/lab-tooling-20261208/patches/v7q/`.
- Verify cost: `reports/bench/verify/20261208-073536-v7q-qwen4gsq`, `reports/bench/verify/20261208-074350-v7q-rs128`.
- Prompt-path chunks (rejected method): `reports/bench/depth/20261208-073104-v7q-verify-cost`.
- Draft simulation: `tools/draft-sim.py --since 2026-12-01` (tokenizations cached in `~/.cache/llm-lab/draft-sim`).
- Decode profile: `reports/bench/profile/20261208-074605-v7q-decode-128k-nvtx` (`nsys_stages.py capture.nsys-rep --by stage|op|label [--kernels]`).
- Round 2: `reports/bench/ab/20261208-*`, `reports/bench/kld/20261208-08*-agent*`, `reports/bench/verify/20261208-081130-v7r-fold3-rs64-full`, `reports/bench/ncu/20261208-083000-small-kernels-d0`; v7r branch `next` (`~/Dev/ai/llama.cpp-builds/v7r`).
