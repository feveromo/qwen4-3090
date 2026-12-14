# Experiment: upstream fixes and Qwen4 rollback by replay (runtime v7p, 2026-12-07/08)

Copied from the author's research notes ([index](../README.md)). Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Follows [VRAM round 2](2026-12-07-qwen4-vram2.md) (v7o). Notes taken during the work:
`reports/qwen4-prefill-20261207/context.md` ("Upstream review", "v7p"). Tools, batch scripts, logs:
`reports/qwen4-upstream-20261207/` (`tools/gpu-{a,a2,b,c,d}.sh`, `tools/cpu-replay.py`, `tools/greedy-cmp.py`,
`tools/greedy-diff.py`, `runs/`). Bench runs: `reports/bench/*/20261207-23*-v7p-*`, `20261208-00*-v7p-*`.
Tree `~/Dev/ai/llama.cpp-builds/v7p` (branch `runtime`), tag `v7p` = `e1406fe7e` = v7o `faf390bb4` + 6 commits; patches in
`reports/qwen4-upstream-20261207/patches/v7p/`.

## Why

User: is there anything upstream worth bringing in? The review (483 upstream commits since our base `418fe97b5`)
found Qwen4 support and both MTP fixes already in v7o; five small safety fixes; one allocator change to measure; and
upstream's delta-net "replay" rollback, which our fork has had since October for Qwen 3.5 but not for Qwen4, whose
recurrent state kept 1 + 2 snapshots (120 of 180 MiB).

## Changes

| Commit | What | Upstream |
|---|---|---|
| `bb3d407eb` | server: a slot whose decode failed forgets its prompt (no reuse of a cache it cannot trust) | #33777 |
| `b504713c4` | server: a prompt-cache entry stays until its restore succeeded | #32828 |
| `32a1fff69` | vocab: int32 overflow of the detokenized length | #33802 |
| `c68da0664`, `07f82edf1` | CUDA: int overflow of the MMF / MMVF matrix offsets | #33044, #32965 |
| `e1406fe7e` | qwen4exp: rollback by replay (one state + ring rows), with the snapshot path's kernels | ours |

Not taken: #34030 (ggml-alloc reuses view parents in place): bit-identical output, same speed, but Qwen4's compute
buffer at 384K grew 422.8 -> 448.6 MiB (+26). Kept as tag `exp/v7p-alloc-34030` (with an A/B switch).

### Qwen4 replay

`llama_memory_recurrent` already rolls back qwen35/qwen35moe by replay: one state per sequence plus a ring of the
inputs (k, v, gate, beta) of the tokens after it; a rejected draft drops ring rows, the next call replays the accepted
ones (`GGML_OP_GATED_DELTA_NET_REPLAY`). `qwen4exp` now takes the same path (`LLAMA_RS_REPLAY=0` keeps snapshots):
recurrent state at n_rs_seq 2 189.3 -> 73.5 MiB (S 180 -> 60, ring 4.3).

First version: KLD at 64K 0.0084 against v7o (the noise floor, top token 98.05%), greedy text with MTP drafting
different from v7o in all 6 prompts. The search for the cause (all in `context.md`):

- CPU, whole model with MTP drafting, replay against snapshots (`tools/cpu-replay.py`, incl. checkpoints and prompt
  reuse): bit-identical text and draft counts. `test-gdn-replay` on CUDA with Qwen4's shapes (W 3, H_k 16, v_rep 2,
  ring 6): bitwise. `test-llama-context -c 4096`: rollback, rollback_bound, released, shared pass in both modes.
  So the rollback itself was exact.
- `nsys`: the replay fused the q/k l2 norms into the long kernel for 2K prompt ubatches, the snapshot path does not;
  12-token ubatches: KLD 0.0146 against v7o.
- The snapshot path's kernel choice (`ggml_cuda_gdn_fused`, Ampere): one fused short kernel up to 8 tokens, the long
  kernel with fused norms for 9-63, unfused norms from 64 (where the chunked MMA kernel may take the op). The replay
  used one kernel up to 16 tokens and fused norms at every length, so a chat prompt's 40-60 tokens already gave other
  logits.

Fix: op param 1 of the replay op (`llm_build_delta_net_base::gdn_replay_short_max`, qwen4exp sets 8;
`ggml_cuda_gdn_replay_one_kernel`) selects the snapshot path's kernels. Other models keep the old behavior
(`test-gdn-replay` with its default shapes and all `test-backend-ops` replay cases still bitwise / OK). Unfused norms at
64+ tokens also make the long kernel 16% faster than fused (4K tokens: 66.6 -> 56.0 ms, +5 ms for the separate norms).

## Results (v7p `e1406fe7e` against v7o, same session)

| Check | v7o | v7p |
|---|---:|---:|
| 384K load (MiB) | 19,718 | 19,602 |
| 379K recall peak (MiB) | 20,030 | 19,914 / 19,914 / 19,840 |
| Recall 379K, cold + follow-up | 6/6 + 6/6 | 6/6 + 6/6 (3 runs) |
| KLD 64K, ubatch 2048 (and 8, 12, 24, 100 on 1.6K) | - | 0 (top token 100%) |
| Greedy, MTP drafting, 6 prompts x 640 tokens: qwen4gsq / tiel / qwen4u-mtp | - | identical (incl. draft counts) |
| Prefill 2K / 8K chunk at depth 0 | 5,271 / 5,139 | 5,245-5,273 / 5,126-5,150 |
| Prefill 2K / 8K chunk at 128K | 3,958 / 4,122 | 3,964-3,971 / 4,128-4,129 |
| Decode code / prose (tok/s) | 308.6 / 228.1, 308.9 / 228.5, 308.7 / 227.8 | 310.1 / 229.2, 310.4 / 229.3, 310.3 / 229.3 (a first run of 292.8 / 219.7 was an outlier) |

Context tiers (`qwen4gsq`, peaks after a 190K recall and depth fills to 123K / 57K): 17,430 / 16,642 / 15,860 MiB at 192K / 128K / 64K against v7o 17,594 / 16,758 / 15,976. The profile keeps 17,478 for 192K (v7o less 116), not the lower single measurement; 384K 19,914.

## Adoption

All 17 profiles and the unit point at the v7p build (`make check` and `make smoke` through the service pass; the service
was inactive and stays so). The replaced files are in `~/Dev/ai/llamacpp-local/backups/v7p-adopt-20261208/`; rollback is
the reverse `sed` of the SERVER and WorkingDirectory paths (v7o tree `~/Dev/ai/llama.cpp-builds/v7o`, detached at tag
`v7o`) and the old CTX_TIERS, then `systemctl --user daemon-reload`.

GPU time about 62 minutes (batches A 13, A2 3, B 7, C 14, D 9, investigation runs ~15, smoke 0.5).

## Leads

1. The same kernel parity for qwen35/qwen35moe replay (their snapshot path has the same 8 / 64 rule; their replay
   still uses one kernel to 16 tokens and fused norms everywhere). Not done: the user does not run them.
2. Rebase onto upstream: not worth it now (upstream moved the attention/fusion code our commits change).
