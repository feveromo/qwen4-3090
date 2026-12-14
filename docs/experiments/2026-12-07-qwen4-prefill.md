# Experiment: Qwen4 prefill, sparse prompt attention, a tensor-core indexer and batch sizes (runtime v7l candidate, 2026-12-07)

Copied from the author's research notes ([index](../README.md)). Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Raw data and tools: `reports/qwen4-prefill-20261207/` (`context.md` = the notes taken during the work, `tools/`,
`*.log`), runs in `reports/bench/{depth,profile,kld,speed,quality}/20261207-*`. Candidate tree:
`~/Documents/Archives/llama.cpp-builds/v7m`, tag `v7l` = v7k `f9d345eab` + 3 commits
(`73881bdc2` sparse prompt attention dispatch, `687ef011e` tensor-core indexer, `f84dee470` streaming KLD in
`llama-perplexity`).

## Why

Real sessions on `qwen4gsq-384k` (v7k, journal of 2026-12-05 to 07) read prompts at about 2,700 tok/s under 16K of
context, 1,500-1,800 at 48-160K and 1,300 beyond. Published numbers of other engines on a 3090: llamAmpere v0.8.1
5,327 at 100K, qwengine about 5,000 (A6000). Cold re-reads after cache losses cost 290 s in those three days, the cold
first prompt after a load 188 s.

## New tools

- `speed-bench.py depth`: prefill against depth, the shape of a session turn. From an empty slot it fills to each
  depth of a frozen corpus (`tools/data/corpus-depth-v1.txt`, 1.4 MB of llama.cpp docs and sources at `f9d345eab`,
  built by `tools/make_depth_corpus.py`) through `/completion` with token ids, then appends chunks of 2,048 and 8,192
  tokens and times each (prompt_n equals the chunk exactly). `--url` measures a server that already runs (another
  engine). Two runs of v7k agree within 1% at every depth.
- `speed-bench.py profile --depth D --chunk C`: nsys capture of one chunk on top of D cached tokens.
- `llama-perplexity` scores each batch as it arrives (commit `f84dee470`), so `kld.sh` runs at 64K context (the
  unpatched tool reserves the chunk's logits: 65 GB at 64K with the 248K vocabulary). Same kernels through the old and
  the new tool: mean KLD 0.000000.

## What the profile showed (one 2,048-token chunk at 128K, v7k at ubatch 2048)

| Item | ms per chunk | Why |
|---|---:|---|
| MTP head catch-up | ~125 (FA) + its indexer and matmuls | `--spec-draft-n-ubatch 16`: the head reads the prompt in 128 passes of 16 tokens, each a dense attention over the whole cache |
| Lightning indexer, main model | 90 | 4 heads do not fill a tensor-core tile, so a scalar FP32 kernel ran (9 ms per layer) |
| Prompt attention | dense | the int8 `q4i8` kernel is dispatched first for 17+ columns and reads every cell, then masks all but each token's ~2,051 QSA cells; upstream's sparse F16 MMA kernel (compiled for D 256, GQA 8) was never reached |
| Matmuls (`mul_mat_q`) | 191 | 3B active parameters, the floor of the pass |

## Changes

1. Dispatch (`73881bdc2`): the `q4i8` kernel steps aside when the mask is sparse (`n_kv_max` set) and the sparse MMA
   kernel applies (n_kv >= 2 x 8 x 2,051, about 32.8K). The mask is the model's sparse attention, so this is the same
   math. `GGML_CUDA_SPARSE_PROMPT=0` restores v7k.
2. Indexer (`687ef011e`): `lightning_indexer_kernel_mma4`, 32 tokens x 4 heads = 128 query rows per block against
   64-key tiles on tensor cores, ReLU-weighted head sum with two shuffles. 9.0 -> 2.15 ms per layer at 128K x 2,048
   tokens (a first version with a shared-memory epilogue: 4.6 ms). `LIGHTNING_INDEXER_MMA4=0` restores the tile kernel.
   test-backend-ops: 219/219 (27 four-head cases added).
3. Batch sizes (profile flags, no code): ubatch and batch 4096 with draft ubatch 512 up to 192K; ubatch 1024 with
   draft ubatch 64 at 384K (VRAM, below).

## Result

Depth bench, `qwen4gsq`, context 192-208K, tok/s for a 2,048 / 8,192-token chunk on top of the depth:

| Depth | v7k, ub 512 (today) | v7l, ub 2048, draft ub 512 | v7l, ub 4096, draft ub 512 | llamAmpere v0.8.1 3.7 bpw |
|---|---|---|---|---|
| 0 | 3,222 / 3,204 | 5,241 / 4,600 | 5,240 / 5,592 | (warm-up) / 5,821 |
| 32K | 2,355 / 2,435 | 4,141 / 4,458 | 4,616 / 5,170 | 4,540 / 5,653 |
| 64K | 1,987 / 2,031 | 4,016 / 4,363 | 4,259 / 4,867 | 4,368 / 5,402 |
| 128K | 1,473 / 1,500 | 3,578 / 3,870 | 3,827 / 4,279 | 3,852 / 4,644 |
| 180-192K | 1,199 / 1,207 | 3,405 / 3,623 | 3,532 / 3,973 (180K) | 3,547 / 4,051 |
| Peak MiB | 17,994 | 20,640 | 21,648 (ctx 196,608) | 19,870 |

The 2K chunk at 192K is 2.9x v7k. llamAmpere ran its release binary with its own file, our IQ4_NL n-gram table
(`--ple`), its 4-bit SJ-KVaRN K/V and `--no-spec-mb-mtp`; its server picks ubatch 4096 itself. With 2K chunks we are
level with it, with 8K chunks 8-10% behind.

384K tier (`qwen4gsq-384k`, context 393,216): cold fill 2K -> 375K / a 2K chunk at 376K / peak MiB:

| | fill | chunk at 376K | peak |
|---|---:|---:|---:|
| v7k, ub 512 (today) | 1,265 (296 s) | 773 | 20,920 |
| v7l, ub 1024, draft ub 16 | 2,341 | 1,659 | 22,490 |
| v7l, ub 1024, draft ub 64 | 2,960 (127 s) | 2,246 | 23,080 |
| v7l, ub 2048, draft ub 16 | 2,559 | 1,785 | 23,662 (61 MiB over the router's limit) |
| v7l, ub 2048, draft ub 128 or 512 | out of memory | | |

Speed bench, `qwen4gsq`, temperature 1, back to back (`pf-base-v7k` against `pf-v7l-ub4096`): decode 282.5 -> 282.1 code,
223.5 -> 223.1 prose (within noise), acceptance unchanged; cold 8K prefill 3,102 -> 5,554 code (+79%), 3,181 -> 5,569
prose (+75%); peak 17,776 -> 21,682 MiB.

Quality: KLD at 64K context (one chunk of the depth corpus, positions 32-64K scored, ubatch 2048): two equivalent v7k
runs (fusion off) 0.0080; sparse attention alone 0.0077; the new indexer alone 0.0075; both 0.0079. v7k at ubatch 512
against v7l at 2048: 0.0084, PPL ratio 0.998, PASS (profile limit 0.017). At 4K context the indexer: 0.0079.
Quality gate (`quality-eval.py gate --profile qwen4gsq`, both arms with ubatch 4096 and draft ubatch 512, so it
tests the kernels): 19/20 -> 19/20, identical answers 19/20, "no regression found"
(`reports/bench/quality/20261207-071228-gate-v7l-prefill`).

Deep-context probe (`qwen4-v7j-20261206/tools/recall.py`, 6 codes in a ledger, cold read then a cached follow-up):

| | cold read | recall | decode at depth | peak MiB |
|---|---|---|---|---|
| `qwen4gsq` v7k, 190K (2026-12-06) | 189,580 tokens, 1,877 tok/s, 101 s | 6/6, 6/6 | 233 / 247 | 17,778 |
| `qwen4gsq` v7l, ub 4096, draft ub 512, 190K | 189,593 tokens, 4,574 tok/s, 41 s | 6/6, 6/6 | 224 / 247 | 21,698 |
| `qwen4gsq-384k` v7k (baked file, v7j) | 379K, 1,300 tok/s, 292 s | 6/6 | 181-198 | 20,982 |
| `qwen4gsq-384k` v7l, ub 1024, draft ub 64 | 378,130 tokens, 3,034 tok/s, 125 s | 6/6, 6/6 | 192 / 213 | 23,140 |

Context tiers with ub 4096 and draft ub 512, filled to the top: 192K 21,698 MiB (recall), 128K 19,602, 64K 17,558
(v7k: 17,778 / 16,654 / 15,604).

## Side questions

- Host prompt cache: none of the Qwen4 profiles sets `CACHE_RAM` (the older profiles had 10,240 since 2026-11-12), and
  in the three days of journal 28 cache losses re-read 290 s. Test on v7l: a 60K prompt, an unrelated 4K prompt in the
  one slot, then the 60K prompt plus 512 tokens: 11.8 s re-read with `--cache-ram 0`, 0.34 s with `--cache-ram 8192`
  (prompt_n 512, cache_n 60000). Size estimate (the log does not print it at the default verbosity): about 12-18 KB
  per token (q8_0 K/V of 11 attention layers, indexer keys, the MTP head's K/V) plus 63 MiB per checkpoint, so about
  1 GB for a 60K prompt.
- Partial losses at depth (f_keep 0.7-0.95 with f_sim near 1): the client sends a prompt that is a prefix of the cache
  minus its tail (Freehand transcript edits, Pi compaction). The recurrent layers then go back to the nearest of the 8
  checkpoints (63 MiB each, host RAM), e.g. 53,372 cached, 41,921 sent, 6,376 re-read. More checkpoints (24 = 1.5 GB)
  would shorten those re-reads; the faster prefill already cuts them by 2-3x.
- Images: the vision encoder (903 MB BF16) runs on the CPU (`--no-mmproj-offload`), 5-10 s per screenshot, 37.6 s for
  one photo. On the GPU it needs about 0.9 GB more VRAM, which the 384K tier does not have. Not changed.

## Tried and rejected

- QSA in sub-batches of 512 tokens inside a ubatch (scores, picks, mask and attention per sub-batch, matmuls on the
  whole ubatch), to cap the [n_kv x tokens] mask: ggml-alloc kept all sub-batch masks alive, the compute buffer at 384K
  went from 3.4 to 7.9 GB, and it was 3-11% slower at 208K. Reverted.
- Draft ubatch 128 or more at 384K: the sparse path converts the MTP head's q4_0 K/V to F16 (about 0.8 GB at 384K).

## What is left (ranked)

1. Sparse attention that reads q8_0 / q4_0 K/V directly instead of an F16 copy of the whole cache (0.8 GB per context
   at 384K): frees VRAM for ubatch 2048 and a larger draft ubatch at 384K (2,559 -> 2,960 fill for draft ub 64 shows
   what the draft ubatch is worth there).
2. Picks as cell lists straight from top-k (as `top_k_gather` does for decode) instead of the [n_kv x tokens] mask and
   its compaction: 23 ms per 2K chunk at 128K and the largest compute buffer.
3. Matmuls: llamAmpere's expert GEMM on its own format is about 160 ms against our 210 ms per 2K chunk at 128K;
   `rms_norm` 20 ms against their 9 ms.

## Status

Superseded the same day: adopted as part of runtime v7m with ubatch 2048 and draft ubatch 512 at both tiers, after the
prompt buffers that grew with context x ubatch were removed ([Qwen4 VRAM](2026-12-07-qwen4-vram.md)). The settings
proposed here (ubatch 4096 at 192K, 1024 / 64 at 384K: 23,140 MiB) were not used. GPU time of this part: about 55 min.
