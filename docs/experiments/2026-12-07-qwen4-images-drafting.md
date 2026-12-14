# Experiment: Qwen4 image input on the GPU, drafting with the new MTP layer, prefill at 8K chunks, 384K memory (runtime v7n, 2026-12-07)

Copied from the author's research notes ([index](../README.md)). Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Follows [the VRAM experiment](2026-12-07-qwen4-vram.md) (v7m) and the MTP-layer update of the same day (log). Notes taken
during the work: `reports/qwen4-prefill-20261207/context.md` ("Phase 3"). Tools, batch scripts, logs and image/OCR
results: `reports/qwen4-p3-20261207/` (`tools/`, `runs/`, `patches/v7n/`). Bench runs:
`reports/bench/{speed,depth,profile}/20261207-15*-p3-*` and `-16*-p3-dr2-*`. Tree
`~/Documents/Archives/llama.cpp-builds/v7n`, tag `v7n` = v7m `64c653028` + `17691346c` (images) + `7240fd57d`
(test cases), build `7240fd57d`.

## Why

User, after v7m and the new MTP layer: do the four open items: (2) image input speed, (3) retune drafting for the new MTP
layer, (4) more VRAM cuts, (5) the 8K-chunk prefill gap to llamAmpere.

## 1. Image input: vision encoder on the GPU without holding VRAM (adopted, v7n)

Before: `--no-mmproj-offload` kept the encoder (27-layer ViT, 1152 wide, 442M BF16 parameters, 0.9 GB) and its compute on
the CPU so it took no VRAM. Cost per image on the 8-thread CPU path: 1683x1229 screenshot (2,014 tokens) 10.5 s, 2560x1408
(3,520 tokens) 28.2 s. 16 threads 9.2 s (12% better), flash attention off 27.5 s. The CPU path is near its limit.

Change (`17691346c`, new option `--mmproj-offload-compute` / `LLAMA_ARG_MMPROJ_OFFLOAD_COMPUTE`): the weights stay in pinned
host memory; the scheduler's op offload runs the large ops on the GPU (weights stream over PCIe per image); after warmup and
after every encode (`mtmd_encode_chunk`, `mtmd_encode`, `mtmd_batch_encode`) the CUDA backend and its scheduler are freed,
so no buffer stays on the GPU between images. Also: `llama-mtmd-enc-bench` (`tools/mtmd/debug/mtmd-enc-bench.cpp`,
`--gpu 0|1|2`, `--dump`) and `mtmd_get_output_n_embd`.

| 384K server (`qwen4gsq-384k`) | CPU encoder | `--mmproj-offload-compute` |
|---|---:|---:|
| Encoder alone, 1683x1229 / 2560x1408 | 10.5 / 28.2 s | 0.37 / 0.80 s |
| Prompt time, 1683x1229 (2,085 tokens) | 11.4 s | 0.86-1.05 s |
| Prompt time, 2560x1408 (3,578 tokens) | 29.8 s | 1.58 s |
| VRAM at load / after a request | 20,036 / 20,278 | 20,036 / 20,278-20,300 |
| VRAM during a 2560 image | +2 MiB | +608 MiB for ~1.5 s (peak 20,908) |
| OCR, 6 synthetic screenshots, 5,231 characters | 10 edits (0.19%) | 12 edits (0.23%) |

Precision: the GPU's flash attention (MMA F16) adds up V·softmax in half2 on Ampere and ignores the F32 precision request
(the LLM's flash attention does the same). Embeddings differ from the CPU's by 4.5% relative (cosine mean 0.999, 13 of 2,014
rows below 0.9); GPU without flash attention: 1.15%. The OCR test, which reads every character, shows the same quality, so
the faster setting was adopted. An F32-accumulating attention path for the encoder is a lead.

Adoption: all 17 profiles and the service unit point at the p3 build; `qwen4gsq.sh` swaps `--no-mmproj-offload` for
`--mmproj-offload-compute`. `make check` passed; after the service restart a 2560 screenshot through the router answered in
1.9 s wall (prompt 1.60 s), VRAM 20,280 MiB after. Backup of the replaced files: `~/Dev/ai/llamacpp-local/backups/v7n-adopt-20261207/`.

## 2. Drafting with Qwen's December-7 MTP layer (no change)

The fused MTP drafter (`--spec-draft-vocab`, 16K-token reduced vocabulary) takes the argmax on the GPU; a draft is kept only
if it equals the token the main model samples. Decode-only speed bench, production sampler (temperature 1, top-p 0.95,
top-k 20), 3 runs each, code / prose tok/s (acceptance):

| Setting | Code | Prose |
|---|---:|---:|
| Today (n-max 2, 16K vocabulary) | 305.5 (0.779) | 225.9 (0.443) |
| Same, repeated | 306.9 | 226.7 |
| 8K vocabulary | 306.4 | 223.3 |
| 32K vocabulary | 293.8 | 222.8 |
| Full vocabulary, unfused, greedy match | 273.0 (0.804) | 201.4 (0.458) |
| Full vocabulary, unfused, rejection sampling | 268.7 (0.818) | 209.0 (0.509) |
| Full vocabulary, unfused, block verify | 278.6 (0.835) | 208.1 (0.497) |
| n-max 3 with adaptive length | 312.8 (0.800) | 227.3 (0.457) |

A/B rerun (second batch, 2 orders): today 286.7 (outlier) / 307.9, n-max 3 adaptive 313.0 / 309.7, coupled (Gumbel) 301.1 /
302.7, coupled + adaptive 309.3; prose 226.5-228.4 for all. Nothing beats today's setting beyond noise, so nothing changed.

Lead: rejection sampling raised prose acceptance 0.458 -> 0.509 (+11%) on the unfused path, whose overhead hides it. The
fused drafter keeps no draft probabilities; giving it the top-k probabilities would bring rejection sampling to the fast
path, projected +3-4% prose (code acceptance is already high).

## 3. Prefill at 128K, 2K and 8K chunks (profile, no change yet)

v7n, ubatch 2048 / draft ubatch 512, ctx 196,608, `speed-bench.py depth`:

| Depth | 2K chunk | 8K chunk | llamAmpere v0.8.1 2K / 8K |
|---:|---:|---:|---:|
| 0 | 5,235 | 4,678 | - |
| 131,072 | 3,588 | 3,883 | 3,852 / 4,644 |

`nsys`, one 8K chunk at 128K, 1,896 ms of GPU kernels: `mul_mat_q` 716 (38%; IQ3_S experts 210), flash attention 214, the
indexer 136, hyper-connections 127, gated delta-net 114, top-k 100, activation quantize 83, RMS norm 81. At ubatch 2048 each
of the 256 experts gets about 64 tokens (2048 x 8 / 256), so the expert GEMMs run at J=64 tiles.

New `test-backend-ops` perf cases (`7240fd57d`, `n_mats=256`, top-8, Qwen4-35B-A3B shapes): IQ3_S gate/up 893 us at
n=2048, 1,414 at 4096; down 912 / 1,455; IQ2_S 920 / 951.

MMQ tile sweep for the Ampere config (`mmq-config-ampere.cuh`; IQ types use 256 threads, occupancy 1, I=128): variants of
threads/occupancy/I at J 48/64/80 (and 64 with fallback), n=2048 expert shapes, `test-backend-ops` (tree
`~/Dev/ai/llama.cpp-builds/v7o`, `tools/mmq-sweep.sh`):

| Threads / occupancy / I | IQ3_S gate-up / down | IQ2_S | IQ2_XXS | IQ3_XXS |
|---|---:|---:|---:|---:|
| 256 / 1 / 128 (today) | **896 / 912** | **919 / 949** | **872 / 892** | **895 / 914** |
| 256 / 2 / 128 | 3,291 / 3,378 | 3,463 / 3,418 | 2,880 / 2,988 | 2,981 / 3,087 |
| 256 / 2 / 64 | 999 / - | - | - | - |
| 128 / 2 / 64 | 997 / 956 | 966 / 967 | 923 / 904 | 976 / 937 |
| 128 / 4 / 64 | 1,043 / 1,004 | 994 / 1,003 | 941 / 958 | 978 / 945 |

Microseconds per call (256 experts, top-8, n=2048). Today's config is the fastest for every shape: smaller tiles are 1-12%
slower, and occupancy 2 at I=128 is 3.7x slower (the register cap of two blocks per SM spills). The 256 / 2 / 64 run
printed one shape only. No change. The gap to llamAmpere's 8K chunks is not in the tile config; next candidates are fewer
launches per expert (grouped GEMM over all experts with one stream-K pass) and fusing the activation quantize (83 ms) into
the preceding norm. Log: `reports/qwen4-p3-20261207/runs/mmq-sweep.log`.

## 4. Memory at 384K (v7n, load 20,036 MiB; recall peak 20,336)

| Item | MiB |
|---|---:|
| Weights | 13,838 |
| Main K/V q8_0 | 4,080 |
| Indexer key cache q4_0 | 540 |
| Recurrent state | 189 |
| Main compute buffer | 513 |
| Draft K/V (q4_0) | 216 + 54 |
| Draft compute buffer | 202 |
| Draft head (16K static rows + 8K context rows) | 135.5 |
| `h_nextn` | 64 |
| CUDA context, rest | ~205 |
| In use above load during long prompts (pool) | ~300 |

Cuts that keep speed and quality, by size: the indexer cache stores a pooled key per cell but uses it on 1 cell in 4 (~200
MiB at q4_0); the MoE down / weighted intermediates at ubatch 2048 (128 MiB, twice); the draft head's context rows (~45
MiB). V-only 4-bit (K q8_0, V q4_0, about 960 MiB at 384K) needs attention-kernel work first: the sparse and int8 prompt
paths require K and V of one type. The attention rotation is already on (`attn_rot`, n_rot_k 256, n_rot_v 64), so the
earlier q4_0 K/V KLD (+0.0045) was measured with it; a "TurboQuant"-style rotation would add little.

## Leads

1. Rejection sampling in the fused MTP drafter (top-k draft probabilities): +3-4% prose projected.
2. Indexer cache layout (~200 MiB at 384K), draft head context rows (~45 MiB), MoE intermediates (~128 MiB).
3. V-only q4_0 with the sparse/int8 attention paths (~960 MiB at 384K), then a KLD check.
4. The prefill gap at 8K chunks (section 3): not the MMQ tile config; grouped expert GEMM, quantize fused into the norm.
5. F32-accumulating attention for the vision encoder (embeddings 4.5% -> ~1% from the CPU).
