# Commits in runtime-qwen4-3090-20261213.patch

The 158 commits in the patch, oldest first, on top of upstream llama.cpp `418fe97b5` (2026-11-21). Commits picked
from upstream pull requests keep their original authors. Applying the patch to a clean `418fe97b5` gives git tree
`19cb2bd7`, the source of the build measured in the README.

| commit | date | author | subject |
|---|---|---|---|
| `ada4a9eee` | 2026-10-09 | Aman Gupta | CUDA: dequant quantized kv on-the-fly for mma kernel (#30202) |
| `e43bb73de` | 2026-10-14 | Xiaoxi Song | ggml-cuda: vectorize the MMQ activation tile copy to int2 (#30493) |
| `56cc2b670` | 2026-10-15 | feveromo | pi2: CUDA and runtime patch v3, rebased onto upstream 7d7f02875 |
| `c2b45a214` | 2026-10-15 | feveromo | CUDA: use the few-column s8 mat-vec on sm_86 |
| `55e21d6d9` | 2026-10-26 | feveromo | chat: accept Qwen3-Coder optional tool arguments before required ones |
| `9e4762d4e` | 2026-11-08 | AjHomelab | dflash : add DSpine draft model support |
| `c86dc06e9` | 2026-11-11 | feveromo | CUDA: few-row MMQ decoders for Q2_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS; fused MMQ src1 paths leave few-row matmuls alone; 32 conv-state snapshots |
| `cb3042fb9` | 2026-11-11 | feveromo | cuda: GDN replay short kernel for 9 to 16 tokens |
| `467adc858` | 2026-11-11 | feveromo | cuda: staged MMQ prefill loop on sm_80+ |
| `91d3412a1` | 2026-11-11 | feveromo | speculative: block verification and a causal length controller for DSpine |
| `a7904fc9d` | 2026-11-11 | feveromo | cuda: warp-specialized MMQ prefill path on sm_80+ |
| `adfb51f1f` | 2026-11-11 | feveromo | cuda: int8 flash attention for prompt batches on sm_8x, with q8_0 K/V |
| `cf7502416` | 2026-11-11 | feveromo | cuda: quantized-KV flash attention without F16 conversion for 9 to 16 columns |
| `81086e755` | 2026-11-12 | feveromo | cuda: update comments for paths that now run on sm_80+ |
| `ddd8b401f` | 2026-11-20 | feveromo | pi2: remove trial knobs, Blackwell-only paths and dead code from v5 |
| `75894513e` | 2026-11-21 | feveromo | llama: order DSV4 cache clears after in-flight compute |
| `7e9cc0305` | 2026-11-21 | feveromo | pi2: CUDA graph_optimize helpers keep one graph topology for every ubatch |
| `a28512e89` | 2026-11-21 | feveromo | model : inkling2: compute (1 - forget)*cur with one rounding |
| `4953d38ff` | 2026-11-21 | feveromo | ggml-cuda: fuse the Inkling row clip into one kernel |
| `94806bb0b` | 2026-11-21 | feveromo | ggml-cuda: fuse the Inkling short conv tail into one kernel |
| `c1bbe8fd7` | 2026-11-21 | feveromo | ggml-cuda: fuse the Inkling depth attention (mix) into one kernel |
| `580b800a2` | 2026-11-21 | feveromo | ggml-cuda: fuse the Inkling loop control tail into one kernel |
| `64fc5cc10` | 2026-11-20 | feveromo | ggml: add GGML_OP_FLASH_ATTN_EXT_BANDED (flash attention with a gathered relative-position bias) |
| `cfb8ecb8e` | 2026-11-21 | feveromo | ggml-cuda: banded flash attention kernel (scalar split-KV for all K/V types, F16 MMA for query tiles) |
| `783410631` | 2026-11-21 | feveromo | llama: banded relative-position bias for Inkling 2 flash attention |
| `0f1e6c9a4` | 2026-11-21 | feveromo | tests: banded flash attention cases at the Inkling 2 Mini shape |
| `69955d56a` | 2026-11-21 | feveromo | llama: banded bias from 16 query tokens; round the table to F16 like the mask |
| `52f5bcfef` | 2026-11-21 | feveromo | ggml-cuda: banded MMA path takes Q8_0 and Q4_0 K/V |
| `fcf4c101f` | 2026-11-21 | feveromo | llama: banded attention takes key and query positions |
| `decaad410` | 2026-11-21 | feveromo | ggml-cuda: banded flash attention decode kernels for ubatches of up to 16 tokens |
| `57256b417` | 2026-11-21 | feveromo | tests: banded flash attention decode cases at the Inkling 2 Mini shape |
| `381d0f204` | 2026-11-21 | feveromo | llama: banded relative-position bias for decode ubatches |
| `15534081b` | 2026-11-21 | feveromo | ggml-cuda: q8_1 activation cache for any row width, exact entries for one-token mul_mat_id |
| `a0520d979` | 2026-11-21 | feveromo | ggml-cuda: topk-moe fusion takes an additive bias on the weight sum |
| `9fc0e8b1b` | 2026-11-21 | feveromo | ggml-cuda: fuse the Inkling SITU expert activation into one kernel |
| `87a24d2c2` | 2026-11-21 | feveromo | model : inkling2: no copies of contiguous mix rows |
| `88d29126d` | 2026-11-21 | feveromo | ggml-cuda: fuse the Inkling short conv input concat and state store into the conv kernel |
| `ea1ceaa88` | 2026-11-21 | feveromo | model : inkling2: one zero attention sink for all layers of a graph |
| `c6f57d7c9` | 2026-11-21 | feveromo | ggml-cuda: fuse the Inkling relative-position table into one kernel |
| `6f554fa1d` | 2026-11-21 | feveromo | ggml-cuda: fuse the Inkling dynamic-tap short conv into the conv-store kernel |
| `71e9d9976` | 2026-11-21 | feveromo | ggml-cuda: fuse the Inkling loop controller into two kernels |
| `ad8cc72b7` | 2026-11-21 | feveromo | ggml-cuda: more rows per block for one-column MUL_MAT_ID with a second K iteration on sm_86 |
| `e3a796099` | 2026-11-21 | feveromo | ggml-cuda: more rows per block for one-column Q8_0 products above one wave on sm_86 |
| `4f8ef44a4` | 2026-11-21 | feveromo | llama : add llama_sampler_grammar_awaiting_trigger |
| `27e828333` | 2026-11-21 | feveromo | common : sample on the backend until a lazy grammar triggers |
| `3aaa84d6e` | 2026-11-21 | feveromo | llama : reuse a cached graph of another ubatch width only if the backend samplers hold its inputs |
| `410852006` | 2026-11-21 | feveromo | llama : remove a backend sampler without a new scheduler reservation |
| `8e726146a` | 2026-11-21 | feveromo | ggml-cuda: one launch for consecutive one-column MMVQ products of one weight type and K |
| `fa0ef09c7` | 2026-11-21 | feveromo | ggml-cuda: one launch for the Inkling loop controllers of a layer's Q, K and V inputs |
| `eb02cf5cd` | 2026-11-21 | feveromo | ggml-cuda: one kernel for the Inkling depth attention (mix) of decode tokens |
| `a335eeb78` | 2026-11-21 | Aldehir Rojas | chat : pass reasoning_effort = none if supported (#32763) |
| `90c0d8f2c` | 2026-11-23 | Max S. | vocab: enable ignore_merges for inkling2 (#32799) |
| `1bac5eb6b` | 2026-11-22 | feveromo | llama : banded positions in the op's 4D shape, so every layer shares one host copy |
| `7284272ca` | 2026-11-22 | feveromo | ggml-cuda: start each device at a per-thread stack limit of 0 |
| `5dbed428d` | 2026-11-22 | feveromo | ggml-cuda: a banded prompt kernel that reads each K/V tile once for the query heads of its KV head |
| `95300a031` | 2026-11-23 | feveromo | ggml-cuda: a prompt-batch kernel for the Inkling relative-position bias table |
| `dbd431bc0` | 2026-11-23 | feveromo | ggml-cuda: banded prompt kernel: Q as float4 ahead of the first tile, KV chunks from a cost model |
| `cf3173a6d` | 2026-11-22 | feveromo | ggml-cuda: fewer shuffles and serial adds in the Inkling depth attention of decode tokens |
| `39002450d` | 2026-11-22 | feveromo | ggml-cuda: one kernel for the Inkling attention prep of a layer visit |
| `6deddd1c5` | 2026-11-23 | feveromo | ggml-cuda: the Inkling attention output epilogue in the banded attention's merge |
| `2a5253548` | 2026-11-23 | feveromo | tests: one tensor count for the context of every test case's graph |
| `41c07220f` | 2026-11-23 | feveromo | ggml-cuda: the Inkling residual add in the depth attention kernel of decode tokens |
| `b1b8a6d58` | 2026-11-24 | feveromo | ggml-cuda: one kernel for the Inkling MoE tail of a layer visit |
| `0699b3fee` | 2026-11-24 | feveromo | ggml-cuda: one kernel for the Inkling router and its top-k for decode tokens |
| `b2a3ce83f` | 2026-11-24 | feveromo | ggml-cuda: the Inkling attention-input and FFN norms in the kernel producing their input |
| `8d1a0f4fc` | 2026-11-24 | feveromo | ggml-cuda: the folded Inkling FFN norm writes the exact q8_1 of the expert gate_up mat-vec |
| `743939b1e` | 2026-11-21 | Daniel Han | model : inkling2_loop share the loop slots after the scale pass (#32704) |
| `c52e4178b` | 2026-11-25 | feveromo | ggml-cuda: stop the Inkling MoE tail overlap check once the gather is dropped |
| `4b449401f` | 2026-11-25 | feveromo | ggml-cuda: exact UE4M3 to float through FP16 before sm_89 |
| `20c94c850` | 2026-11-25 | feveromo | ggml-cuda: one-column NVFP4 MUL_MAT_ID kernel for sm_86 |
| `e2a792f09` | 2026-11-24 | Aircg | server : fix skipped prompt cache lookups (#28992) |
| `66431304c` | 2026-11-25 | Martin Emrich | common : accept boolean "value": true JSON schema (#32908) |
| `db77d5b63` | 2026-11-27 | feveromo | model : inkling2 refusal-direction ablation at run time (blk.N.out_ablate) |
| `8303593a3` | 2026-11-27 | feveromo | model : inkling2 ablate the MoE output once, inside the fused MoE tail |
| `2e74e6066` | 2026-12-03 | feveromo | model: qwen4 (#33626), cherry-picked onto pi2-v7f-ablate (converter conflict resolved) |
| `399b2b1f6` | 2026-12-03 | feveromo | qwen4exp: dense-FFN path uses this tree's build_ffn signature (scale args) |
| `d9fda2f02` | 2026-12-04 | feveromo | qwen4exp: QSA gather attention for ubatches of at most 8 tokens |
| `11369c244` | 2026-12-04 | feveromo | tests: drop specials() from the cherry-picked Qwen4 chat test (the helper is from a later upstream commit) |
| `e1613d021` | 2026-12-04 | feveromo | CUDA q4i8 flash attention: read q8_0 K/V raw, from 17 columns |
| `2d76d9bcf` | 2026-12-04 | feveromo | q4i8 q8_0: decide alignment from the view offset (known at graph reserve), comments |
| `f66c37087` | 2026-12-04 | feveromo | ggml-cuda: fuse sigmoid -> scale into dsv4_hc_post when the post weights are a view (qwen4exp hc_combine) |
| `beb6849a7` | 2026-12-04 | feveromo | ggml-cuda: qwen4exp decode fusions (scale -> silu -> q8_1, hc_pre -> q8_1, grouped rms_norm * w -> q8_1, sigmoid * x -> q8_1, y + x * sigmoid(g)) |
| `a13c9baa4` | 2026-12-04 | feveromo | CUDA mmvq: rows per warp for one-column MUL_MAT_ID with short K loops on sm_86 |
| `dbbdb2cbc` | 2026-12-05 | Aman Gupta | qwen4exp : normalize the MTP hidden input over the full hc*n_embd width (#33778) |
| `9d06d6508` | 2026-12-05 | Aman Gupta | qwen4exp : MTP eh_proj as one matmul over all streams and tokens (#33702) |
| `5c4972a1a` | 2026-12-02 | FlagZhao | CUDA: fix grid-stride loop step in k_get_rows (#33140) |
| `fdc9dbb2c` | 2026-11-25 | Aman Gupta | ggml: allow input async copies (#30685) |
| `5122b3cea` | 2026-12-05 | feveromo | server : skip the spec sampler clone when no checkpoint can be restored |
| `7e89ad384` | 2026-12-05 | feveromo | Revert "server : skip the spec sampler clone when no checkpoint can be restored" |
| `e7cff6596` | 2026-12-05 | feveromo | CUDA mmvq: 4 rows per warp for one-column 2D products with a K loop of one warp iteration on sm_86 |
| `602cdce37` | 2026-12-05 | feveromo | ggml-cuda: one kernel for the softmax router and its top-k of Qwen4 decode tokens (the Inkling router kernel) |
| `27b8b74f8` | 2026-12-05 | feveromo | qwen4exp: fused reduced-vocabulary MTP draft graph (--spec-draft-vocab) |
| `504309845` | 2026-12-05 | feveromo | CUDA GDN: keep rollback snapshots off the MMA prefill path (port of #33749) |
| `68f66bc5b` | 2026-12-05 | feveromo | ggml-cuda: qwen4exp QSA decode at depth (indexer on the picked q8_0 rows, q8_0 -> f16 row gather, one-launch top-k) |
| `b069160ca` | 2026-12-05 | feveromo | ggml: add GGML_OP_TOP_K_GATHER, qwen4exp QSA gather slots and mask in two ops |
| `d70ae4b76` | 2026-12-05 | feveromo | tests: QSA_DECODE_CHAIN with 64 pools (depth 0), the q8_0 -> f16 row gather must match exactly |
| `7fb480726` | 2026-12-06 | feveromo | tests: TOP_K_GATHER initializes the harness sentinels |
| `044af65a7` | 2026-12-06 | feveromo | qwen4exp: read the delta-net conv and recurrent states in place (the CUDA kernels take the get_rows), LLAMA_RS_INPLACE=0 turns it off |
| `5eda95945` | 2026-12-06 | feveromo | ggml-cuda: qwen4exp hc chain in 3 launches (dsv4_hc_post + next grouped norm -> q8_1, scale -> silu -> hc_up -> dsv4_hc_pre -> q8_1) |
| `d92744fcf` | 2026-12-06 | feveromo | qwen4exp: delta-net conv rollback slots as one copy per slot, so the CUDA conv-state fusion takes them (LLAMA_RS_SLOT_CPY=0 turns it off) |
| `3a6a30112` | 2026-12-06 | feveromo | ggml-cuda: qwen4exp delta-net gates (add, softplus, mul, sigmoid) in one launch at 2 to 8 columns (GGML_CUDA_GDN_GATES_EW=0 turns it off) |
| `78a7fbb6a` | 2026-12-06 | feveromo | common: LLAMA_TEST_N_RS_SEQ test hook (recurrent rollback slots in tools without speculative options) |
| `f76eb8c8e` | 2026-12-06 | feveromo | ggml-cuda: qwen4exp hc chain at 2 to 8 tokens (scale -> silu -> hc_up -> dsv4_hc_pre -> q8_1 in one kernel, q8_1 of the mix for the experts, few-row Q8_0 hc_down) |
| `bd137b0e9` | 2026-12-06 | feveromo | server, llama: queue the MTP hidden pass behind the target batch (device-side wait after the input copies), LLAMA_MTP_HIDDEN_QUEUE=0 turns it off |
| `4ffe21abd` | 2026-12-06 | feveromo | ggml-cuda: q4_0 -> f16 row gather in one kernel (the MTP draft K/V at depth), LLAMA_QSA_F16_ROWS_Q4=0 turns it off |
| `a40d93cb9` | 2026-12-06 | feveromo | ggml-cuda: qwen4exp shared expert gate of 2..3 tokens in one kernel (f32 gate row dot as mul_mat_vec_f -> sigmoid -> mul -> add), GGML_CUDA_SHEXP_GATE=0 turns it off |
| `04847e443` | 2026-12-06 | feveromo | ggml-cuda: qwen4exp MTP draft step tail (argmax, token map, softmax share, concats) in one kernel, batched loads in argmax_f32, GGML_CUDA_MTP_DRAFT_PICK=0 turns both off |
| `8fd54167e` | 2026-12-06 | feveromo | qwen4exp, ggml-cuda: shared expert before the routed experts at 2 to 8 rows, routed experts' weighted sum in the shared expert gate kernel (LLAMA_MOE_SHEXP_FIRST=0, GGML_CUDA_MOE_SUM_SHEXP=0 turn it off) |
| `3180ad498` | 2026-12-06 | feveromo | ggml-cuda: qwen4exp delta-net output norm, sigmoid gate and q8_1 in one kernel at 2 to 8 tokens, GGML_CUDA_GDN_NORM_GATE=0 turns it off |
| `afe8b62cd` | 2026-12-06 | feveromo | common: sampler top-k straight from the logits when no sampler before it changes them (AVX2 scan, old path on NaN or ties in the top k+1), LLAMA_SAMPLER_TOPK_FAST=0 turns it off |
| `c3de4443c` | 2026-12-06 | feveromo | common, server: the speculative state save clones the sampler without its candidate array (common_sampler_clone_state), LLAMA_SAMPLER_CLONE_LIGHT=0 turns it off |
| `74c3a6b4a` | 2026-12-06 | feveromo | llama: the fused MTP draft graph on a scheduler of its own, so that it and the MTP hidden pass reuse their graphs and allocations, LLAMA_MTP_DRAFT_SCHED=0 turns it off |
| `cdec8bfd8` | 2026-12-06 | feveromo | ggml-backend, llama: do not wait for the async copies of host inputs before the graph launch (an event, waited for before the host writes the inputs again), LLAMA_SCHED_DEFER_HOST_READS=0 turns it off |
| `6632cd74b` | 2026-12-06 | feveromo | qwen4exp, ggml-backend: trunk launch without waiting for the PLE rows (gathered in a CPU split before the PLE layer that overlaps the device work, LLAMA_QWEN4EXP_PLE_LATE=0 turns it off) and without a sync for empty split inputs (GGML_SCHED_SKIP_EMPTY_INPUTS=0 turns it off) |
| `5697609f5` | 2026-12-06 | feveromo | qwen4exp, llama: queue the PLE row readahead on a worker thread when the rows are gathered late (the madvise calls leave the trunk launch path), LLAMA_QWEN4EXP_PLE_PREFETCH_ASYNC=0 turns it off |
| `f1db59f90` | 2026-12-06 | feveromo | ggml-cuda: qwen4exp QSA layer row chains (pooled and raw indexer key, q/k/v post-processing with the cache writes, indexer query) in one kernel each at 1 to 8 tokens, bit for bit; GGML_CUDA_QSA_POOL_KEY=0, GGML_CUDA_QSA_QK_POST=0, GGML_CUDA_QSA_IDX_Q=0 turn them off |
| `690602883` | 2026-12-06 | feveromo | ggml-cuda: the lightning indexer that reads get_rows rows in place keeps the row indices allocated until it runs |
| `daab9e188` | 2026-12-06 | feveromo | ggml-cuda: qwen4exp hc chain at 2 to 8 tokens with a Q8_0 hc_up (weights loaded once), Q8_0 hc_up weights of one token loaded before the activation, GGML_CUDA_HC_UP_MULTI_Q8_0=0 and GGML_CUDA_HC_UP_Q8_0_PRELOAD=0 turn them off |
| `66235e497` | 2026-12-06 | feveromo | ggml: dsv4_hc_post with a low-rank projection removed from the block output first (ggml_dsv4_hc_post_abl), in the hc_post and hc_post + norm kernels |
| `d4f8b80fd` | 2026-12-06 | feveromo | qwen4exp: optional blk.N.attn_out_ablate and blk.N.ffn_out_ablate (an extra shard): y - A (A^T y) on what a block writes to the residual streams, inside the hc_combine kernel |
| `3b98f1266` | 2026-12-06 | feveromo | ggml-cuda: BF16 products of 1 to 8 columns with at most 512 rows and K <= 2048 in one kernel with 16-byte row loads (qwen4exp ssm_beta_alpha, attn_k, attn_v, indexer projections) on sm_86, GGML_CUDA_MMVF_FEW=0 turns it off |
| `4eafe4d70` | 2026-12-06 | feveromo | ggml-cuda: hc_post + norm with the projection: the dot products and the sum of squares in one pass over the row |
| `0bcf9a66f` | 2026-12-06 | feveromo | qwen4exp: log the output-ablation tensors found at load |
| `3bf9c7ae3` | 2026-12-06 | feveromo | ggml-cuda: drop the Q8_0 hc_up weight preload of one token (no gain: hc_up_pre_kernel 475.3 -> 478.6 us per token on the GSQ file) |
| `d23bb0732` | 2026-12-06 | feveromo | ggml-cuda: MUL_MAT_ID of the IQ2/IQ3 types on sm_86, half warps with rows of their own for K <= 512 (expert down) and a gate/up + SWIGLU MoE kernel at 1 to 8 columns (grid table in shared memory for IQ3_S/IQ3_XXS from 3 columns), bit for bit; GGML_CUDA_MOE_IQ_ROW_GROUPS=0, GGML_CUDA_MOE_IQ_GLU=0 turn them off |
| `f9d345eab` | 2026-12-06 | feveromo | qwen4exp: the output-ablation notice at load is a warning (visible at the default server verbosity) |
| `73881bdc2` | 2026-12-07 | feveromo | cuda: q4i8 prompt attention yields to the sparse F16 MMA kernel when the mask is sparse (QSA prompt ubatches at depth) |
| `687ef011e` | 2026-12-07 | feveromo | cuda: lightning indexer with 4 heads on tensor cores for 16+ tokens (lightning_indexer_kernel_mma4) |
| `f84dee470` | 2026-12-07 | feveromo | perplexity: score each batch as it arrives when a chunk spans several batches |
| `226ccc13b` | 2026-12-07 | feveromo | cuda: sparse prompt attention reads q8_0/q4_0 K/V directly (no F16 copy of the cache) |
| `fcd2c76cb` | 2026-12-07 | feveromo | qsa: bit mask for sparse prompt attention (ggml_top_k_mask_bits), compact per-tile mask values |
| `519add9cd` | 2026-12-07 | feveromo | qsa: pool range instead of the F16 pool mask; indexer and top-k in chunks of 256 tokens on deep prompt ubatches |
| `6b62a1c4c` | 2026-12-07 | feveromo | qwen4exp: re-pool one member at a time (the reserve's full re-pool held kpool rows per pool at once) |
| `9fbe016de` | 2026-12-07 | feveromo | qwen4exp: re-pool by member only for re-pools of 4096+ pools (the reserve, a restored or edited sequence) |
| `341a481b0` | 2026-12-07 | feveromo | cuda: dense quantized MMA attention loads K/V as before the sparse variant; stage only sparse and q4_0 kernels |
| `64c653028` | 2026-12-07 | feveromo | --cache-type-k-idx: type of the sparse-attention indexer key cache; q4_0 decode rows kernel |
| `17691346c` | 2026-12-07 | feveromo | mtmd: --mmproj-offload-compute keeps projector weights in host memory and computes each encode on the GPU, freeing all GPU buffers after it; llama-mtmd-enc-bench; mtmd_get_output_n_embd |
| `7240fd57d` | 2026-12-07 | feveromo | test-backend-ops: perf cases for Qwen4-35B-A3B expert shapes (256 experts, top-8) |
| `d78547f96` | 2026-12-07 | feveromo | qwen4exp/glm5-next: indexer pooled keys in a table of their own (one row per pool slot), idx cache rows hold the per-token key only: 384K idx cache 540 -> 270 + 67.5 MiB; MoE expert weighting in place for Qwen4 with the fused weighted reduction taking the in-place form: compute buffer -80 MiB at ubatch 2048; GGML_ALLOC_PEAK_LOG=1 allocator peak trace; study switches LLAMA_V_EMU, LLAMA_V_ROT |
| `faf390bb4` | 2026-12-07 | feveromo | comments: drop the old setup name from four comments (no code change) |
| `bb3d407eb` | 2026-12-07 | Aman Gupta | server : clear the prompt of slots aborted by a failed decode (#33777) |
| `b504713c4` | 2026-11-23 | Evan Huus | server : preserve a prompt-cache entry until restores succeed (#32828) |
| `32a1fff69` | 2026-12-07 | Pascal | vocab: fix the int32 overflow of the detokenized length (#33802) |
| `c68da0664` | 2026-11-26 | anujj | cuda : fix int overflow of the MMF matrix offsets (#33044) |
| `07f82edf1` | 2026-11-25 | anujj | cuda : fix int overflow of the MMVF matrix offsets (#32965) |
| `e1406fe7e` | 2026-12-07 | feveromo | qwen4exp: rollback by replay of the delta-net state (one state + ring rows instead of 1 + n_rs_seq snapshots) |
| `b626071f9` | 2026-12-08 | feveromo | server: one reqlog JSON line per request (cache/prompt/gen counts and times, cumulative counters per drafter); CUDA: NVTX range per graph node with GGML_CUDA_NVTX=1 |
| `78e365a5b` | 2026-12-08 | feveromo | perplexity: --parse-special tokenizes chat and tool markers as special tokens (KLD on agent transcripts) |
| `cab33b19e` | 2026-12-08 | feveromo | recurrent replay: fold once 3 rows are pending (LLAMA_RS_FOLD), not only near ring capacity: a larger n_rs_seq no longer replays up to n_rs_seq rows every step; n_rs_seq <= 2 folds as before |
| `efacba457` | 2026-12-08 | feveromo | CUDA: faster hyper-connection kernels for Qwen4 decode, bit for bit the same output |
| `e7564d96b` | 2026-12-09 | feveromo | common: tool-call arguments take their optional properties in any order |
| `e285205ff` | 2026-12-09 | feveromo | server: reuse the cached tokens where the new prompt spells the same text (prompt resync) |
| `69dad3023` | 2026-12-09 | feveromo | llama: restore_srcs puts back the placement as built instead of reading freed compute buffers |
| `94d81c2d8` | 2026-12-11 | feveromo | qwen4exp: BF16 router copy, redux top-k, one launch for the shared expert gate and up |
| `68c7a29c9` | 2026-12-11 | feveromo | qwen4exp: rejection drafting on the fused MTP head, screened output head for top-k samplers |
| `78f0a6793` | 2026-12-13 | feveromo | server: repetition stop: a reply that repeats one block ends with finish reason "repetition" |
| `bc6e23f2e` | 2026-12-13 | feveromo | common: tool-call arguments take at most as many optional properties as the tool declares |
| `3cb9d4772` | 2026-12-13 | feveromo | server: a request that turns thinking off gets no default reasoning effort |
