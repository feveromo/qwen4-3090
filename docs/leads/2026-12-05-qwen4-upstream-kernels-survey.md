# Qwen4 upstream, kernels, drafting and papers: survey of 2026-12-05 (evening)

Copied from the author's research notes ([index](../README.md)). Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Scope: `qwen4u` (SC117 UD-IQ4_XS, runtime v7g `a13c9baa4`, no MTP, n-gram copy drafting, 192K) and `qwen4u-mtp`. Upstream llama.cpp `418fe97b5..7258196bf` (421 commits) and open PRs, triaged against the v7g tree; reference engines; papers; model and drafter changes since the [HF survey of the same day](2026-12-05-qwen4-hf-survey.md). No builds, no GPU runs, no edits to any tree. Gains are estimates from bytes, launch counts and the pre-fusion profile (`reports/qwen4-20261203/fusion/baseline-decode-token-kernels.txt`); none is measured.

## Status (2026-12-06): every lead was worked through

Runtime v7i (`5eda95945`) is live. `qwen4u` decodes 156.4 tok/s (v7g 140.7), 136 at 190K (106). `qwen4u-mtp` decodes 230.5 code / 177.3 prose (195.6 / 156.9), 191 at 190K (128). Rows per experiment: [notes/log.md](../log.md), 2026-12-06. Working notes and the per-lead table with GPU minutes: `reports/qwen4-v7i-20261205/README.md`.

| # | Lead | Estimate | Measured | Status |
|---|---|---|---|---|
| 0 | Decode profile at depth | - | busy 6,806 / 7,897 / 8,845 us per token at 0 / 32K / 176K | done |
| 1 | Use MTP more | +41% / +13% | `qwen4u-mtp` 230.5 / 177.3 against 156.4 plain, +1,088 MiB at 192K; 192K on 54 of 61 router starts | adopted: `qwen4u-mtp` is the default since 2026-12-06 (user choice) |
| 2 | MTP hidden-norm fix | +3-6% code | +2.8% code (inside the noise), acceptance +2.9 points | adopted |
| 3 | Hyper-connection kernels | +6-9% | about -8% busy time at depth 0 (rows per warp, then the chain in 3 launches) | adopted |
| 4 | Indexer keys in place | +1% / +5% | with 7: busy -12% at 32K, -17% at 176K | adopted |
| 5 | Router + top-k in one kernel | +2-3% | +0.4% | adopted |
| 6 | Async host inputs | ~+1% | +1.1% at depth 0, +4.2% at 32K | adopted |
| 7 | F16 rows in the gather | +1.5-3% | row gather 21.5 -> 4.6 us per tensor (see 4) | adopted |
| 8 | Reduced MTP vocabulary | +5-7% | +8.6% code / +7.5% prose, acceptance -1.5 / -1.8 points | adopted |
| 9 | MTP VRAM | -120 to -370 MiB | q4_0 draft K/V: -120 MiB, same speed and acceptance | adopted; the three ports (IQ4_XS head experts, #33068, replay rollback) are open |
| 10 | N-gram table Q8_0 | KLD -6% | no better prediction (ln PPL ratio +0.0007 +- 0.0015) | rejected |
| 11 | DFlash2 again | - | +14.4% code, -10.7% prose, +388 MiB against today's MTP | open, not adopted |
| 12 | Server fixes | - | cost in real sessions 0.9% of GPU time, not from stale drafts; #33379 no gain | not applied |
| 13 | GDN state in place | +1.5% | -212 us per token (-3.2%) | adopted |
| 14 | IQ4_NL trunk | KLD -11% | not measured | skipped: +1.1 GB takes 192K from `qwen4u-mtp` |
| 15 | K/V in host memory | - | - | watch; #33774 still open |

The estimate "165-185 tok/s if 3-7 all land" was too high: 156.4. What is left at depth 0 is the weight read (2.84 ms of the 6.4 ms token) and about 1,370 launches.

## Facts used for sizing

- Weights read per decode token: 2.66 GB, a 2.84 ms floor at 936 GB/s (from the GGUF header; MTP layer and n-gram table excluded). Decode is 7.07 ms GPU per token (llama-bench 144.5 tok/s at depth 0), so about 40% of the floor.
- Pre-fusion decode profile (7.81 ms): `hc_*_up` (Q6_K, K=256, 8192 rows) 80 x ~7.2 us against a ~1.8 us floor; `hc_*_down_inject` (Q8_0, K=8192, 260 rows) 80 x ~4.9 us against ~2.4 us; router `ffn_gate_inp` F32 40 x 4.4 us against 2.2 us; `topk_moe` 40 x 3.6 us; output head 0.47 ms (near bandwidth).
- Depth cost with the QSA gather (pre-fusion llama-bench): 111.1 tok/s at 32K, 104.4 at 98K, 97.6 at 180K, so about 8.4 us per 1K tokens of depth. Not attributed by a profile.
- Real `qwen4u` sessions on 2026-12-05 (`reports/inkling-verify-20261126/tools/journal_spec.py`): 257 requests, 229,329 tokens at 109.5 tok/s. N-gram drafting: 29,914 drafted, 5,519 accepted, 489 verify passes of mean width 60. Only 6,008 tokens (2.6%) came from verify passes, so n-gram drafting saves at most about 2% (the same ceiling as on Inkling, log 2026-11-26). No "forcing full prompt re-processing" line in the journal that day.
- MTP layer `blk.40`: 566 MiB (528 MiB of it are its own 256 experts at Q5_K). `qwen4u-mtp` costs +1,128 MiB at 192K over `qwen4u`.
- Main K/V of the 10 QSA layers: 10.9 KB per token at q8_0 (2.0 GiB at 192K). Indexer cache: each cell row is `[raw key 128 | pooled key 128]` at `type_k` q8_0 (272 B per token per layer, `src/models/qwen4exp.cpp:843-844`), and the pooled half is used only on one row in four.

## Ranked leads

| # | Lead and source | Estimated gain (confidence, basis) | Effort, risk, checks | Overlap with `log.md` |
|---|---|---|---|---|
| 0 | Profile decode after the fusions at depth 0 and 128K-176K (nsys per-kernel table, `speed-bench.py profile --profile qwen4u`) | None; it decides 3-7 | ~5 GPU min | The last per-kernel table predates the 2026-12-04 fusions |
| 1 | MTP: the file's own head, profile `qwen4u-mtp` | +41% code / +13% prose at temperature 1 over `qwen4u`; 128 against 106 tok/s at 190K (measured, log 2026-12-05). N-gram drafting gives at most ~2% in real sessions | +1,128 MiB at 192K; the user's VRAM choice | Adopted as an extra profile 2026-12-05 |
| 2 | MTP hidden-norm fix, upstream #33778 (`0a069810e`), with #33702 (`a105b1924`). v7g still norms per stream (`src/models/qwen4exp.cpp:330`, `:642`) | Upstream: code acceptance at depth 3 66.8% → 73.2%, mixed chat 46.0% → 47.5% (GB10); issue #33723: position 1 61.4% → 70.2%. Estimate +3-6% code, ~+1% prose on `qwen4u-mtp` (low-medium: other card and depth). May make n-max 3 worth a retry | S, applies cleanly. Target output unchanged, so check acceptance and the distribution test, not KLD. References disagree (HF transformers and Strata's `--mtp-hnorm stream` keep per-stream), so A/B both on acceptance | None. Changes the MTP baseline of the DFlash2 row (2026-12-05) |
| 3 | Hyper-connection mat-vecs: one-column non-ID small-K rows per warp for `hc_*_up` (the warp-rows path is gated on `has_ids`, `ggml/src/ggml-cuda/mmvq.cu:2608-2610`), more K-split warps for the 260-row `hc_*_down_inject` (the Q8_0 rows rule needs > 656 rows, `:2338-2343`). Larger version: Strata's fused HC read (`fused_gr_down` + `fused_gr_up`, q8_1 output; [Strata](https://github.com/alesha-pro/Strata), MIT) | −0.4 to −0.6 ms per token, +6-9% decode at every depth, both profiles (medium: 968 us measured pre-fusion against a 336 us floor). Strata's sm_86 defaults turn its fused HC read on (`STRATA_QFUSE`); it reads more HC bytes than we do (BF16) and is still ~1.5 ms per token faster than v7g | S-M (kernel config), M-L (fused read). KLD at ub 1 and 8 against the qwen4 floor 0.016; `test-backend-ops` | Extends the 2026-12-04 fusion row and `a13c9baa4` |
| 4 | Indexer pooled keys read in place: `gather_pooled` copies every pool's key to F32 each step (`src/models/qwen4exp.cpp:871`, `src/llama-memory-hybrid-idx.cpp:605`), although the lightning indexer reads q8_0 keys (`lightning-indexer.cu` vec and tile cases) | −0.09 ms at 32K, −0.18 at 64K, −0.5 at 176K: +1% / +2% / +5% (medium: ~1 KB per pool per layer of extra traffic). Follow-on: a separate pooled array saves ~190 MiB at 192K | S-M. Compare the top-k selections, then KLD | None (the 2026-12-04 re-pool probe was another change) |
| 5 | Router GEMV and top-k in one kernel (Strata `route_and_plan_256x8`, adapted from llama.cpp's `topk-moe.cu`, MIT; our Inkling router kernel `0699b3fee` as template) | −0.15 to −0.25 ms, +2-3% (low-medium) | M. KLD (routing order) | Inkling router kernel in v7f (2026-11-24) |
| 6 | Async host inputs, upstream #30685 (`62d6c8cb3`): one sync per split in place of a sync and blocking copy per input (`ggml/src/ggml-backend.cpp:2116-2125`) | −60 to −90 us per token in the server, ~+1% (medium) | S; all hunks but one trivial one apply. Keep host inputs written after `compute_async` (backend sampler `restore_srcs`) behind the sync | qwen4 README plan item 4; host-gap row 2026-12-04 |
| 7 | QSA gather without F32: convert the selected q8_0 rows straight to F16 (`ggml_get_to_fp16_rows_cuda` from #33427), or read them through a row list as #33682 does; plus the `k_get_rows` grid-stride fix #33140 (`765002119`, applies) | −0.1 to −0.2 ms past ~9K cells, +1.5-3% (low-medium). #33682 alone does not reach our decode: the gather graph comes first (`src/models/qwen4exp.cpp:997-1007`) | S-M. KLD at depth against the gather floor 0.0133 | Extends the QSA gather (`d9fda2f02`, 2026-12-04) |
| 8 | Reduced-vocabulary MTP draft: port our fused `--spec-draft-vocab` (qwen35 only, `common/arg.cpp:4326`) to qwen4exp `graph_mtp`. Upstream #29143 is qwen35 only | ~0.8 ms less per n-max-2 cycle, +5-7% on `qwen4u-mtp` (medium). vLLM [#59740](https://github.com/vllm-project/vllm/pull/59740): +16% at concurrency 1, k=3; quant-mind 65,536-row head +13.9% with an INT4 head | M. Lossless. Check acceptance on code, prose and a non-English prompt (a static list loses on multilingual text) | qwen4 README plan item 2 |
| 9 | MTP VRAM: draft K/V q4_0 (draft only, lossless; speed within noise on 2026-12-04), MTP experts Q5_K → IQ4_XS (~−120 MiB), shared partner compute buffer #33068 (~−130 MiB, port), replay rollback for qwen4exp (snapshot states ~−120 MiB, port; replay is gated to qwen35, `src/llama-memory-recurrent.cpp:41`) | MTP's extra cost 1.13 → ~0.65-0.8 GiB (medium, arithmetic) | S for the first two, M-L for the ports. Acceptance check | Draft ub 16 and q4_0 draft K/V rows, 2026-12-04 |
| 10 | N-gram table Q8_0 or Q5_1 (Unsloth `engram/`) | Unsloth: mean KLD 0.0375 → 0.0352 with UD-Q4_K_XL (−6%); smaller relative gain on our IQ4_XS trunk (0.0532). No VRAM | S. RAM page cache +4-10 GB; decode with a cold cache; `kld.sh`, gate | HF survey lead 1 (same day) |
| 11 | DFlash2: nothing new to pull. #33695 is still open; its later commits re-scope the capture, which v7h already does; dymoo weights not out | Re-measure against MTP after item 2 | — | DFlash2 row 2026-12-05 (open) |
| 12 | Server fixes #32771 (stale tokens after a stop inside an accepted draft), #25592 (hybrid checkpoints), #33379 (sampler snapshot); all apply | No full re-processing seen in 257 requests, so no measured cost yet | S. Reproduce first (long request, short side request, long continued) | — |
| 13 | GDN state read in place (#30139 idea; v7g copies every state with `get_rows`) | ~−0.1 ms, +1.5% (low; state size assumed) | M. Aliases the fused GDN cache write | — |
| 14 | UD-IQ4_NL trunk with OpenUncensored's `edit.safetensors` re-applied (SC117 has no IQ4_NL) | Unsloth: KLD 0.0532 → 0.0474, BFCL 0.868 → 0.885 (CIs overlap); +1.1 GB, 192K only on an idle card | M | HF survey lead 4 (same edit) |
| 15 | Watch: QSA K/V in host memory (BasinKV, [zellige.ai](https://zellige.ai/research/basinkv-qwen4); upstream #33774) | Frees ~2 GiB at 192K (MTP plus 256K, or more context); PCIe gather ~22.6 MB per token ≈ +0.9 ms unless overlapped | L, high risk; BasinKV license not found; #33774 tested on Windows | — |

If 3-7 all land, plain decode would be roughly 165-185 tok/s at short context, about Strata's 181.4 (optimistic upper range, not a prediction).

## Closed or not worth doing

- 4-bit K/V for the QSA layers, to fund MTP: BasinKV measured WHT-INT4 K/V at 6/18 against 15/18 for INT8 on 18-turn coding; V has 6.1x channel outliers, and K8V4 attention error is ~10x K8V8. Not tried; do not.
- More n-gram drafting work (#33352, vLLM GPU suffix decoding): ceiling ~2% here.
- Not relevant to this profile: #29143 (qwen35 only), #33734 (qwen4exp already crops the last layer, `src/models/qwen4exp.cpp:535-542`), #33007 (superseded by #33682), #33819 (CUB top-k off with CCCL 3.1.4), #32159 (expert rows 512 / 2048 divide evenly), #32519 (one sequence), #33019, #33618, #33426, #33790 (patterns only), #33673 (upstream replay path; qwen4exp uses snapshots here).
- Megakernel: Flint (4090) found it slower than a full-step CUDA graph; MegaQwen measured a grid sync barely cheaper than a graph kernel boundary on a 3090 ([paper survey](2026-11-23-paper-survey.md)).
- Papers without code or needing retraining: HybridSpec ([2611.04055](https://arxiv.org/abs/2611.04055), greedy, no code), ADIndex, Multi-layer Indexer (quality cost), DMTP (retrained drafter). Hyper-connection papers are training-only.
- New uncensored variants after the HF survey: none worth a switch.
- Rebase onto upstream now: no. Hazards: #33087 moves every CUDA fusion matcher to `fusion.cu`; the FA bias API change (#33178 and others) shifts argument slots (`src/models/qwen4exp.cpp:1097` passes `sel` positionally); #32669 removes the `_s` scale overloads our qwen4exp uses; #31669's GDN replay API differs from ours. Cherry-pick 2, 6 and 7 instead.

## Reference engines

- Strata `qwen4-opt` ([repo](https://github.com/alesha-pro/Strata), MIT): 181.4 tok/s plain decode at temperature 1 on a 3090 at 300 W, UD-IQ4_XS experts as stored, int8 K/V, 256K context; 256K plus MTP in 23,954 MiB. MTP 288.8 / 319.6 are greedy only (per its upstream DETAILS doc); an independent rerun got 204 / 251 greedy at 4.4K ([Niko1221/Strata#7832](https://github.com/Niko1221/Strata/issues/7832), subagent-sourced).
- vLLM on 2x3090 (quant-mind SM86-Fast, lulakien overlays): TP2, FP8 K/V or INT4 experts; not comparable, but their `hcfuse`, `moefast`, `gdn86` and `qsa86` overlays and the reduced draft heads are design references.
- inference.rs on one 3090 about 141 tok/s (aggregator, not checked). ik_llama.cpp: qwen4exp with MTP; its indexer fusion helps prefill only.

## Sources

Checked by me: llama.cpp #33778, #33723, #33682, #33007, #33774, #32159, #33695 (state and commits) through `gh`; the [Strata README](https://github.com/alesha-pro/Strata), [Unsloth Qwen4 docs](https://unsloth.ai/docs/models/qwen4) and [BasinKV](https://zellige.ai/research/basinkv-qwen4) through `web_fetch`; every v7g `file:line` above. Subagent-sourced, not re-checked: the vLLM PRs and blog, HybridSpec, Flint, quant-mind and lulakien cards, Strata kernel files (`fused_gr`, `native_router.cu`, `verify_kernels.cu`, `nv_defaults.cpp`), and the per-commit `git apply --check` results (scout notes were in `/tmp/llamacpp-local-q4survey/`, deleted after this survey).
