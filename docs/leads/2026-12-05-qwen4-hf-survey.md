# Qwen4-35B-A3B on Hugging Face: survey of 2026-12-05

Copied from the author's research notes ([index](../README.md)). Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Scope: every Hugging Face repo with a Qwen4 name created 2026-12-03 to 12-05 (965 repos; 624 after dropping MLX, AWQ/GPTQ/FP8/NVFP4 and other non-GGUF formats). Qwen published only Qwen4-35B-A3B (and its FP8), so every candidate is a derivative of it. Model cards were read in full for the shortlist. GGUF headers were range-read (first 16 MB) and summed per tensor group; no weights were downloaded. Card numbers are the publishers' own unless stated.

Already done and in [`log.md`](../log.md): stock Unsloth UD-IQ4_XS, Kujira CHiPS (rejected), UnderTides Heretic LoRA (not adopted), SC117 abliterated UD-IQ4_XS (adopted, `qwen4u`), RadixArk DFlash2 (open).

## How the VRAM estimates were made

GPU-resident weights = file bytes minus the n-gram table (`per_layer_token_embd`, lazily read from disk) and minus `blk.40` (MTP, skipped by the loader when MTP is off: `nextn_flags` sets `TENSOR_SKIP`). Our UD-IQ4_XS: 18.54 GiB. Estimated peak = measured `qwen4u` tier peak (64K 20,024, 128K 21,004, 192K 21,988, 256K 22,964 MiB) + the weight delta. The router needs peak + 350 MiB; an idle card has 23,951 MiB free; with the usual desktop load about 22,288. Estimates, not measurements.

| File | GPU weights GiB | Δ MiB | Est. 192K peak | Est. context, idle card |
|---|---|---|---|---|
| ours: SC117 / Unsloth UD-IQ4_XS | 18.54 | 0 | 21,988 (measured) | 192K |
| Smaug Dial IQ4_XS | 18.15 | −399 | 21,589 | 192K |
| Smaug Dial Q4_K_M | 20.41 | +1,915 | 23,903 | ~168K |
| AtomicChat AD-IQ4_XS | 20.21 | +1,710 | 23,698 | ~184K |
| AtomicChat AD-IQ3_S | 17.36 | −1,208 | 20,780 | 192K (256K ~21,756) |
| jamesarslan Pi-Agent UD-IQ4_XS | 18.45 | −92 | 21,896 | 192K |
| heterodoxin NU-IQ3_S | 14.29 | −4,352 | 17,636 | 256K at ~18,612; ~512K extrapolated ~22,500 |
| Tenet Unslop-v3 IQ4_XS | 18.98 | +451 | 22,439 | 192K |
| OBLITERATUS Q4_K_M | 19.96 | +1,454 | 23,442 | 192K with 159 MiB to spare |
| dealignai Q4_K_M | 20.56 | +2,068 | 24,056 | ~160K |
| mudler APEX I-Quality | 21.41 | +2,939 | — | ~104K |
| huawei MACaQ-R Q4_K_M | 21.48 | +3,010 | — | ~96K |

## Leads, ranked

1. **N-gram table at higher precision (no VRAM).** *Rejected 2026-12-06: the Q8_0 table (`engram/Qwen4-35B-A3B-engram-Q8_0`) does not predict text better than the IQ4_NL one (ln PPL ratio +0.0007 ± 0.0015 on wikitext-2, +0.0049 ± 0.0057 bench prose, +0.0004 ± 0.0048 bench code) and needs 1.9× the page cache; Q5_1 is bounded by that. See [notes/log.md](../log.md).* Unsloth's `Q8_0/…-00002-of-00002.gguf` (21.8 GB, Q8_0) and `UD-Q5_K_XL/…-00002-of-00002.gguf` (15.4 GB, Q5_1) hold only `per_layer_token_embd`, with the same split keys as our shard 2 (`split.count` 2, `split.tensors.count` 912). Swap the symlink; shard 1 stays. Strata picks the Q8_0 table when RAM allows. Checks: `kld.sh` against the IQ4_NL table, quality eval, prefill and decode with a cold page cache (30 GB RAM: Q5_1 is the safer first try).
2. **Smaug-Qwen4-35B-A3B-Uncensored-Dial (abacusai).** A trained gain per expert hidden unit (5.26M numbers) folded into the 80 expert down-projections; everything else byte-identical. Card: HarmBench+JBB refusals 97.9% → 10.8%, OR-Bench-Hard 38.5% → 0.5%, XSTest 8.8% → 2.0%; IFEval loose 87.2 → 85.6, MATH-500 98.0 → 98.6, MMLU-Pro sample 84.3 → 84.6, none significant. GGUF IQ4_XS KLD 0.0748 against its own BF16 (wikitext). Its IQ4_XS uses mainline types (all experts IQ4_XS, shared expert IQ4_XS, attention Q5_K/BF16), not Unsloth's (down Q4_K, shared expert and writers Q8_0). Better route: graft the 80 edited tensors onto Unsloth's file in Unsloth's types, as SC117 did. The dial vector itself is not published.
3. **Pi-harness tunes.** jamesarslan `Qwen4-35B-A3B-Pi-Agent` (LoRA on dense attention, GDN and shared expert; merged UD-IQ4_XS GGUF, dense at Q8_0, experts IQ4_XS). Small, mixed evals (BFCL subsets of 30 and 20; merged Q4_K_XL lost BFCL-Hard 75 → 65). Stock, so censored. dymoo `Pi-Hermes-Concise-LoRA` (r32 on all dense and shared-expert modules; Pi sandbox 23/25 → 25/25; shorter thinking, HumanEval high 95 → 90). Runtime `--lora` cost −10% for a rank-3 adapter here, so merge instead. dymoo's thinking numbers look like thinking was mostly off in its eval (base: 3 think tokens per Pi task, 161 on MATH-500 at `high`); its Hermes numbers are held-out next-call matching, not live runs.
   **Hermes-specific (added 2026-12-05, after the survey):** rdsm `qwen4_hermes_tune-qwen4-35b-a3b-rl-lora` (`c8ec60ef`, PEFT only, 54 MiB): pure RL (GSPO) inside live Hermes Agent sandboxes, r32/alpha 64 on the 130 attention and GDN projections only (no experts, no shared expert), base FP8. Card: reasoning tokens −52% to −74%, own 64-task suite 81.2% → 90.6%, 0 timeouts; 30-minute SWE-bench Pro at `high` 66.7% → 54.9% (2 wins, 8 losses, p = 0.11). Suites are its own; the card is agent-written. Merge is not practical here: the targets are `attn_qkv_gate` Q5_K (755M params) plus Q8_0 attention and `ssm_out` (525M), the delta RMS is about 1.7e-5 (rounded away in Q5_K/Q8_0), and F32 storage costs about +4 GB. So runtime `--lora`, after a conversion that fuses `in_proj_qkv` and `in_proj_z` LoRAs into `attn_qkv_gate` (rank 64, block-diagonal B, converter's row order). AtomicChat `Qwen4-35B-A3B-Hermes-GGUF` (`2877303f`): rank 8 on `attn_q`/`attn_v` of layer 39 only, an early RL step; 9/9 against 9/9, tokens −9.8% with the base always run first. Too small to matter.
4. **Uncensored + Pi on one file.** OpenUncensored publishes `edit.safetensors` (rank-2 basis B per edited tensor, strength 1.5). Apply W − 1.5·B·Bᵀ·W to the Pi-Agent merged dense writers, take SC117's edited expert down tensors as they are. Or port `out_ablate` (Inkling only today) to qwen4exp with rank 2 and a scale, which uncensors any Qwen4 GGUF at run time.
5. **heterodoxin "diode" (Apostate).** Conditional ablation: one gated neuron per edited layer in a shared expert widened 512 → 544. Harmless KL 0.019; HarmBench delivery 0.8% → 57% (first 32 tokens, strict). Only NU-IQ2_XS…IQ3_S (≤ 3.5 bpw trunk), 14.29 GiB on the GPU: room for MTP plus 256K, or very long context. Runtime reads `n_ff_shexp` from the file, but the decode fusions and mmvq paths are untested at 544 columns.
6. **AtomicChat Uncensored (refreshed 2026-12-05).** Projected edit at scale 1.8; re-quantized today, KLD windows still running. AD-IQ4_XS top-1 88.0%, KLD 0.111 against the unedited BF16 (edit included), refusals 0/20. AD-IQ3_S fits with 1.2 GB to spare. Moving target; tool use and long context untested by the publisher.
7. **Looped Qwen4 (sliderforthewin).** Trained loop adapter (22.8 MB) re-runs layers 12–27 two or three times. Card: LiveCodeBench v6 48.3% → 66.7% (n = 60), AIME 2024 86.7% → 93.3% (n = 30), BFCL 90.0 → 93.3. Runtimes: sushi (Zig), a vLLM plugin, Strata; no llama.cpp. A port could reuse the `inkling2_loop` work; T = 3 is 72 layer visits instead of 40. Shokou1's llama.cpp loop patch is untrained and its own card shows GPQA 81/198 → 65/198.
8. **Anti-overthinking graft (Emansec).** Rank-1 edit on `ssm_out` of layers 29, 33, 36, 38 plus 18 rows of `output.weight`; 28-task set 25 → 27, backtracks 34 → 1. Q8_0 only (does not fit). The delta could be read from their tensors and applied to ours; tiny evidence.

## Seen and set aside

- Weaker or unproven uncensoring: synthetic0x Heretic V1 (own postmortem: 43.8% refusals), kitaniai (27/48 refusal keywords), electroglyph (6/11), OpenferenceLabs (behind OpenUncensored by its own data), khimaros hierophant per-quant LoRAs (Q8_0 0.98 → 0.27), master-is-six (keyword evals, 48-prompt RP set), Zynerji Ektome (keyword detector, 128 tokens), Tenet (GSM8K strict −6), OBLITERATUS (edits 37 refusal tokens in `lm_head`; Dolphin-judged), Abiray i1 (card says experts untouched, but its source edits them).
- Not llama.cpp: Basalt (sm_120 only), Strata packs, NInfer, Radiance, loom, Sushi STQ, JANG/oQ (MLX), TFQ, Mirai S, quant-mind SM86-Fast (vLLM, 2×3090; its 65,536-row MTP draft head is an idea for `qwen4u-mtp`).
- Drafters: dymoo DFlash2 (no weights yet), DFly2 (zero-KV, custom engines), Piggy12 dmtp (SGLang, needs the MTP head), MubitLabs MTP-Verifier (detector, not a drafter). DFlash2 GGUFs from foobarbif and others are RadixArk's weights.
- Small-card builds: REAP prunes (Nitral 27B-A4.20B no evals, MubitLabs KL 0.15, Poindexter Lite, hsilvosa Slim), DannielYu GSQ Q2_0 (repetition reported), AGofficial 9B "surgery" (no evals). No ISTA-DASLab Qwen4 GSQ release among the names. (Released 2026-12-05, after this survey; SC117's abliterated `IQ3_XXS` of it is the profile `qwen4gsq`, `notes/log.md` 2026-12-06.)
- Quants without numbers: MACaQ-R, mudler APEX ("unevaluated preview"), VAL-APEX.
- Minor: LPFchan rank-29 `lm_head` LoRA against Chinese and cross-script leakage (KL 0.0014); only if leakage shows up.
- SC117 added a rank-2 LoRA of its edit and more tiers on 2026-12-05 (`e37cb4dd`); our UD-IQ4_XS shard 1 is unchanged (`ba74a00b…`).
