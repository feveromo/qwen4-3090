# Qwen4 GSQ-RCO derivatives and new Qwen4 tunes: survey of 2026-12-06

Copied from the author's research notes ([index](../README.md)). Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Scope: Hugging Face on 2026-12-06 (late). (1) Every repo derived from [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (model tree plus names with GSQ/RCO). (2) Every repo tagged as a fine-tune, adapter or merge of `Qwen/Qwen4-35B-A3B` (296, plus 26 one level down), and 57 "35B" names with no model family in the name, to catch tunes without a Qwen4 tag. Cards read; nothing downloaded or run. The [2026-12-05 HF survey](2026-12-05-qwen4-hf-survey.md) covers the tunes it already lists (Smaug Dial, Pi-Agent, dymoo, rdsm Hermes RL, looped adapters, Tenet and others); they are not repeated here.

ISTA's repo: two README-only commits after our pin `07427053` (latest `59927ab1`, 2026-12-06 22:47). The IQ3_XXS shard is unchanged (`187f5736…`). New in the card: Terminal-Bench 2.1 and DeepSWE, one seed each. IQ3_XXS 62.9 / 63.7 against base 61.8 / 62.8, five-benchmark recovery 100.2% (IQ3_S 98.4%); the old "IQ3_S if it fits" advice is gone. Announced by [@mhelcig](https://x.com/mhelcig/status/2129493071955972108); smaller builds "coming soon".

## GSQ-RCO derivatives of Qwen4

No trained fine-tune of Qwen4 has its own GSQ-RCO run. Every derivative reuses ISTA's file and edits or repacks it.

| Repo | What it is | For us |
|---|---|---|
| SC117 abliterated-GSQ-RCO | Rank-2 refusal edit baked into 78 tensors | `qwen4gsq` before v7k; the run-time edit measured better (log 2026-12-06) |
| Abiray Uncensored-abliterated | Scaled OpenUncensored delta, baked; IQ3_XXS 16.34 GB (ISTA 15.54) | Same edit, more VRAM |
| onemunanoyo Abliterated | Edit moved onto ISTA's fixed grids, same sizes | Same edit as SC117 |
| alesha-pro Uncensored | Weights untouched, a control vector applied by the Strata engine | Same idea as our run-time edit; Strata only |
| KNTO-PAWR wirdGEAS-Q4-Cyber | No card; tags ISTA + orcarouter abliterated; IQ3_S size | Unknown |
| Cold-ServeLabs Ungarbled | Language-leak LoRA fused in F16 into 221 dense tensors; experts byte-identical; IQ3_XXS 19.00 GB, about 3.5 GB more on the GPU | Only if leaks show up; not uncensored |
| orphytype kestrel | ISTA IQ3_XXS + LPFchan leak fix in `output.weight` | Intel Arc engine only |
| webmp3 Unofficial 25B / 19B | Expert-pruned builds for 8 to 12 GB cards | No |
| lethalbeats Strata, WaveCut / raghualgt NInfer, DjsantiX Basalt, A-not-the PLE pack, SolsticeAI mirror, bouroo LM Studio repack | Engine packs, mirrors, renamed shards | No |

## New Qwen4 tunes (not GSQ)

- **[Kvark-Sparkle-2.0](https://huggingface.co/Egzakta/Kvark-Sparkle-2.0-35B-A3B)** (Egzakta, Apache-2.0): rank-32 LoRA, merged, on the 130 attention projections only; every other tensor byte-identical to the base (experts, MTP, n-gram table). Verifier-filtered self-distillation toward shorter reasoning. 313 held-out items: reasoning tokens −24.9% mean, −46.8% median; accuracy 71.6% against 73.5% (−1.92 pp, 95% interval −5.8 to +2.2). Per benchmark 25 to 32 items: FRAMES −9.4, FinanceBench −6.3, GPQA +6.3, LiveCodeBench 0. Evaluated at `high`, not `xhigh`.
- **[Cyber-Frost-35B](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B)** (Blackfrost): BF16 abliteration of all writers in layers 8 to 39, then an r32 LoRA on attention and the shared expert (90 steps), merged at 0.25. +13 of 922 STEM items over stock, but stock ran at `high` / 32K and Cyber-Frost at `xhigh` / 64K. Still refuses 24.6% on its own false-refusal set and 28 to 38% on AdvBench/StrongREJECT (our edit: 0 of 28). No GSQ build.
- Narrow or weak: Gryphe StyleTune (fewer clichés, on OpenUncensored), ScarletKc-3.0-Flash (RP; author says wait for an update), Flux CyberAgent (cyber SFT, 75% thinking-off data), rico03 Opus-distill QLoRA, SatellaCortex (r16 LoRA, 4K training context), deskwork (India office tasks), CTRL (dated historical facts), Quasar / NOVA (identity only), OpenJev / Jeffan (multiple-choice scorers, no text), Triolet (distilled, far below base: LiveCodeBench 28 against 60), Veloxy A9B (k 8 → 56 experts, about 3× the compute), AitherZeal (5 GiB browser build), AtomicChat Pi-LoRA (rank 8 on layer 39 q/v; 4 tasks, thinking off).
- Not Qwen4: flintglass Prism* (Qwen3.6-35B-A3B), Darwin-35B (Qwen3.5).

## Leads

1. **Kvark-Sparkle graft onto `qwen4gsq` (M):** only attention changed, so the experts and MTP head stay ISTA's. Take Kvark's 130 attention tensors minus base (BF16), add them to GSQ's attention tensors, and requantize those at their RCO types (Cold-ServeLabs kept F16 instead and paid 3.5 GB). The prize is shorter thinking at `xhigh`, so fewer tokens per turn. Risks: the document-QA drop (FRAMES, FinanceBench) hits llamacpp-local's research use, and the refusal edit was fitted on the base model. Check: quality eval, refusal set, mean output tokens, `kld.sh` against `qwen4gsq`.
2. **Language-leak fix (S, only if seen):** Cold-ServeLabs measured more leaks with `presence_penalty` 1.5; our profiles use 0. LPFchan's rank-37 `output.weight` LoRA is the cheaper route than Ungarbled (no extra VRAM if merged at Q8_0/Q6_K).
