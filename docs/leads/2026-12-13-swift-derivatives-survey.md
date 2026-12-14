# Swift-Qwen4-35B-A3B derivatives on Hugging Face: survey of 2026-12-13

Copied from the author's research notes ([index](../README.md)). Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Scope: the Hugging Face model tree of `ukisai/Swift-Qwen4-35B-A3B` on 2026-12-13 (8 fine-tunes, 71 quantizations, 1 merge;
the author's tweet of 12-13 counted 6 and 57). Cards, file lists, commits and discussions were read. GGUF headers were
range-read (first 40 MiB) and summed per tensor. One file was compared with ours by range reads. Nothing was downloaded
or run on the GPU. Card numbers are the publishers' own.

Compared against `qwen4gsq-swift-e6-cyber-384k` (the default): Swift's GSQ-RCO IQ3_S + Unsloth's IQ4_XS experts in
layers 0-4 and 22 + the Cyber run-time shard; peak 22,244 MiB at 384K.

VRAM estimates follow the 2026-12-10 survey (author's notes, not copied here): GPU weights = all of shard 1 except
`token_embd` (host). Peak = plain Swift's measured 21,260 MiB + the difference in GPU weights. Check: E6 comes out at
22,272 against its measured 22,244.

## Leads

1. **OS-Software Heretic, spliced into the E6 file (150 MiB, no VRAM change).**
   **Status 2026-12-13: built and partly tested, paused (user); not adopted.** Worse than Cyber on code KLD, tied on agent text, lower agent edit cost only in Cyber's tail; quality eval and decode not run (report: `reports/swift-heretic-20261213/README.md`, author's notes, not copied here). The same evening the default moved off Swift (3D early-stop bug), so this lead now only matters if Swift returns.
   [`OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF`](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF)
   @ `6e756eda6a`. It is an uncensor built for Swift: an OT-Ridge edit of 44 tensors made in BF16. The tensors are
   `ssm_out` / `attn_output` of layers 18-39 and `ffn_down_shexp` of layers 18-39. Routed experts and MTP are untouched.
   - **[lab, range read]** Its `GSQ-RCO-IQ3_S` shard 1 has the same 911 tensor names, types and offsets as our local
     ukisai IQ3_S shard 1. A 64 KiB mid-tensor slice differs in all 44 listed tensors (`NOTICE.txt`) and matches in
     60 of 60 randomly chosen others. Its shard 2 is our `419b9385…` IQ4_NL table.
   - The 44 tensors total 150 MiB: Q8_0 ×24, Q5_K ×10, Q6_K ×5, Q4_K ×4, IQ4_XS ×1. None of them is among E6's 18
     grafted expert tensors, so they can be written at E6's own offsets byte for byte.
   - **[card]** Measured on UD-Q4_K_XL:
     - refusals 207/208 → 3/208 (Gemma 4 two-stage judge, llama.cpp WebUI with tools); thinking on, 50/50 → 0/50;
     - MMLU 81.70 → 81.45 % (14,042 questions, paired McNemar p = 0.126);
     - HumanEval 91.87 → 91.87 %;
     - first-token KL against Swift Q4_K_XL 0.044 (JA) / 0.053 (EN), 200 + 200 harmless prompts;
     - harmless prompts with thinking on: loops 1/50 against 0/50.
   - What it would replace: the Cyber shard, measured on E6 at refusals 0/28, KLD code 0.0477 / agent 0.164 against our
     Q8_0 reference, and quality 42/46.
   - Test: build the splice. Then run `kld.sh` code and agent against E6 + Cyber on the same reference, the 28-prompt
     refusal set (and the 100-prompt set from the refusal-setups (author's notes, not copied here) lead 1 if it
     exists by then), the quality eval and an `ab.py` decode check. Estimate: ~1-1.5 GPU-h.
2. **QUASAR-QAT IQ3_S: more headroom, probably not lower KLD than E6.**
   [`QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF`](https://huggingface.co/QUASAR-QAT/Swift-Qwen4-35B-A3B-GGUF) @ `175f3e4f7a`.
   - **[lab, header]** File size matches ukisai's IQ3_S (shard 1 15.45 GiB), but the layout differs in 150 tensor
     types:
     - experts of layers 0-4: gate/up IQ1_M-IQ2_S → IQ3_XXS/Q3_K (E6 takes them to IQ4_XS); layer 22: IQ2_S → Q3_K;
     - most IQ3_S expert layers below 24 → Q3_K or IQ3_XXS; `ffn_down` of layers 29, 30, 32 and 33 → IQ4_XS;
     - attention / ssm tensors 1,036 → 1,179 MiB (Q5_K-Q8_0);
     - `token_embd` BF16 → IQ4_NL (970 → 273 MiB, host side); `output` Q6_K → Q5_K.
   - GPU weights 15,541 MiB, against 14,864 for plain Swift and 15,876 for E6: estimated peak about 21,940 MiB at
     384K, ~300 MiB below E6.
   - **[card]** KLD against Swift BF16, versus ukisai GSQ-RCO IQ3_S (llama-perplexity): Wiki-512 0.1132 vs 0.1233,
     Wiki-2048 0.0819 vs 0.0891, chat 0.0695 vs 0.0749 (−7 to −8 %). GPQA-D 160/198 is within the binomial SE
     (±2.8 pt) of BF16's 158/198.
   - For scale **[lab]**: the E6 graft bought −13 % code / −15 % agent KLD on our reference, though the corpora and
     references differ.
   - Calibration data are undisclosed (repo discussion #1, unanswered on 12-13). The 2026-11-26 survey skipped
     QUASAR's Inkling build for an undisclosed `attn_output` change.
   - Runtime: our few-row MMQ path covers Q3_K (checked in the source). Speed is unmeasured.
   - Its shard 2 (`284ea283…`, 11.52 GB) is not our IQ4_NL table; pairing its shard 1 with ours is untested.
   - Worth a KLD run only if the parked 384K headroom (author's notes, not copied here) lead comes back.
     Cost: a 15.45 GiB download.

## What the discussions say about Swift itself

- **Accuracy gains are token-cap artifacts** ([#12](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/discussions/12),
  from the published eval logs; no reply from ukisai):
  - Terminal-Bench 2.1: base uncapped scores 354/445 (79.55 %) against Swift's ~77.1 %. The card's 70.11 % for base
    zeroes the 73 trials over 200K tokens, 42 of which passed.
  - LiveCodeBench ran at a 32,768-token cap, and Swift itself was truncated on 348 of 3,165 samples.
- **Consistent with our own runs [lab]**: quality 41/46 for both, with 19 % fewer output tokens. One user's 20 agent
  tasks gave 20/20 for both with 43 % less thinking. A 6-task llama.cpp run saw the saving at `low` effort but not at
  `xhigh`.
- Only attention changed ([#8](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/discussions/8)); we found the same
  on 2026-12-12. No corrected upload: the last weight commit is 12-11, and the GSQ-RCO repo's later commits are README
  and n-gram files only.

## Skipped

- **Other uncensors:**
  - akumaburn LiberShift edits every routed expert's `down_proj`. It would need a full requant and would replace the
    E6 graft. Its first-token KL is 0.212.
  - andrewting: mean KL 0.40 on 24 prompts.
  - Quat3rnion: Transformers / Halogen only; PPL +0.87 %.
  - IsValorum VAL-APEX: its own layouts, and a "won't load in llama.cpp" thread.
  - webmp3 Sakura: OS-Software's Heretic in UD formats.
- **Other runtimes:**
  - Basalt and NVFP4 / FP8 / ninfer need sm_120 or vLLM.
  - EXL3, MLX, Radiance, Halogen, FITQ (KL 0.021 at 4.0 bpw, `tensorfold-native`), BCQ (BC-250), SHI4 (Shifter).
  - SuperLogic DFlash2 needs its Flash2 Windows engine; its head is the base model's.
- **Drafters:** Jlfn's DFlash2 is RadixArk's base-model drafter, run on a fork PR (DGX Spark numbers). No drafter has
  been trained on Swift.
- **Quants outside our class:**
  - bartowski, mradermacher, Beached89 and ukisai's UD-based GGUF: standard layouts.
  - kineticforge Particle: IQ2_XXS.
  - AlekseyCalvin: a duplicate of ukisai's GSQ-RCO.
- **Other:**
  - pually1720 Omni-JP: top-k 16 (the 16-expert idea of 2026-12-12), Japanese, PPL only.
  - nahuelgenchi genesis: an installer repo.
