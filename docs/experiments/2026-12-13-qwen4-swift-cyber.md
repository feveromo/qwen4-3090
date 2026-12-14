# Swift with better experts and Cyber's refusal edit (2026-12-13)

Copied from the author's research notes (`reports/qwen4-swift-cyber-20261213/README.md`; [index](../README.md)). File names without a directory are in that folder. Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Question (user): a model like Swift, but with some uncensoring (Cyber or similar) and a lower KLD. Result: profile `qwen4gsq-swift-cyber-384k` (llamacpp-local, not the default).

## Build

- **Experts.** Swift's GSQ-RCO IQ3_S differs from ISTA's IQ3_S only in its 100 attention tensors; the other 811,
  every routed expert included, are byte-identical (checked tensor by tensor, `blake2b`). The graft study of 12-11
  (`../qwen4-gsq-graft-20261211`) found expert bytes buy KLD at about the same rate per GB in any layer and cost no
  decode, while attention bytes cost 4-5% decode. So: the routed-expert gate, up and down of the 15 layers where ISTA
  keeps experts below IQ3_S (IQ1_M / IQ2_* / IQ3_XXS: layers 0-4, 8, 9, 11-13, 15, 18, 22, 35, 37) copied byte for
  byte from Unsloth's UD-IQ4_XS file 1 (IQ4_XS gate/up, Q4_K down): +1,978 MiB, the most that keeps 384K.
  `tools/graft.py --arm layers` (new arm), checked by `tools/verify.py` (metadata equal, 45 tensors from the donor,
  the rest base bytes). Built twice: on Swift (`~/Models/qwen4-35b-a3b-swift-gsq-rco/graft-e15/`, SHA-256
  `9024fd35…`) for use, and on ISTA's IQ3_S (`~/Models/qwen4-35b-a3b-gsq-graft/iq3s-e15/`, `b9e872ea…`) to measure
  against our Q8_0 reference, which is the base model: the same expert bytes either way.
- **Refusal edit.** sergiogmn's Cyber LoRA (`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF` `a9f200d7`,
  `Qwen4-35B-A3B-Cyber-LoRA.gguf`, 74 MB, SHA-256 `db31a6e7…` = the repo's SHA256SUMS): `W − 1.55 B Bᵀ W` on the three
  block writers of layers 8-35, refusal directions for thinking off and low, orthogonalized against the harmless mean
  and the top 3 coding principal components. `tools/make_ablate.py` (the P3 converter of 12-06, given `--name` and
  `--source`) turned it into a shard against Unsloth's Q8_0: both eigenvalues 1.550 in all 28 layers, fit residual
  ≤ 0.8%, routed experts within 0.08% of the shared expert's projection, 56 tensors
  (`~/Models/qwen4-35b-a3b-cyber-sergiogmn/ablate/`, `1468a2aa…`). Log: `make-ablate-cyber.log`.

## Results (runtime qwen4-3090-20261213; `tools/run-all.sh`, log `run-all.log`)

KLD against our Q8_0 reference (`~/.local/state/llm-lab/kld-ref/qwen4-35b-a3b-q8_0-unsloth/`, code 128×512, agent
50×2048, live reading settings), on ISTA's IQ3_S (logs in `kld-q8/`). "Swift + P3" is today's default.

| Weights (as on Swift) | Code mean | Code median | Agent mean | Agent median | Agent same top |
|---|---|---|---|---|---|
| IQ3_S, no edit | 0.0470 | 0.00249 | 0.1742 | 0.01103 | 90.03% |
| IQ3_S + P3 (Swift + P3, default) | 0.0536 | 0.00287 | 0.2012 | 0.01331 | 89.04% |
| IQ3_S + Cyber | 0.0551 | 0.00287 | 0.1919 | 0.01380 | 89.13% |
| e15, no edit | 0.0359 | 0.00188 | 0.1351 | 0.00843 | 91.23% |
| e15 + Cyber (candidate) | 0.0438 | 0.00225 | 0.1527 | 0.01078 | 90.22% |

Paired per chunk (`tools/paired.py`, 20,000 bootstrap resamples):
- e15 + Cyber − IQ3_S + P3: code −0.0097 [−0.0116, −0.0080], 115/128; agent −0.0486 [−0.0773, −0.0273], 49/50.
- e15 − IQ3_S: code −0.0110 [−0.0127, −0.0095]; agent −0.0390 [−0.0579, −0.0242], 50/50.
- Cyber − P3 on IQ3_S: code +0.0015 [+0.0006, +0.0025]; agent −0.0093 [−0.0186, −0.0014]. The coding protection
  does not show on our code corpus; on agent text Cyber moves the model less than P3.

Server checks (the profile's flags; probes by `../qwen4-gsq-graft-20261211/tools/probe.py`):

| Arm | Refusals (28 × 2 seeds) | Quality eval | Mean output | 384K recall, peak |
|---|---|---|---|---|
| A Swift + P3 (default) | 0 / 28 (12-12) | 41/46 | 950 tokens | 6/6 + 6/6, 21,260 MiB (12-12) |
| B e15 + Cyber (candidate) | 0 / 28 | 43/46 | 779 tokens | 6/6 + 6/6, 23,230 MiB |
| C Swift + Cyber | 0 / 28 (64K) | 43/46 | 962 tokens | |

- B against A: 4 fail→pass, 2 pass→fail (McNemar p = 0.69), no regression; output −18%. C against A: same flips, output
  +1%, so Cyber did not lengthen thinking here (its card saw longer thinking on hard prompts at a 3,072-token cap).
- Decode, `ab.py` greedy, ABBA ×4, depth 0, both arms with Cyber: e15 is +3.4% [+1.9, +4.9] faster than Swift (code
  +4.0%, prose +2.7%), draft acceptance 0.627 against 0.593. The closer trunk accepts more of the MTP head's drafts.
  `../bench/ab/20261213-035607-e15-cyber-vs-swift-cyber-d0`.
- 384K fits: peak 23,230 MiB + the 350 MiB margin against 23,951 MiB free on an idle GPU leaves 371 MiB. Another GPU
  app holding more sends the router to the 192K tier (not measured; estimated 20,802 MiB).
- `LLAMACPP_LOCAL_PROFILE=qwen4gsq-swift-cyber-384k make check` and `make smoke` pass.

## Not measured

- KLD against Swift's own full-precision model: there is no Swift reference. The graft changes only base-model
  experts, so its effect is the base measurement above; the edit was measured on the base too.
- A refusal set larger than 28 prompts (all arms are at 0, so the set cannot separate them), refusals with thinking
  off, and long agent sessions (loops: production meter).
- The lower context tiers' peaks.

GPU time: KLD 10 runs 5 min, probes 5 min, quality 3 × 2.5 min, A/B 3 min; about 25 min in all.

## Second run: 6 grafted layers for VRAM headroom (`tools/run-e6.sh`, log `run-e6.log`)

Why: with the 15-layer build (B) the default at 384K, a WebGL browser game on the same GPU ran at low fps (user report).
The display hangs off the Ryzen iGPU, but `~/.local/share/applications/google-chrome.desktop` renders Chrome on the
3090 (PRIME offload). The game in a GPU Chrome (`tools/gameprobe.mjs`: throwaway headless profile, ANGLE Vulkan,
2560x1440, rAF fps and p95 over 3 s, two of its scenes) holds 728-737 MiB on the 3090; the user's own Chrome
held 200-700 MiB besides. On the iGPU (ANGLE GL-EGL) the game runs at 26 fps, so moving it there is no option.

| Router at | game fps (idle / generating) | WebGL context |
|---|---|---|
| no model | 60 / - | kept |
| B (15 layers), 384K | 60 / 42, frames not drawn | **lost** in both runs |
| B, 192K (forced) | 60 / 60 | kept |
| B, 128K (forced) | 60 / 60 | kept |
| E6 (6 layers), 384K | 60 / 60 (p95 16.8 ms) | kept |
| Swift + P3, 384K | 60 / 60 | kept |

So the cause was VRAM alone: next to a router at a size that fits, generation (192-245 tok/s) did not cost the game a
frame. The user ruled out a smaller context (384K is a fixed requirement).

E6 = Swift with the expert tensors of only the 6 layers where ISTA's gate/up experts are 1-2 bit (0-4: IQ2_XXS,
IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S; 22: IQ2_S) from UD-IQ4_XS: +1,012 MiB, against +1,978 for the 15. The 9 dropped layers
were IQ3_XXS gate/up (8, 9, 11, 12, 13, 18, 37) or IQ3_XXS down (15, 35). Built and verified as before
(`build-swift-e6.log`, `build-iq3s-e6.log`); profile `qwen4gsq-swift-e6-cyber-384k`.

| Mean KLD vs Q8_0 (on ISTA IQ3_S) | code | agent |
|---|---|---|
| Swift + P3 (A) | 0.0536 | 0.201 |
| Swift + Cyber (C) | 0.0551 | 0.192 |
| E6 + Cyber | 0.0477 | 0.164 |
| B: E15 + Cyber | 0.0438 | 0.153 |

- Paired against C: E6 -0.0074 [-0.0088, -0.0060] on code (lower in 108/128 chunks), -0.0278 [-0.0508, -0.0126] on
  agent text (43/50); E15 -0.0113 / -0.0392. E6 keeps 65% / 71% of the graft's gain for 51% of its VRAM.
- 384K: peak 22,244 MiB after the 378K recall (`probe-e6-cyber-384k`), 986 less than B; recall 6/6 + 6/6, prefill
  3,983 tok/s, decode 268 tok/s at 378K; refusals 0 of 28.
- Quality eval 42/46 (A 41, C 43, B 43), no regression either way; output 827 tokens against 950 (A) and 962 (C).
- Decode A/B against C at depth 0: E6 264.3 against 257.9 tok/s overall (+2.5%; ab.py: C -2.1% [-4.8, +0.7],
  n.s.), code 307.9 against 294.4 (+4.6%; C -4.45% [-6.8, -2.0]), prose 220.7 against 221.4 (n.s.); draft acceptance
  0.634 against 0.593. (Corrected the same day: first written with the sign reversed.) B's A/B against C was +3.4%: a different session, so the two are not directly
  comparable.

Adopted as the default of every launcher (user choice: 384K context, and the game must run). At 384K on an idle
GPU E6 leaves 1,707 MiB at its peak, enough for the game plus a ~900 MiB Chrome; two games at once (the user's Chrome
and an agent's headless one) may not fit at the 378K peak. GPU time: KLD 4 runs 4 min, probe 3.5, quality 3, A/B 4,
game 2; about 17 min.
