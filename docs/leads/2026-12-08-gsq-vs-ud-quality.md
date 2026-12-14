# GSQ-RCO IQ3_XXS against Unsloth UD-IQ4_XS: is there a real quality difference? (lead, 2026-12-08)

Copied from the author's research notes ([index](../README.md)). Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Status: **open, step 1 done** (2026-12-11, Result 5: code and agent text against our own Q8_0 reference). Step 2 (task
test) not started. Outcome so far (2026-12-12, Result 6, user choice): ISTA's IQ3_S is the default again; graft a was
adopted for part of a night and then dropped for a formatting habit; it stays as profile `qwen4gsq-graft-384k`.

## Question

Is ISTA's GSQ-RCO IQ3_XXS (the live `qwen4gsq-384k` file, 15.5 GB) of lower quality than Unsloth's UD-IQ4_XS (20.5 GB),
or are the two the same within noise? Compare stock against stock: both files are on disk, with the same SHA-256 as the
Hub (`localmaxxing-v7r-20261208`).

## What the existing data shows (no answer)

- Quality eval, 46 requests: GSQ (with the refusal edit) 42/46 against UD 43/46; code 12/16 against 14/16. A paired
  test with 46 items resolves only about 16 points (80% power, 5% two-sided, about 15% discordant pairs).
- Code tasks, 8 × 6 seeds: GSQ stock 41/48. The same task set was never run on UD.
- PPL, 6K tokens per corpus: GSQ stock 8.274 prose / 2.423 code, UD *abliterated* 8.043 / 2.408. This is a hint only:
  small corpus, an edited file, and no reference.
- Pairwise KLD UD → GSQ (both abliterated): 0.170 prose / 0.130 code. That says they differ, not which one is closer
  to the real model.
- [ISTA's card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF): IQ3_XXS = 100.2% of BF16 over five
  benchmarks, IQ3_S 98.4%. ISTA calls that gap noise (about ±2 points). It was measured with the BF16 n-gram table, and
  it has no UD comparison. Unsloth's card publishes no benchmarks yet.

## Community findings (searched 2026-12-08: X, Reddit, Hugging Face discussions)

- Nobody has published a KLD of GSQ-RCO IQ3_XXS against BF16 for Qwen4. ISTA's card has none, and a request for one
  ([ISTA #23](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/discussions/23)) has no answer.
- UD-IQ4_XS against BF16, by corpus: 0.053 / 91.8% top-1 (Unsloth, 11 sets), 0.063 (MoScale, 7 sets, q4_0 KV,
  [unsloth #65](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/65)), 0.065 (TheActualStudy, Reddit),
  0.066 / 89.7% (ttindall, wikitext). UD-IQ3_XXS (17.2 GB, nearer GSQ's size) 0.076 to 0.081.
- **Shortcut for step 1:** ttindall publishes a BF16 base-logits file from `llama-perplexity --kl-divergence-base`
  (wikitext-2, 100 chunks of 512, 13 GB, SHA-256 `ca42cdb0…`): https://huggingface.co/datasets/ttindall/qwen4-35b-a3b-kld-study.
  Scoring both files against it needs no 38 GB Q8_0 download. It covers wikitext only, so add our own corpora later.
- Small task tests, all ties within noise: 32 private tasks GSQ IQ3_XXS 29/32 against UD-IQ4_XS 28/32 (llama.cpp) and
  29/32 (Strata) ([r/LocalLLM](https://www.reddit.com/r/LocalLLM/comments/1yf3y3p/qwen4_35ba3b_goes_brrr_on_rtx_3060/));
  20 GitHub issues with the Pi agent, UD-IQ4_XS 17/20 in 4.1 h against GSQ IQ3_XXS 16/20 in 5.3 h (secondhand, an X
  summary); HumanEval GSQ IQ3_XXS 151/164 against UD-Q4_K_M 146/164 ([ISTA #10](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/discussions/10)).
- Repeated anecdote: GSQ thinks longer or loops (ISTA #10 and #38, unsloth #74, a Reddit comment with "50% more
  thinking"). Others report no looping. Thinking length and loop rate belong in step 2 next to pass rate.
- ISTA calibrated the GSQ files with the BF16 n-gram table and advises against Q4 tables "under any circumstances"
  ([ISTA #14](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/discussions/14)). We run Unsloth's IQ4_NL
  table, and our Q8_0-table test ran on the UD file only. So the table arm matters for GSQ: raise it from low priority.
- History: Unsloth and ISTA dispute each other's numbers on earlier models (DeepSeek-V4.1, Qwen3.8). For Qwen4 neither
  has published a head-to-head yet.

## Result 1: KLD against BF16 on wikitext-2 (2026-12-08)

`reports/qwen4-gsq-ngram-q8-20261208`. ttindall's public BF16 base logits (wikitext-2, 100 chunks of 512), runtime v7r,
the live profile's reading settings (q8_0 K/V, q4_0 indexer keys, ub 512), IQ4_NL n-gram table on both files.

| File | Mean KLD | Median KLD | Same top token | PPL ratio |
|---|---|---|---|---|
| GSQ-RCO IQ3_XXS | 0.1529 | 0.0553 | 84.70% | 1.0180 |
| UD-IQ4_XS | 0.0671 | 0.0234 | 89.79% | 1.0058 |

- Paired per chunk: GSQ − UD +0.0857, 95% [+0.0808, +0.0908], GSQ worse in 100/100 chunks; top token −5.1 pp. The floor
  (GSQ, fusion off) moves KLD by −0.0001 [−0.0018, +0.0015]. So the gap is real on this text: GSQ sits 2.3× as far from
  BF16 as UD.
- UD's row matches ttindall's own (0.0659 / 89.72%), so the reference works with our runtime.
- ISTA's Q8_0 n-gram table does not close it: GSQ+Q8_0 0.1512, a change of −0.0016 [−0.0034, +0.0001], inside the noise
  (about 2% of the gap). Not adopted.
- Limits: prose only (wikitext-2), 51K tokens, a 512-token window. GSQ's calibration and ISTA's benchmarks are
  reasoning and code. KLD says how far the logits move, not how many tasks fail: the task tests above still tie.
- Next: step 1 on code and agent text needs our own reference logits (the Q8_0 main file below), then step 2. Step 2
  now has a reason to run.

## Result 2: UD 3-bit files at 384K (2026-12-08)

`reports/qwen4-ud-iq3-20261208`. Same reference and settings as Result 1.

| File | File 1 | Mean KLD | Same top token | Decode reasoning / code at 384K | Peak VRAM at 384K |
|---|---|---|---|---|---|
| GSQ-RCO IQ3_XXS | 15.5 GB | 0.153 | 84.7% | 303.7 / 330.5 | 19,726 MiB |
| UD-IQ3_XXS | 17.2 GB | 0.094 | 87.4% | 289.9 / 305.0 | 21,952 MiB |
| UD-IQ3_S | 18.3 GB | 0.079 | 88.4% | 280.3 / 310.3 | 22,906 MiB |
| UD-IQ4_XS | 20.5 GB | 0.067 | 89.8% | 192K only | 22,366 MiB at 192K |

- Both UD 3-bit files fit 384K and sit clearly closer to BF16 than GSQ (GSQ − UD-IQ3_XXS +0.059 [+0.054, +0.063]).
  They decode 5-8% slower. With the live profile's extras, UD-IQ3_S leaves under 1 GB of VRAM free.
- UD-IQ3_XXS was the daily model for a few hours on 2026-12-08 (profile `qwen4u3`: refusal set 0 of 28, recall 6/6 at
  379K, peak 22,094 MiB), then GSQ again (user choice: the gap is small in practice next to 2.2 GB of VRAM and 5-8%
  decode). `qwen4u3` stays as an option. Steps 1 and 2 would show whether the gap costs real task accuracy.
- Caveat: the UD 3-bit files score a perplexity below BF16 on wikitext (0.945, 0.951) with the same imatrix as
  UD-IQ4_XS (1.006), so wikitext may flatter them. Step 1 on code and agent text would settle it.

## Result 3: other files near GSQ's size (2026-12-10)

Same reference and settings, runtime v7u (`reports/qwen4-ora-20261210`, `reports/qwen4-ista-iq3s-20261210`); GSQ and
UD-IQ3_XXS rerun in the same session, bit-identical to Results 1 and 2.

| File | File 1 | Mean KLD | Median KLD | Same top token | PPL ratio |
|---|---|---|---|---|---|
| GSQ-RCO IQ3_XXS | 15.5 GB | 0.1529 | 0.0553 | 84.70% | 1.018 |
| Ora 3.5bpw | 15.5 GB | 0.1445 | 0.0579 | 84.79% | 0.971 |
| GSQ-RCO IQ3_S | 16.6 GB | 0.1219 | 0.0441 | 86.24% | 1.017 |
| UD-IQ3_XXS | 17.2 GB | 0.0941 | 0.0375 | 87.37% | 0.945 |

- ISTA IQ3_S − IQ3_XXS: −0.0310 [−0.0348, −0.0273], 97/100 chunks, top token +1.54 pp: about half the gap to
  UD-IQ3_XXS for about half its extra VRAM (est. +1,026 MiB at 384K). Speed and the real peak not run.
- Ora 3.5bpw − GSQ: −0.0083 [−0.0123, −0.0045], tail only, same top-token rate: not adopted.
- ISTA IQ3_S adopted 2026-12-10 (user choice) in `qwen4gsq` and `qwen4gsq-384k`: 384K peak 20,960 MiB, decode about
  -4% at depth 0 and -1.8% at 64K, refusals 0 of 28, quality eval 42/46 against 42/46
  (`reports/qwen4-ista-iq3s-20261210`, adoption section). Steps 1 and 2 below now apply to IQ3_S.

## Result 4: where the gap comes from, and grafts from UD-IQ3_XXS (2026-12-11)

`reports/qwen4-gsq-graft-20261211`. Same reference and settings, runtime v7v; live file, IQ3_S and UD-IQ3_XXS rerun
(equal to 12-10). Sizes are GPU weights: file 1 without `token_embd`, which ISTA ships as BF16 (1.02 GB, host RAM) and
UD as IQ4_NL (0.29 GB). So UD-IQ3_XXS holds 2.4 GB more on the GPU than the live file, not the 1.7 GB of file sizes.

- The live file puts ~36% of its expert weights below 3 bpw (layer 1 gate/up IQ1_M; IQ2 in layers 0-6, 8-12, 14, 17-18,
  22, 26, 28, 33, 35) and attention + delta-net at Q5_K / IQ4_XS / Q4_K (UD: Q6_K / Q8_0).
- Grafts (whole tensors copied from UD-IQ3_XXS, no requantization; arms in the report): attention + delta-net (b,
  +351 MiB) 0.1382; experts of the 10 IQ1/IQ2_XS/IQ2_XXS layers (a2, +826) 0.1307; of all 20 layers below 3 bpw (a,
  +1,408) 0.1154; a + b (c, +1,759) 0.1016; rule b on ISTA's IQ3_S (iq3s-b, +1,314 over live) 0.1105.
- Expert upgrades of any origin buy 0.024-0.029 KLD per GB (IQ3_S, a2, a, UD-IQ3_XXS): the gap is mostly bytes, and
  ISTA's low-bit early layers are not worse per byte than UD's. Attention + delta-net buy 0.038-0.040 per GB on both
  ISTA files: the one place where ISTA's allocation under-spends on this text.
- iq3s-b − IQ3_S −0.0114 [−0.0134, −0.0094] for 288 MiB; iq3s-b − a −0.0049 [−0.0082, −0.0017]; c − UD-IQ3_XXS
  +0.0075 [+0.0050, +0.0101] at 538 MiB less.
- Caveat: arms with UD's attention tensors read wikitext with a PPL below BF16 (0.965-0.973; expert-only arms 1.010), as
  the UD files do. Step 1 on code and agent text should come before adopting either candidate.
- Candidates went through step 1 and the adoption checks the same evening: Result 5.

## Result 5: step 1 on code and agent text, and adoption checks of the grafts (2026-12-11)

`reports/qwen4-gsq-graft-20261211` (README sections 2-3). Reference: Unsloth Q8_0 file 1 + the live IQ4_NL table, F16
K/V (wikitext mean KLD 0.0323 against ttindall's BF16). Code: 47 local files, 128×512. Agent: 5 sessions, 50×2048.

| File | 384K peak | Decode vs live | Code mean KLD | Agent median KLD | Wikitext (BF16 ref) |
|---|---|---|---|---|---|
| GSQ IQ3_XXS (live) | 20,254 MiB | | 0.0602 | 0.0145 | 0.1529 |
| GSQ IQ3_S | 20,960 (v7u) | about −3% | 0.0470 | 0.0110 | 0.1219 |
| a (UD experts in 20 layers) | 21,606 | −0.7% [−2.2, +0.9] | 0.0445 | 0.0107 | 0.1154 |
| iq3s-b | 21,578 | −4.7% vs IQ3_S | 0.0434 | 0.0108 | 0.1105 |
| c (a + UD attention / delta-net) | 21,962 | −5.2% (code −7.2%) | 0.0397 | 0.0098 | 0.1016 |
| UD-IQ3_XXS | ~22,400 | −5 to −8% (12-08) | 0.0366 | 0.0100 | 0.0941 |
| UD-IQ4_XS | 192K only | | 0.0255 | 0.0059 | 0.0671 |

- The ranking on wikitext holds on code and agent text. GSQ's gap is real there too, not a wikitext effect: live is 1.6x
  UD-IQ3_XXS's code KLD and 1.4x its agent median.
- c ties UD-IQ3_XXS on agent text (+0.0032 [−0.0012, +0.0088]) at 538 MiB less; on code UD is 0.0031 lower.
- The attention + delta-net step pays on wikitext only: on code it buys what expert bytes buy per GB, and it costs ~5%
  decode because those weights are read every token. a gets ~76% of c's KLD gain on code and agent at no decode cost.
- Refusals 0/28 and recall 6/6 at 378K on a, c and iq3s-b with the run-time edit. Quality: c 44/46, iq3s-b 42/46; a
  40/46 (2-seed flag on code-eval-expr; code ×6 seeds 42/48 against live 42/48).

## Result 6: graft a as the default, and why IQ3_S replaced it (2026-12-12)

`reports/qwen4-gsq-graft-20261211` (README, last section). a went into llamacpp-local as `qwen4gsq-graft-384k` (user
choice); `make smoke` then failed on its arithmetic probe at the probe's one fixed seed: `**4510**` plus a worked line.
Over 100 seeds the bare integer came back 80 times from a, 95 from IQ3_XXS, 88 from c and 100 from IQ3_S, UD-IQ3_XXS
and UD-IQ4_XS; six strict-format prompts × 30 seeds gave a 168/180, IQ3_XXS 178 and UD-IQ4_XS 180. All answers were
correct: the misses are correct numbers in bold, on "compute this expression" prompts only. a bolds more often than
either parent, so mixing quantizers can add a habit that neither file has, and mean KLD does not show it. IQ3_S has
nearly a's KLD on code and agent text (0.0470 / 0.0110 against 0.0445 / 0.0107) from an untouched file, for about
2.5% of decode, so the user chose it.

## Plan (cheapest decisive step first)

1. **KLD against a reference.** Download Unsloth `Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` (38.2 GB). It does not
   fit in 24 GB of VRAM, so put the overflow experts on the CPU (`--n-cpu-moe`). Use the same IQ4_NL n-gram table for
   the reference and both quants, so only file 1 differs. Run `llama-perplexity --kl-divergence-base` once on the
   reference, then once per quant (`tools/kld.sh` pattern). Corpora: bench prose, bench code, wikitext-2, and agent text
   (`tools/session-corpus.py`, private: it stays local). Use at least 50 chunks per corpus, not 12. Report mean, median
   and 99th-percentile KLD, same top token, and the paired per-chunk difference GSQ − UD with a bootstrap interval.
   Put a floor arm in the same run (the reference with `GGML_CUDA_DISABLE_FUSION=1`).
   - Traps (facts.md (author's notes, not copied here)): agent text has a high mean-KLD floor on Qwen4 (0.36-0.45, median 0.010), so judge
     it by the median and same top token. GSQ has a knife-edge token in prose chunk 3 (KLD 7 to 11), so do not judge a
     maximum or a small-chunk mean.
   - Stop here if the GSQ − UD interval sits inside the floor: no practical difference.
   - Estimate (not measured): about 20 GB of base logits for about 40K tokens (vocab 248,320) and about 1 hour of GPU.
2. **Paired task test, only if step 1 shows a clear gap.** Same items and seeds on both files, McNemar on the discordant
   pairs. Size: about 370 items for a 5-point gap, about 870 for 3 points (at 85-90% accuracy). LiveCodeBench v6 with
   [ISTA's eval commands](https://github.com/IST-DASLab/GSQ-RCO-eval) fits, and code is where the existing data hints at
   a gap. Thinking at xhigh, as in real use: several hours per file.
3. **Long context.** Compare at 192K, the largest context UD fits: depth KLD (`corpus-depth-v1.txt`, with a
   `same@base` arm) and a recall set harder than the 6-needle probe that both pass 6/6.

Fourth arm, n-gram table: done for Q8_0 (Result 1, no change beyond noise). The BF16 table (41 GB) was skipped; Q8_0
is 0.5% off BF16 per Unsloth, so a BF16 table is unlikely to do more.
