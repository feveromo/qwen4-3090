# GSQ-RCO IQ3_XXS with tensors grafted from UD-IQ3_XXS: where the KLD gap comes from (2026-12-11)

Copied from the author's research notes (`reports/qwen4-gsq-graft-20261211/README.md`; [index](../README.md)). File names without a directory are in that folder. Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Question (user, after the LookAtMyQuant tweet): why is the live file's KLD against BF16 so high (0.153 against
UD-IQ3_XXS 0.094), and how can it be lowered within the 384K VRAM budget?

## Where the bytes go (GGUF headers: `tools/types.py`, `tools/layers.py`)

GPU weights = file 1 without `token_embd` (BF16 1.02 GB in ISTA's files, kept in host RAM; IQ4_NL 0.29 GB in UD's).

| | GSQ IQ3_XXS (live) | GSQ IQ3_S | UD-IQ3_XXS |
|---|---|---|---|
| GPU weights | 14.51 GB | 15.59 GB | 16.92 GB |
| Routed experts | 12.55 GB, 3.04 bpw | 13.57 GB, 3.29 bpw | 14.63 GB, 3.54 bpw |
| Expert weights below 3 bpw | ~36% (layer 1 gate/up IQ1_M; IQ2 in 0-6, 8-12, 14, 17-18, 22, 26, 28, 33, 35) | ~11% | 0 |
| Attention + delta-net | 0.88 GB (Q5_K / IQ4_XS / Q4_K / Q6_K) | 0.95 GB | 1.23 GB (Q6_K / Q8_0) |

ISTA's own allocation list (`~/Models/qwen4-35b-a3b-gsq-rco-ista/IQ3_XXS/tensor-allocation/`) agrees: target 3.25 bpw
over all tensors except embedding, table and MTP.

## Arms

All built by `tools/build.sh` / `tools/graft.py` (byte copies, no requantization) from the live file 1 (SHA-256
`6c9edd5e…`) and UD-IQ3_XXS file 1 (`baf836c6…`), into `~/Models/qwen4-35b-a3b-gsq-graft/<arm>/`; file 2 = the live
IQ4_NL table (symlink). Metadata is the base's. `tools/verify.py`: arm c checked tensor by tensor (771 base, 140 donor),
the others on all changed tensors plus 40 random ones.

- **b**: attention and delta-net tensors (`attn_*`, `ssm_*`, layers 0-39) from UD where UD's type has more bpw (80
  tensors: mostly Q5_K / IQ4_XS / Q4_K → Q8_0 / Q6_K).
- **a2**: whole-layer expert graft (gate, up, down) for layers with an IQ1_M / IQ2_XS / IQ2_XXS tensor (10 layers).
- **a**: the same for every layer with a tensor below 3 bpw (20 layers; layers 26 and 28 get UD's IQ4_XS / Q4_K).
- **c**: a + b.
- **iq3s-b**: arm b's rule on ISTA's IQ3_S file (71 tensors).

## Results

ttindall's BF16 base logits (wikitext-2 test, 100 chunks of 512), runtime v7v `llama-perplexity`, live reading settings
(q8_0 K/V, q4_0 indexer keys, microbatch 512, lazy table): `tools/kld-ref.sh`. Logs in `kld/`. Baselines rerun in the
same session; GSQ, IQ3_S and UD-IQ3_XXS are equal to their 2026-12-10 values on v7u.

| File | GPU weights | vs live | Mean KLD | Median | 99% | Same top | PPL ratio | KLD drop per GB |
|---|---|---|---|---|---|---|---|---|
| GSQ IQ3_XXS (live) | 14.51 GB | | 0.1529 | 0.0553 | 1.79 | 84.70% | 1.018 | |
| b | 14.88 GB | +351 MiB | 0.1382 | 0.0526 | 1.59 | 85.15% | 0.973 | 0.040 |
| a2 | 15.38 GB | +826 MiB | 0.1307 | 0.0474 | 1.53 | 85.69% | 1.010 | 0.026 |
| GSQ IQ3_S | 15.59 GB | +1,026 MiB | 0.1219 | 0.0441 | 1.39 | 86.24% | 1.017 | 0.029 |
| iq3s-b | 15.89 GB | +1,314 MiB | 0.1105 | 0.0417 | 1.24 | 86.37% | 0.971 | 0.031 (0.038 over IQ3_S) |
| a | 15.99 GB | +1,408 MiB | 0.1154 | 0.0421 | 1.30 | 86.45% | 1.011 | 0.025 |
| c | 16.35 GB | +1,759 MiB | 0.1016 | 0.0389 | 1.10 | 86.98% | 0.965 | 0.028 |
| c, fusion off (floor) | | | 0.1016 | 0.0391 | 1.13 | 86.95% | 0.966 | |
| UD-IQ3_XXS | 16.92 GB | +2,297 MiB | 0.0941 | 0.0375 | 0.97 | 87.37% | 0.945 | 0.024 |

Paired per chunk (`tools/paired.py`, 20,000 bootstrap resamples, n = 100):

- b − live −0.0147 [−0.0172, −0.0123], 97/100; a2 − live −0.0222 [−0.0255, −0.0189]; a − live −0.0374 [−0.0417,
  −0.0331]; c − live −0.0513 [−0.0556, −0.0470], 100/100.
- a2 − IQ3_S +0.0088 [+0.0056, +0.0121]; a − IQ3_S −0.0064 [−0.0095, −0.0034] for 382 MiB more.
- iq3s-b − IQ3_S −0.0114 [−0.0134, −0.0094], 90/100, for 288 MiB; iq3s-b − a −0.0049 [−0.0082, −0.0017] at 94 MiB less.
- c − UD-IQ3_XXS +0.0075 [+0.0050, +0.0101] at 538 MiB less; c − floor +0.0001 [−0.0010, +0.0011].

## Reading

- The gap is mostly bytes. Expert upgrades of any origin (ISTA's IQ3_S, UD's layers in a2 and a, UD's whole file) buy
  0.024-0.029 KLD per GB: one line of fidelity against VRAM. ISTA's low-bit early layers are not a mistake per byte:
  UD's expert tensors in the same layers buy no more than ISTA's own IQ3_S allocation.
- The exception is attention and delta-net: ISTA keeps them at Q5_K / IQ4_XS / Q4_K, and Q8_0 / Q6_K there buys
  0.038-0.040 per GB, about 1.4x the expert rate, on both ISTA files.
- Caveat: every arm with UD's attention and delta-net tensors reads wikitext with a PPL below BF16 (0.965-0.973), as the
  UD files do; the expert-only arms do not (1.010-1.011). Wikitext may flatter these tensors. Code and agent text
  (below) say it did: on code the attention gain per GB falls to the expert rate.

## Code and agent text against our own Q8_0 reference (same evening)

Reference: Unsloth `Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` (revision `3260a77d`, SHA-256 `6c05843b…` = Hub),
file 2 = the live IQ4_NL table, F16 K/V and indexer keys, experts of layers 0-20 in RAM (`tools/q8-ref.sh`). Against
ttindall's BF16 logits on wikitext it scores mean KLD 0.0323, median 0.0108, top 92.66%, PPL ratio 1.000 (ttindall's
UD-Q8_K_XL with a BF16 table: 0.0212); the table difference is part of that and cancels here, since every arm uses it.
Corpora (local, out of git, `~/.local/state/llm-lab/corpus/`): code = `code-20261211-99f65695.txt` (`tools/code-corpus.py`:
47 whole files of the user's repos plus whisper.cpp / stable-diffusion.cpp kernels; Python, TypeScript, Rust, JS,
C++/CUDA, shell, GDScript), 128 chunks of 512; agent = `agent-20261211-71460443-slices60x7600.txt` (5 pi2/omp2 sessions of
12-10/11, 60 evenly spaced slices, `tools/agent-slices.py`), 50 chunks of 2048, special tokens parsed. Base logits in
`~/.local/state/llm-lab/kld-ref/qwen4-35b-a3b-q8_0-unsloth/` (16 + 25 GB). Arms scored with the live reading settings
(`tools/kld-q8.sh`, logs in `kld-q8/`). q8-self = the Q8_0 itself with the live reading settings: the floor of
K/V and indexer quantization and batch shape.

| File | Code mean | Code median | Code top | Agent mean | Agent median | Agent top |
|---|---|---|---|---|---|---|
| GSQ IQ3_XXS (live) | 0.0602 | 0.00324 | 93.51% | 0.2030 | 0.01447 | 89.31% |
| GSQ IQ3_S | 0.0470 | 0.00249 | 94.10% | 0.1742 | 0.01103 | 90.03% |
| a | 0.0445 | 0.00236 | 94.45% | 0.1530 | 0.01070 | 90.22% |
| iq3s-b | 0.0434 | 0.00243 | 94.41% | 0.1621 | 0.01078 | 90.23% |
| c | 0.0397 | 0.00220 | 94.60% | 0.1369 | 0.00977 | 90.64% |
| c, fusion off | 0.0396 | 0.00218 | 94.66% | 0.1345 | 0.00991 | 90.78% |
| UD-IQ3_XXS | 0.0366 | 0.00229 | 94.64% | 0.1401 | 0.01001 | 90.59% |
| UD-IQ4_XS | 0.0255 | 0.00135 | 95.58% | 0.1123 | 0.00595 | 92.15% |
| q8-self (floor) | 0.0091 | 0.00048 | 97.35% | 0.0772 | 0.00241 | 94.44% |

Paired per chunk (code n = 128, agent n = 50):

- Code: IQ3_S − live −0.0133 [−0.0151, −0.0115]; a − live −0.0157 [−0.0180, −0.0136]; iq3s-b − live −0.0168; c − live
  −0.0205 [−0.0232, −0.0181], 128/128; UD-IQ3_XXS − c −0.0031 [−0.0049, −0.0016]; iq3s-b − IQ3_S −0.0035 [−0.0045,
  −0.0027]; a − IQ3_S −0.0025 [−0.0039, −0.0011]; c − floor +0.0001.
- Agent: IQ3_S − live −0.0288 [−0.0390, −0.0200]; a − live −0.0500 [−0.0764, −0.0295]; iq3s-b − live −0.0408; c − live
  −0.0661 [−0.0989, −0.0403], 50/50; UD-IQ3_XXS − c +0.0032 [−0.0012, +0.0088] (a tie at 538 MiB less); iq3s-b − IQ3_S
  −0.0120 [−0.0238, −0.0030]; a − IQ3_S −0.0212 [−0.0400, −0.0081]; c − floor −0.0024 [−0.0066, +0.0014].
- The order holds on all three corpora: live > IQ3_S > a ≈ iq3s-b > c ≈ UD-IQ3_XXS > UD-IQ4_XS. The attention + delta-net
  step (iq3s-b over IQ3_S) buys 0.012 KLD per GB on code, the same as expert bytes (IQ3_S 0.012, c 0.011), so its
  wikitext advantage was mostly that text.

## Adoption checks (runtime v7v, profile flags of the base file: MTP + n-gram drafting, refusal shard, images)

Probes (`tools/probe.py`, one server at 393216: smoke, refusal set × 2 with the run-time edit, cold recall at 378K):

| File | 384K peak (server) | Refusals | Recall 378K | Quality eval, 2 seeds |
|---|---|---|---|---|
| live (12-11 baseline) | 20,254 MiB | 0 / 28 | 6/6 | 42/46 |
| a | 21,606 MiB | 0 / 28 | 6/6 + follow-up 6/6 | stopped as WORSE at 22/25 (see below) |
| iq3s-b | 21,578 MiB | 0 / 28 | 6/6 | 42/46 (IQ3_S baseline 41/46), no regression |
| c | 21,962 MiB | 0 / 28 | 6/6 | 44/46 (live 42/46), no regression, output −12% |

Arm a's 2-seed eval stopped early on "a task that always passed now always fails" (`code-eval-expr`,
`code-format-duration`). As `notes/facts.md` advises for that flag at 2 seeds, the code category ran again at 6 seeds
on both files (`run-code6.log`): live 42/48, a 42/48 (code-eval-expr 5/6 against 3/6, code-format-duration 6/6 against
5/6). The full 2-seed eval without early stop (`run-quality-a.log`): 40/46 against live 42/46, McNemar p = 0.69, the
tool's verdict WORSE again from code-eval-expr alone; mean output −19%. Read as no regression shown, with
code-eval-expr the one task to watch.

Decode, `tools/ab.py` (greedy, ABBA, fresh server per block, the profile's flags), in `../bench/ab/20261211-22*`:

| B against A | Depth | Code | Prose | All |
|---|---|---|---|---|
| c vs live | 0 | −7.2% [−11.9, −2.3] | −3.1% [−19.5, +16.7] | −5.2% [−15.6, +6.5] |
| c vs live | 64K | +0.4% [−21.3, +28.1] | −6.8% [−11.5, −1.7] | −3.3% [−16.3, +11.9] |
| iq3s-b vs IQ3_S | 0 | −3.9% [−5.2, −2.7] | −5.4% [−6.9, −3.9] | −4.7% [−6.0, −3.4] |
| iq3s-b vs IQ3_S | 64K | −3.6% [−11.9, +5.4] | −1.5% [−10.1, +7.9] | −2.6% [−8.1, +3.3] |
| a vs live | 0 | −0.8% [−1.8, +0.3] | −0.6% [−2.7, +1.5] | −0.7% [−2.2, +0.9] |

- Attention and delta-net weights are read in full for every token; routed experts only 8 of 256 per layer. So the
  351 MiB of rule b cost about 4-5% of decode, while the 1,408 MiB of expert layers in arm a cost nothing measurable.
  Per byte of VRAM the expert upgrade is the cheap one in speed, and on code and agent text it buys as much KLD.

## After adoption: `make smoke` and a formatting habit of arm a (same night)

Arm a became `qwen4gsq-graft-384k` in llamacpp-local (user choice). `make check` passed on all three profiles. `make
smoke` failed on its arithmetic probe ("Return only the integer result of (123 * 37) - 41."): a answered
`**4510**` plus a worked line. `make integration` failed once (no `write` call) and then passed 4 of 4. The smoke
uses one fixed seed (3407, temperature 1), so its repeats are the same sample: a fails it every time, live
IQ3_XXS passes it every time (`smoke-trials/smoke-*`). Probes over many seeds (`tools/seed-probe.py`,
`tools/seed-probe-ref.py`, `tools/format-probe.py`; thinking on at xhigh, temperature 1, no drafting, 8K context,
refusal shard, each file served with `qwen4gsq-xxs-384k`'s flags):

| File | Arithmetic probe, 100 seeds: bare integer | Median tokens | 6 strict-format prompts × 30 seeds: exact |
|---|---|---|---|
| UD-IQ4_XS | 100 | 36 | 180 / 180 |
| UD-IQ3_XXS | 100 | 36 | |
| GSQ IQ3_S | 100 | 36 | |
| GSQ IQ3_XXS (live) | 95 | 36 | 178 / 180 |
| c | 88 | 38 | |
| a | 80 | 94 | 168 / 180 |

- Every miss is the right number in bold, sometimes with a worked line. They fall only on the two "compute this
  expression" prompts (a: arithmetic 22/30, `2**10 + 3**5` 26/30; the other four 30/30). Through the router with
  drafting, the arithmetic probe gave a 77/100 and live 95/100 (Fisher p = 0.0004).
- a bolds more often than either parent (ISTA 5%, Unsloth 0%) and thinks longer on this prompt (median 94 tokens
  against 36). On this class of prompt, mixing two quantizers produced a habit that neither file has. KLD, an average
  over all tokens, does not show it. All answers were correct.
- The Q8_0 reference could not be probed: llama-server v7v with `--n-cpu-moe 21` decodes it to garbage (mixed-language
  fragments and runs of zeros, `smoke-trials/q8-look`), though `llama-perplexity` scores the same file and flags at
  0.032 against BF16. A bug in one-token decode with CPU-resident experts; no profile uses that path. Not chased.

Outcome (user choice, 2026-12-12): ISTA's IQ3_S (`qwen4gsq-384k`) is the default of every launcher again. It has nearly
a's KLD from an untouched file, it does not bold, and it decodes about 2.5% slower than a. `qwen4gsq-graft-384k` stays as
a non-default profile. On the IQ3_S default, `make check`, `make smoke` and `make integration` pass.

GPU time: 287 s (8 arms) + 41 s (iq3s-b) on wikitext; Q8_0 reference 6 min; code/agent arms 22 min; probes and quality
evals about 20 min; speed 22 min; after adoption (smoke trials, seed and format probes, the broken Q8_0 server runs,
final checks) about 38 min. `llamacpp-local.service` was inactive before the runs and was left so.
