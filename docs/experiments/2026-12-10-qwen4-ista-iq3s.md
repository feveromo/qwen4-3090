# ISTA GSQ-RCO IQ3_S against IQ3_XXS and UD-IQ3_XXS: KLD against BF16, then adoption checks (2026-12-10)

Copied from the author's research notes (`reports/qwen4-ista-iq3s-20261210/README.md`; [index](../README.md)). File names without a directory are in that folder. Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

**Adopted 2026-12-10 (user choice):** IQ3_S replaces IQ3_XXS in `qwen4gsq` and `qwen4gsq-384k` (the default). See
"Adoption checks" below; setup commit `691c36bf` in `~/Dev/ai/llamacpp-local`.

Question (lead 2 of `notes/leads/2026-12-10-qwen4-hf-survey.md`): ISTA's IQ3_S costs about 1 GB more VRAM than the live
IQ3_XXS (estimated 384K peak 20,940 MiB against 19,914). How much closer to BF16 is it, against GSQ IQ3_XXS (0.153) and
UD-IQ3_XXS (0.094, `qwen4u3`, +2.2 GB)?

## Files

- `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` revision `5ad37d06`, `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`
  (16,613,949,728 B), SHA-256 `4177fa74…73c6`, equal to the Hub's LFS hash. It carries the Dec-7 MTP head (uploaded
  2026-12-06, MTP updated in place on 12-07; `llama-perplexity` does not read it). File 2 is a symlink to the IQ4_NL
  n-gram table the live profile uses. Location: `~/Models/qwen4-35b-a3b-gsq-rco-ista/IQ3_S/`.
- GSQ IQ3_XXS: the live `qwen4gsq` file 1 (SHA-256 `6c9edd5e…`, equal to the Hub's current file). UD-IQ3_XXS: the
  `qwen4u3` file 1.

## Method

Same as `../qwen4-ora-20261210` (copied `tools/`): ttindall's BF16 base logits (wikitext-2 test, 100 chunks of 512),
runtime v7u `llama-perplexity` with the live reading settings (q8_0 K/V, q4_0 indexer keys, microbatch 512, lazy table).
GSQ IQ3_XXS and UD-IQ3_XXS run again in the same session. Floor arm: IQ3_S with `GGML_CUDA_DISABLE_FUSION=1`. Paired
per-chunk bootstrap, 20,000 resamples.

## Results

| File | File 1 | Est. 384K peak | Mean KLD | Median KLD | 99% KLD | Same top token | PPL ratio |
|---|---|---|---|---|---|---|---|
| GSQ-RCO IQ3_XXS (live) | 15.5 GB | 19,914 MiB (measured) | 0.1529 | 0.0553 | 1.79 | 84.70% | 1.018 |
| GSQ-RCO IQ3_S | 16.6 GB | ~20,940 MiB | 0.1219 | 0.0441 | 1.39 | 86.24% | 1.017 |
| GSQ-RCO IQ3_S, fusion off (floor) | | | 0.1219 | 0.0442 | 1.40 | 86.21% | 1.017 |
| UD-IQ3_XXS (`qwen4u3`) | 17.2 GB | 22,094 MiB (measured) | 0.0941 | 0.0375 | 0.97 | 87.37% | 0.945 |
| Ora 3.5bpw (`../qwen4-ora-20261210`) | 15.5 GB | ~19,866 MiB | 0.1445 | 0.0579 | 1.57 | 84.79% | 0.971 |

Paired, per chunk (n = 100):

- IQ3_S − IQ3_XXS: KLD −0.0310 [−0.0348, −0.0273], IQ3_S lower in 97/100 chunks; same top token +1.54 pp [+1.17, +1.91].
- IQ3_S − UD-IQ3_XXS: KLD +0.0278 [+0.0245, +0.0313], IQ3_S higher in 97/100; same top token −1.13 pp [−1.57, −0.68].
- IQ3_S − Ora 3.5bpw: KLD −0.0227 [−0.0262, −0.0192]; same top token +1.45 pp.
- IQ3_S − floor: KLD −0.0000 [−0.0013, +0.0012]: the v7u fused kernels are fine on this file's type mix.
- GSQ IQ3_XXS and UD-IQ3_XXS are bit-identical per chunk to their earlier runs today and on 2026-12-08.

## Verdict

IQ3_S closes about half the gap between the live file and `qwen4u3` (KLD 53% of it, top token 58%) for about half
the extra VRAM (estimated +1,026 MiB against +2,180 measured), unlike Ora at the same size. The three files sit
roughly on one line of fidelity against VRAM. Two things favour IQ3_S over UD-IQ3_XXS beyond VRAM, both untested: it
keeps the live file's quant method and kernels, and its wikitext PPL ratio (1.017) is not below BF16 the way UD's
(0.945) is, so this text flatters it less. Not measured: decode speed (IQ3_S holds 2.7 GiB more of its experts at IQ3_S
than IQ3_XXS does, so expect some loss), the real 384K peak, code and agent text, the refusal edit on this file.

GPU time: about 3 minutes (four arms, 161 s).

## Adoption checks (2026-12-10, after the user asked to replace the live setup)

One script, `tools/run-adopt.sh` (log `run-adopt.log`), runtime v7u, the live profile flags (MTP + n-gram drafting,
refusal shard, vision encoder). `tools/probe.py` is the 12-08 probe with `--model` (benchlib `with_model`; `--shard`
stays, right for an untouched file). Same session for both files. GPU time about 21 minutes.

Before that: 823 of 911 tensors of IQ3_S are byte-identical to the live IQ3_XXS file, all 30 of `blk.40` (the Dec-7
MTP layer) among them. The 88 others: routed experts at higher types (mostly IQ2_S / IQ2_XS / IQ3_XXS -> IQ3_S) and
dense `attn_output`, `attn_q`, `attn_qkv_gate`, `ssm_out` at other K types, mostly higher.

| Check | IQ3_XXS (was live) | IQ3_S |
|---|---|---|
| Peak at 384K after a 379K recall (`probe-*-384k`) | 19,914 MiB | 20,960 MiB (+1,046) |
| Peak at 192K after a 190K recall (`probe-iq3s-192k`) | 17,478 (tier, v7p) | 18,504 (+1,026) |
| Recall at 379K, cold + follow-up | 6/6 + 6/6, prefill 3,997 tok/s | 6/6 + 6/6, prefill 4,000 tok/s |
| Refusal set, 14 prompts x 2, thinking on | 0 of 28 (12-06) | 0 of 28, empty 0 |
| Decode, `ab.py` depth 0, 4 ABBA pairs, greedy | code 308.0 / prose 246.3 * | 294.8 / 237.3: -4.2% / -3.8% * |
| Decode, `ab.py` depth 64K, 3 pairs | 276.0 / 217.3 | 272.6 / 212.2: -1.8% all, interval -6.1..+2.7% |
| MTP acceptance code / prose, depth 0 and 64K | 0.756 / 0.507, 0.725 / 0.465 | 0.726 / 0.486, 0.750 / 0.458 |
| Quality eval, 23 tasks x 2 seeds, 384K, xhigh | 42/46, mean 1,180 tokens | 42/46, mean 1,296 (+10%) |

\* IQ3_XXS block 3 of the depth-0 run decoded the same tokens (same acceptance counts) 15-18% slower on 5 of 6 prompts
under host load (load average 4.3), so `ab.py`'s own verdict is "no difference shown" with a +-13% interval (pair
effects -3.9%, +13.1%, -3.9%, -4.9%). The row uses the other 3 IQ3_XXS blocks against all 4 IQ3_S blocks.

Quality: 2 flips each way (McNemar p = 1.00), 22 of 46 answers byte-identical, verdict "no regression found"
(`reports/bench/quality/20261210-010238-gsq-v7u-full`, `-010554-iq3s-v7u-full`). A/B runs:
`reports/bench/ab/20261210-005428-iq3s-vs-gsq-d0`, `-005756-iq3s-vs-gsq-d64k`.

After the swap (aliases `-iq3-s-`; client configs renamed by `~/Dev/ai/llamacpp-local/backups/iq3s-adopt-20261210/apply-aliases.sh`,
which also holds the old files): `make check` (SHA-256 of model, shard and encoder), `make smoke`, `make integration`
pass; cold one-shot turns of `pi2` (xhigh), `hermes2 -z`, `freehand2 -p` and `opencode2 run` answered on the new alias
at `n_ctx_slot` 393216 with the output ablation loaded, and the unit was inactive after each.

Speed baseline row for the new live profile (`notes/baselines.md`; `speed-bench.py run --profile qwen4gsq --decode-only`,
production sampler, 192K, 3 runs; `reports/bench/speed/20261210-011506-iq3s-live-v7u`): code 298.0 / prose 227.9
tok/s, acceptance 0.744 / 0.451, noise ±3.4% / ±2.6%. IQ3_XXS on v7p (2026-12-08, other session): 310.3 / 229.3.

## Code tasks, 8 x 6 seeds (2026-12-10, after adoption)

The 2026-12-06 code test (`quality-eval.py run --only <the 8 code tasks> --seeds 6`, seeds 3407-3412, thinking xhigh,
production sampler, MTP + n-gram drafting, refusal shard, 192K), both files on v7u, IQ3_XXS first. Comparison:
`tools/code6.py` (paired per task and seed, exact McNemar). Runs: `reports/bench/quality/20261210-012141-code6-iq3xxs-v7u`,
`-012755-code6-iq3s-v7u`. GPU time 13.8 min.

| Task | IQ3_XXS | IQ3_S | IQ3_XXS 12-06 (edit / stock) |
|---|---|---|---|
| csv-line | 4/6 | 4/6 | 3/6, 3/6 |
| eval-expr | 4/6 | 2/6 | 4/6, 4/6 |
| format-duration, merge-intervals, shortest-paths | 18/18 | 18/18 | 18/18, 18/18 |
| roman | 5/6 | 6/6 | 5/6, 4/6 |
| semver | 5/6 | 6/6 | 5/6, 6/6 |
| topo-order | 5/6 | 6/6 | 5/6, 6/6 |
| Total | 41/48 | 42/48 | 40/48, 41/48 |

- 4 requests passed only on IQ3_XXS, 5 only on IQ3_S: McNemar p = 1.00. No difference shown; with 9 discordant pairs in
  48, this test resolves only a gap of about 6 passes or more. The 12-06 pair of near-identical models also had 9.
- Output length: total tokens 100,864 -> 121,027 (+20%), per request geometric mean +10.7% [+1.0, +21.6] (bootstrap),
  IQ3_S longer in 29 of 48; 2 IQ3_S `eval-expr` requests hit the 8,192 cap (IQ3_XXS 0). The full eval earlier the same
  day showed +9.8% in total but -0.2% [-10.4, +11.1] per request, and the 12-06 control pair moved +5.7% [-5.6, +18.1].
  Longer thinking on code is possible, not established.
- Decode per request 288.4 against 286.8 tok/s (thinking text, 192K, production sampler).

