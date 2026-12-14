# 2026-12-08 Hyper-connection kernels: same output, 15% less time

Copied from the author's research notes ([index](../README.md)). Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Lead 1 of [the lab-tooling write-up](2026-12-08-lab-tooling.md#leads-now-decode-kernel-time-at-128k-4045-ms-per-128-tokens).
Runtime v7r (tag `v7r` = `efacba457`, live since 2026-12-08). Model `qwen4gsq`, RTX 3090.

## What the two kernels do

Qwen4 keeps 4 copies ("streams") of the hidden state. Around every attention and expert block, two fused kernels mix them:

- `hc_up_pre_multi_kernel`: a small product (256 -> 4 x 2048, Q8_0 weights, 2.2 MB per call), a sigmoid gate, the
  mix of the 4 streams, and the q8_1 input of the next product. One call per block and pass; a pass is 3 tokens with
  MTP drafting.
- `dsv4_hc_post_norm_f32`: adds the block output back into the 4 streams, then an RMS norm. 50 of the 80 calls per
  pass also remove 2 "ablation" directions (the uncensoring of this model). An earlier note said this model has no
  ablation tensors. That was wrong.

## Result

Decode at depth 0, 256 tokens, nsys (`speed-bench.py profile`), average per call:

| Kernel | v7q | v7r | Calls per 256 tokens |
|---|---|---|---|
| `hc_up_pre_multi_kernel`, 3 tokens | 7.17 us | 6.03 us | 7,920 |
| post + norm, with ablation | 4.19 us | 3.69 us | 5,200 |
| post + norm, without | 2.59 us | 2.22 us | 3,095 |
| sum of these kernels | 87.1 ms | 74.4 ms | |

That is 12.7 ms of 792 ms GPU time, 1.6% of decode at depth 0. At 128K the same per-call cuts would save about 6 ms of
404.5 ms per 128 tokens (estimate; not measured). The 5-token case of the up kernel went from 27 us to 7.9 us. It is
rare with MTP (3 tokens) but runs with n-gram drafts.

The output is the same bit for bit: same products, same sums in the same order. Greedy text with MTP drafting is identical
to v7q on 6 prompts, with the same draft counts. So no KLD run was needed.

## What was wrong, and how it showed

1. **The sum across lanes was compiled badly.** Each warp sums 32 partial products per value with a "reduce-scatter"
   (pairs of lanes swap halves of their values and add). It was a runtime loop with C++ `a ? b : c` selects. At 5 to 8
   tokens nvcc kept the values in local memory (slow, off-chip), and at 2 to 4 tokens it made slow code. Fix: a PTX
   `selp` and compile-time steps. This was most of the gain (7.17 -> 6.27 us).
2. **Too many tiny loads.** Each lane read its weights as 20 two-byte loads. The load queue filled (`lg_throttle`,
   two thirds of the stall samples). Now each row is two aligned 8-byte loads.
3. **The compiler put work in the wrong place.** ptxas placed the code that joins the loaded weight bytes right after
   the loads. So every warp waited for its weights from memory before it even loaded the activations: two memory trips
   in series instead of in parallel. The fix keeps the raw words in registers and joins them after the barrier
   (6.26 -> 6.03 us with point 2).
4. **Post kernel:** the loop over columns waited for its loads 2 to 4 times. Now every thread loads its 8 columns
   (and the ablation directions) at once and keeps them in registers for the writes.

The "underfilled GPU" idea from the lead (64 blocks on 82 SMs) was not the cause. The q8_1 output is made per 32
columns, so 64 groups is the natural split. Finer blocks do not cut the work of the busiest SM.

## What did not work

A version that copies the weights to shared memory with `cp.async` was 6.69 us in decode. That is faster than v7q, but
slower than fixes 1-3 in the original kernel. It was removed.

## Method notes

- `test-backend-ops perf -o QWEN4EXP_FUSION` now has the decode shapes (mode 9, 1-4 tokens). A loop of `test` runs
  under `nsys` gives stable per-kernel times. Its caches are warm, so it hid the load problems. Judge in the real model.
- `ncu --set full` plus `--page source --csv --print-source sass` gives stall samples per instruction. Split them at
  each `BAR.SYNC` to see which phase of the kernel waits.
- If a kernel's time scales with the SM clock (ncu runs at 1.37 GHz, decode at about 1.8 GHz), the SM side is the
  limit, not DRAM.
- The total GPU time of one `profile` run moves by about 2% between runs (clocks). Compare per-kernel averages.

## Open

- The Q6_K branch of the same kernel (other models) still has the old reduce-scatter. It is probably slow in the same
  way, but it was not measured.
- Next floor: about 4.5 us for the up kernel (2.2 MB from DRAM plus one round trip). Reaching it needs a different lane
  mapping, which changes the summation order, so it needs a KLD check.
- Not run: `ab.py` (its MDE at depth 0 is 1.4%, about the size of this change), and a 128K profile.
