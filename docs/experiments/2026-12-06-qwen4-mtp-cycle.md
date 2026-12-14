# Experiment: the Qwen4 MTP cycle, runtime v7j (2026-12-06)

Copied from the author's research notes ([index](../README.md)). Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Raw data, tools, briefs and patches are in `reports/qwen4-v7j-20261206/`; paths below without a directory (`profile/`, `tools/`, `m2/`, `batch*.log`, worker folders `wf/` to `wq/`) are relative to it. The worker worktrees are removed (branches `v7j*` remain in `~/Dev/ai/llama.cpp`); `tools/batch4.sh` ran on the `-qwen4j-m2` tree, which is now the `-qwen4j` tree at the same commit.

Question: Strata posts 298 tok/s on a 3090 with the same weights; our `qwen4u-mtp` posts 227 to 231. Its drafts are
not better (66% acceptance against our 68%, 2.27 tokens per target pass against 2.36). Its draft-and-verify cycle is
shorter: 7.5 ms against our 10.4 ms. Where does our cycle go, and how much of it comes back when the v7i fusions (written
for one column) cover verify windows of 2 to 8 columns?

Trees: base = production v7i `5eda95945`; work in `~/Documents/Archives/llama.cpp-builds/v7j`, branch
`v7j` (tag `v7j`). Tools in `tools/`, GPU seconds in `gpu-ledger.tsv`.

## Profile of one cycle on v7i (`profile/v7i-mtp`, `profile/host-v7i-cg`)

Greedy essay prompt, depth 0, `qwen4u-mtp` as shipped (n-max 2, so the verify pass has 3 columns in 135 of 137 passes).

| segment | what | kernels | GPU busy us | share of the cycle |
|---|---|---|---|---|
| trunk | verify pass of the main model, 3 columns | 1,878 | 8,588 | 78% |
| draft | fused draft graph, 2 steps | 148 | 560 | 5% |
| hidden | MTP head over the 3 verified columns | 73 | 279 | 2.5% |
| host | GPU idle between segments | | about 500 (perf), 1,600 under nsys | 5% |

- Cycle 11.2 ms under nsys and 10.2 ms without: nsys adds about 0.45 us to each of the 2,100 kernels and slows the
  host side, so its gaps are overstated. `tools/hostprof.py` + `tools/perftree.py` (perf with call graphs, through
  sudo) give the host side without nsys: 8,493 us waiting for the trunk pass, 240 us of trunk launch work before the
  GPU starts (PLE prefetch 72, CUDA launch 59, CPU get_rows 35, copies 28), 110 us for the hidden pass launch, about
  120 us for the draft launch, 211 us of sampling (overlaps the hidden pass).
- A one-column pass (no drafter, `qwen4-v7i-20261205/profile/v7i-m2`) is 1,365 kernels and 6,039 us. The two extra
  columns cost 2,550 us and 513 kernels: 1,300 us per column against about 6.4 ms for a plain token.
- Where the extra 2,550 us sits (3 columns against 1, us per pass):
  | part | 1 column | 3 columns | why |
  |---|---|---|---|
  | routed MoE products | 809 | 1,703 | 24 expert reads instead of 8, each (token, slot) pair read on its own |
  | hyper-connection chain (down, silu, up, pre) | 788 | 1,154 | `hc_up_pre_kernel` is one column only |
  | delta-net conv chain | 64 | about 610 | rollback slots (n_rs_seq 2): gather, `concat_non_cont` 10.6 us, slot order, set_rows, conv; the v7i fusion needs n_rs_seq 0 |
  | delta-net recurrence | 125 | 308 | 3 state updates and 3 slot writes |
  | shared expert | 490 | 676 | 7 kernels against 5 |
  | delta-net in-projection | 647 | 780 | few-column kernel + its quantize |
- **Expert sharing** (`patches/debug-router-overlap.diff`, 16,000 router calls, prose + code): the 3 columns of a
  verify pass pick 16.3 distinct experts of 24; neighbours share 3.5 of 8. The MoE kernels read every pair on its own.
- Baseline without nsys (`tools/runreq.py`, greedy, 512 tokens, two runs): prose 181.2 / 180.4 tok/s (552 drafted,
  234 accepted, 278 passes), code 245.9 / 245.3 (401 / 310, 202 passes).

## Work packages (briefs in `briefs/`)

| worker | scope |
|---|---|
| F | hyper-connection read chain at 2 to 8 columns |
| G | delta-net block with rollback slots (conv chain, beta/alpha, recurrence) |
| H | MoE at 2 to 8 columns: each distinct expert read once, shared expert |
| I | draft-side segments and host gaps (hidden pass queued behind the trunk, launch work, draft-step kernels) |

## Round 1 results (merged as tag `v7j`, `ae7c55352`)

Four workers in parallel, each in its own worktree; the parent merged `wg`, `wf`, `wi`, `wh` into `v7j`.
Every change has an off switch (`=0`), default on.

| worker | change | switch | effect (3-column cycle, depth 0) |
|---|---|---|---|
| G | delta-net conv rollback slots written as one copy per slot, so the v7i fused conv kernel takes the chain | `LLAMA_RS_SLOT_CPY` | conv chain about 19 -> 2.4 us per layer |
| G | delta-net gates (add, softplus, mul, sigmoid) in one launch at 2 to 8 columns | `GGML_CUDA_GDN_GATES_EW` | trunk -522 us with the line above |
| F | hyper-connection up + pre at 2 to 8 columns (`hc_up_pre_multi_kernel`) | `GGML_CUDA_HC_FUSE_UP_MULTI` | 8.5 -> 5.9 us per read |
| F | hc_down at 2 to 4 columns on the few-row mat-vec path; q8 cache for multi-column `mul_mat_id` inputs | `GGML_CUDA_MMVQ_FEW_ROWS`, `GGML_CUDA_Q8_SKIP_MMQ_FEW` | trunk -329 us with the line above |
| I | MTP hidden pass queued behind the trunk on the GPU (no host round trip) | `LLAMA_MTP_HIDDEN_QUEUE` | +1.5% tok/s |
| I | q4_0 -> F16 row gather in one kernel (draft K/V at depth) | `LLAMA_QSA_F16_ROWS_Q4` | -175 us per cycle at 32K |
| H | shared expert gate: dot + sigmoid + mul + add in one kernel at 2 to 3 columns | `GGML_CUDA_SHEXP_GATE` | 4.2 -> 2.2 us per layer |

Dropped, with numbers: a grouped MoE kernel that reads each distinct expert once (7 to 17% slower: L2 already serves
shared experts, the kernel is latency-bound and occupancy fell from 68% to 43%; `wh/dropped-moe-grouped.diff`), q8
quantize inside the MoE gate kernel, PLE prefetch once per page (inside the noise then), two launch-path changes of
worker I. Not done: draft-step kernels, sampling (round 2).

Cycle segments, v7i -> v7j-m1 (`tools/mtpseg.py`, under nsys):

| | v7i d0 | v7j-m1 d0 | v7i 32K | v7j-m1 32K |
|---|---|---|---|---|
| cycle us | 11,201 | 9,745 | 11,918 | 10,322 |
| trunk kernels / busy us | 1,878 / 8,591 | 1,340 / 7,704 | 1,907 / 9,166 | 1,370 / 8,228 |
| draft kernels / busy us | 149 / 562 | 149 / 572 | 157 / 652 | 153 / 591 |
| hidden kernels / busy us | 73 / 279 | 73 / 287 | 76 / 419 | 74 / 333 |
| host gaps us (before hidden, draft, trunk) | 380, 363, 840 | 0, 490, 520 | 438, 346, 732 | 0, 528, 494 |

Speed without nsys (`tools/runreq.py`, greedy, 512 tokens, `ab/`; same texts and draft counts in every row at depth 0):

| build | prose tok/s | code tok/s | prose at 32K | code at 32K |
|---|---|---|---|---|
| v7i | 176 to 179 | 241 to 244 | 163 to 175 | 212 to 219 |
| v7j-m1 | 201 to 202 | 273 | 198 to 200 | 243 to 246 |
| v7j-m1, all switches off | 179 | 243 | 173.5 | 214.5 |
| v7j-m1, `LLAMA_QSA_F16_ROWS_Q4=0` | | | 187.3 | 239.8 |

Checks on the merged build:

- `test-backend-ops`, touched ops, 0 failures: QWEN4EXP_FUSION 42/42, QWEN35_GDN_BLOCK 51/51, SSM_CONV 75/75,
  GDN_GATES_EW 6/6, GATED_DELTA_NET 96/96, MUL_MAT 3499/3499, MUL_MAT_ID 1146/1146, QSA_DECODE_CHAIN 17/17,
  GET_ROWS 228/228 (`ab/tbo-*.out`). Full run still to do on the final build.
- KLD against v7i (`tools/batch2.sh`, `batch3.sh`, `batch3b.sh`; `llama-perplexity` gets the rollback slots through
  the test hook `LLAMA_TEST_N_RS_SEQ`, commit `78a7fbb6a`; n_ubatch must exceed the slot count, so `-b N -ub 512`):
  | columns | v7j against v7i | same-run floor (v7i against v7i without fusion) |
  |---|---|---|
  | 1 | 0.000000 / 0.000000 (prose / code) | |
  | 2 | 0.000000 / 0.000000 | 0.0214 / 0.0129 |
  | 3 (1 slot) | 0.000000 / 0.000000, also with all switches off | 0.0209 / 0.0131 |
  | 4 (2 slots) | 0.000000 / 0.000000, also with all switches off | 0.0241 / 0.0144 |
  | 5, 8 (2 slots) | 0.000000 / 0.000000 | 0.0202 / 0.0151 |
  | 512 (2 slots), switches on against off in one binary | 0.000000 / 0.000000 | |
  | 512, 2 slots against no slots | 0.0224 / 0.0148: the slots change the graph (v7i's MTP server has them too) | |
  | 4 at 16K depth | 0.0156 (0.0153 with the switches off) | v7i against itself, two runs: 0.0159 |
  Same top token 100% wherever the KLD is 0. So v7j-m1 gives v7i's logits at 1 to 8 columns; at depth the gather path
  is not repeatable from run to run on v7i either (known: QSA top-k near-ties).
- Draft policy on v7j-m1 (`sweep/`, greedy, prose / code tok/s): n-max 2 (default) 196.9 / 269.7; n2 adaptive
  196.8 / 267.6; n2 p-min 0.3 191.4 / 262.9; n3 175.3 / 243.5; n3 adaptive 194.3 / 249.3; n4 138.7 / 205.8;
  n4 adaptive 194.3 / 251.6; n3 and n4 with p-min 0.3 to 0.7: 154 to 166 / 213 to 231. Cheaper columns do not make
  longer drafts pay: n-max 2 stays. A varying column count also costs a graph realloc (329 us) per change.
- `--backend-sampling` on v7j-m1 (`bsamp/`, two pairs): greedy prose 196.0, 196.3 -> 196.4, 197.2; code 266.9, 267.5
  -> 270.2, 271.5; temperature 1 prose 184.7, 188.2 -> 188.0, 187.6; code 266.0, 269.7 -> 272.1, 271.9. Same texts.
  About +1% on code, nothing on prose: not adopted (again).

## Round 2: the host gaps (`briefs/01-round2.md`)

`tools/hostprof.py --seq` (bpftrace uprobes on the server's phases) + `tools/hostseq.py` give the host timeline of a
cycle without nsys (`profile/seq-v7j-detail`). Of a 9.2 ms cycle the GPU idles about 650 us in two gaps:

| gap | GPU idle | host work in it |
|---|---|---|
| trunk done -> draft launched | about 430 us | sampler clone 42 (copies 3 MB), sampling 236 (3 MB candidate array + partial sort per column), draft graph rebuilt (42) and reallocated (125) every cycle, input copies 56 |
| draft tokens -> trunk launched | 213 us (460 with cold PLE pages) | PLE prefetch 27, PLE gather as a CPU-backend split 44, input copies and syncs 58, 41 before set_inputs, 27 in the server |

The MTP context alternates between two graphs (hidden pass, draft) in one reuse slot and one scheduler, so both are
rebuilt and reallocated every cycle. The PLE table (11.5 GB, mmap, 16 random rows per token) costs 2 to 3% when its
pages are not in the page cache (195.9 against 200.4 tok/s, same build).

| worker | scope |
|---|---|
| L | small kernels of the 3-column trunk pass and of the draft step (`briefs/L-round2-kernels.md`) |
| M | host launch path: MTP context graphs reused, draft launch, trunk launch (`briefs/M-host-launch.md`) |
| N | sampling: top-k straight from the logits, light sampler clone (`briefs/N-sampling.md`) |
| Q | small kernels of a QSA layer: about 30 launches and 60 us per layer, 10 layers + the MTP head layer (`briefs/Q-qsa-launches.md`); branched from L |

## Round 2 results (tag `v7j`, `690602883`)

| worker | change | switch | effect |
|---|---|---|---|
| L | draft step tail (argmax, token map, softmax share, concats) in one kernel | `GGML_CUDA_MTP_DRAFT_PICK` | draft 572 -> 543 us |
| L | shared expert built first at 2 to 8 rows; routed experts' weighted sum inside the shared-expert gate kernel | `LLAMA_MOE_SHEXP_FIRST`, `GGML_CUDA_MOE_SUM_SHEXP` | trunk -77 us |
| L | delta-net output norm + gate + q8_1 in one kernel at 2 to 8 tokens | `GGML_CUDA_GDN_NORM_GATE` | trunk -42 us |
| Q | QSA row chains in one kernel each (pooled key 9 -> 1, raw key 3 -> 1, q 3 -> 1, k 4 -> 1, v 2 -> 1, indexer query 3 -> 1), 1 to 8 tokens | `GGML_CUDA_QSA_POOL_KEY`, `GGML_CUDA_QSA_QK_POST`, `GGML_CUDA_QSA_IDX_Q` | 25 launches / 38 us -> 6 / 15 us per layer; one column too (+3% on `qwen4u`) |
| M | fused MTP draft graph on its own scheduler: no rebuild or realloc per cycle | `LLAMA_MTP_DRAFT_SCHED` | `process_ubatch[dft]` 272 -> 64 us |
| M | async input copies are not waited for at launch (an event, waited for before the host writes inputs again); zero-byte inputs are skipped | `LLAMA_SCHED_DEFER_HOST_READS`, `GGML_SCHED_SKIP_EMPTY_INPUTS` | trunk launch gap 216 -> 183 us |
| M | PLE rows gathered in a CPU split right before the PLE layer (layer 1), so the gather and its page faults run while the GPU computes layer 0; readahead on a worker thread | `LLAMA_QWEN4EXP_PLE_LATE`, `LLAMA_QWEN4EXP_PLE_PREFETCH_ASYNC` | trunk launch gap 183 -> 92 us, also with cold PLE pages |
| N | top-k straight from the logits (AVX2 scan; old path on NaN or a tie in the top k+1) | `LLAMA_SAMPLER_TOPK_FAST` | `sample_accept` 236 -> 63 us, same tokens |
| N | the speculative state save clones the sampler without its 3 MB candidate array | `LLAMA_SAMPLER_CLONE_LIGHT` | clone 42 -> 2 us |

Dropped, with reasons: QSA output fwht + gate in one kernel (0.3 us per layer), argsort + top-k mask in one kernel and
the draft step's indexer on the rows kernel (not done), draft input copies (19 x 1.5 us), the 41 us before
`set_inputs` and the server batch build (not done), AVX-512 scan (1 us).

**A latent v7i bug, found by the depth check of the merge** (`m2/db-*`, commit `690602883`): the m2 server died with
"illegal memory access" at 7K tokens of a 32K prefill. Bisect by switch: only with `LLAMA_QWEN4EXP_PLE_LATE` and
`LLAMA_MOE_SHEXP_FIRST` both on; each worker's own depth run passed. `compute-sanitizer` (through the new
`runreq.py --wrap`) named `lightning_indexer_kernel_tile` reading cache rows at cell numbers near 2^31. Cause: v7i's
in-place indexer read (`LLAMA_QSA_INPLACE_IDX`) skips the get_rows of the pooled keys and reads its row indices when the
indexer runs, a few nodes later. In the last QSA layer of a graph that get_rows is the last reader of the indices, so
the allocator may give their memory to a node in between. Which node gets it depends on the layout, and the two
switches changed the layout. Fix: an allocation dependency (indices stay until the indexer) and a check in the matcher.
`test-backend-ops` cannot see this class of bug: it gives every tensor its own memory. Production v7i has the same
latent bug; no layout that triggers it was seen there (recall at 190K and the gates passed).

Cycle segments (`tools/mtpseg.py`, under nsys, `profile/v7j-m2`):

| | v7i d0 | m1 d0 | final d0 | v7i 32K | m1 32K | final 32K |
|---|---|---|---|---|---|---|
| cycle us | 11,201 | 9,745 | 8,664 | 11,918 | 10,322 | 9,342 |
| trunk kernels / busy us | 1,878 / 8,591 | 1,340 / 7,704 | 1,075 / 7,204 | 1,907 / 9,166 | 1,370 / 8,228 | 1,105 / 7,758 |
| draft kernels / busy us | 149 / 562 | 149 / 572 | 105 / 515 | 157 / 652 | 153 / 591 | 109 / 534 |
| hidden kernels / busy us | 73 / 279 | 73 / 287 | 57 / 273 | 76 / 419 | 74 / 333 | 60 / 324 |
| host gaps us (before draft, before trunk) | 363, 840 | 490, 520 | 83, 461 | 346, 732 | 528, 494 | 110, 512 |

Host timeline without nsys (`profile/seq-m2`, `tools/hostseq.py`; m1 in brackets): cycle 8,479 us (9,208);
trunk done -> draft launch 182 us (596); draft tokens -> trunk launch 93 us mean, 62 median (213); sampling 63 (236);
sampler clone 2 (42); draft `process_ubatch` 64 (272); hidden-pass `ctx_decode` 65 (208). The GPU now idles about
100 to 150 us per cycle; the trunk pass is 87% of the cycle.

Speed without nsys (`tools/runreq.py`, 512 tokens, `m2/`; same texts and draft counts in every row of a column):

| build | greedy prose | greedy code | temp 1 prose | temp 1 code | `qwen4u`, no drafter |
|---|---|---|---|---|---|
| v7i | 176 to 179 | 242 to 244 | 163 to 168 | 238 to 240 | 154 to 156 |
| final | 219 to 220 | 298 to 300 | 204.5 | 295.7 | 164 |
| final, round-2 switches off | 201 to 202 | 272 to 274 | | | |
| final, all switches off | 179 | 241 to 244 | 167 | 240.5 | |

At depth 32,000 (after the fix; texts differ from run to run on every build): v7i 168 to 181 / 215; final 206 to
210 / 267 to 280.

Checks on the final code:

- `test-backend-ops`, all ops: 24,112 / 24,112 before the fix commit (`m2/tbo-full.out`); 24,111 / 24,112 after it
  (`m2/tbo-full-fix.out`). The one miss is `SET_ROWS(f32 -> iq4_nl, ne=[256,11,1,7])`, error 8.74e-7 against a limit
  of 8.30e-7, an op this work does not touch: the test draws its data from `std::random_device`, and 3 reruns of the
  SET_ROWS cases pass 191 / 191 on both the final build and v7i (`m2/tbo-setrows-*.out`).
  Of the touched ops, `QWEN4EXP_FUSION(mode=0,n_t=1)` missed once in the first run (`DSV4_HC_POST` 5.98e-4 against
  5e-4): the known flaky case, same on v7g and v7i (`notes/facts.md`).
  `test-sampling-topk`: passes (10,000 temperature-1 and 2,000 greedy draws, 0 fallbacks).
- KLD against v7i (`batch4-b.log`, `batch4-d.log`): 0.000000 at 1, 2, 3, 4, 8 and 512 columns (with rollback slots
  where the batch allows), same top token 100%; 0.000000 at 512 columns and 16K depth; 4 columns at 16K depth 0.0162
  against 0.0161 for v7i against itself.
- Stock `qwen4` against v7i (`batch5-b.log`): 0.000000 at 1, 8 and 512 columns. The 99.935% same-top figure of the
  1-column prose row is v7i against itself too (`v7j-null-qwen4-ub1-self`).

## Pre-adoption checks (`tools/batch5.sh`, logs `batch5-{a,b,c}.log`)

Speed bench (`tools/speed-bench.py run --decode-only`, 3 runs, n-gram off), v7i -> final, tok/s:

| profile, sampler | code | prose | acceptance code / prose | peak MiB |
|---|---|---|---|---|
| `qwen4u-mtp`, temperature 1 | 232.9 -> 284.1, 285.5 (+22.3%) | 178.7 -> 216.6, 218.5 (+21.7%) | 0.710 / 0.421, unchanged | 23,060 -> 23,044 |
| `qwen4u-mtp`, greedy | 238.6 -> 295.0 (+23.6%) | 191.9 -> 235.4 (+22.7%) | 0.750 / 0.493, unchanged | 23,060 -> 23,046 |
| `qwen4u`, greedy, no drafter | 156.0 -> 163.7 (+4.9%) | 156.1 -> 163.7 (+4.9%) | | 21,972 -> 21,964 |

The first v7i temperature-1 run of the batch read 220.3 / 173.6 with cold PLE pages; the row above is the rerun between
two runs of the final build. Noise ±1.1 to ±1.7% on the final build.

- Recall at 190K (`probe/`): `qwen4u` 6/6 cold + 6/6 follow-up, decode 141.6 tok/s (v7i 136.4), peak 21,970;
  `qwen4u-mtp` 6/6 + 6/6, decode 223.6 / 236.7 tok/s (v7i 191), acceptance 0.70 / 0.80, peak 23,074 (v7i 23,050),
  cache reuse 189,589 tokens.
- Tier peaks: `qwen4u-mtp` 196608:23074 (after the recall), 131072:21982, 65536:20920 (v7i: 23060, 22002, 20934);
  `qwen4u` 131072:20988, 65536:20014 (profile: 21004, 20024). Only the MTP 192K tier needs a higher number.
- Quality gates (20 tasks, 1 seed, against the v7i baseline run): `qwen4u-mtp` 19/20 -> 19/20, `qwen4u` 20/20 -> 20/20,
  identical answers 20/20 in both, "no regression found".
- LocalMaxxing method (stock Unsloth UD-IQ4_XS, 192K, greedy, thinking off, 512 tokens, fresh nonce, warm-up + median
  of 3; `lmx/mtp/runs.json`; posted the same day): reasoning-v1 226.77 -> 279.94, code-v1 231.37 -> 292.09, peak 23,072 MiB.
  Strata's posted runs: 298.2 / 296.5.

## Where the cycle stands

| | v7i | final | Strata (its numbers) |
|---|---|---|---|
| one-column token, ms | 6.41 | 6.11 | 5.5 |
| 3-column cycle, ms | 10.4 | 8.5 | 7.5 |
| draft + verify overhead per cycle, ms | 4.0 | 2.4 | 2.0 |

What is left in the 8.5 ms: the trunk pass 7.2 ms (1,075 kernels; routed experts, hyper-connection products and the
delta-net in-projection read weights and are near their floor), draft 0.52 ms, hidden pass 0.27 ms (overlaps the
logits copy), host 0.1 to 0.15 ms of idle GPU. The gap to Strata is now mostly the one-column pass itself.

State: the final code is `690602883` on tag `v7j` (tag `v7j`; 18 commits over v7i, saved in
`patches/v7j/`), built in `~/Documents/Archives/llama.cpp-builds/v7j`. Adopted as the runtime of every profile on
2026-12-06 after the user approved: `SERVER` in `~/Dev/ai/llamacpp-local/profiles/*.sh` and `WorkingDirectory` in `llamacpp-local.service` point at
the `-qwen4j` tree, the `qwen4u-mtp` 192K tier is 23074; `make check`, `make runtime`, `make smoke` and `make integration`
pass (`adopt-checks.log`). The other model families were not rechecked on v7j (only Qwen4 is in use); the scheduler and
sampler changes apply to them too. Rollback: `~/Dev/ai/llamacpp-local/backups/v7j-adopt-20261206/`. The two LocalMaxxing runs are posted
(`reports/localmaxxing-v7j-20261206/`). GPU time of the whole phase: 146 min (workers 38, parent 108).
