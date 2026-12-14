# Qwen4-35B-A3B on one RTX 3090: 314 tok/s, 384K context, 1.5x stock llama.cpp's decode speed

This is how I run Qwen4-35B-A3B every day: uncensored, with image input and up to 384K tokens of context, on a single
24 GB RTX 3090 that also runs my desktop. It decodes code at about 314 tokens per second and prose at about 230.
Everything here was measured on 2026-12-13.

It's built from four pieces:

- **A patched llama.cpp.** One patch on top of upstream `418fe97b5` adds Qwen4 kernels, sparse attention for long
  prompts, faster speculative decoding and a few server fixes ([`patches/`](patches/)).
- **A slightly upgraded model file.** ISTA-DASLab's 3-bit GSQ-RCO `IQ3_S` quant keeps a few layers' experts at only 1-2
  bits. I swap those six layers for the 4-bit versions from Unsloth's `UD-IQ4_XS`. It costs 1 GB and brings the model
  noticeably closer to full precision. [`scripts/graft.py`](scripts/graft.py) builds the file from the two Hugging Face
  downloads and checks the result byte for byte.
- **An uncensoring edit applied at run time.** sergiogmn's Cyber LoRA, turned into a tiny 0.9 MB file the server
  applies inside its own kernels ([`shards/`](shards/)). Leave it out and you get the stock model.
- **A launcher.** [`qwen4-server`](qwen4-server) starts the server with the settings I measured and picks the largest
  context that fits in your free VRAM.

## Compared with stock llama.cpp

I ran upstream llama.cpp (master `0f8f3d7b9`, same day, same build options) on the same model file and the same card.
It got the same settings, minus the few flags it doesn't have. It also ran without the uncensoring edit and the vision
encoder, which makes the comparison slightly easier for it, not harder.

| | this recipe | stock llama.cpp |
|---|---:|---:|
| Largest context that fits | **384K** | 256K (384K runs out of memory) |
| Decode speed, code / prose | **313.5 / 230.5 tok/s** | 207.5 / 154.7 tok/s |
| Reading an 8K prompt | **~5,200 tok/s** | ~4,800 tok/s |
| Reading 8K more, 128K into the context | **4,148 tok/s** | 3,475 tok/s |
| Decode 138K into the context, code / prose | **248 / 185 tok/s** | 155 / 121 tok/s |
| Decode 250-266K into the context, code / prose | **248 / 179 tok/s** | 144 / 104 tok/s |
| Reading a 378K-token prompt from scratch | **95 s (4,008 tok/s)** | doesn't fit |
| Peak VRAM | 22,236 MiB at 384K | 22,406 MiB at 256K |

Decode also holds up better as the context fills. On code, stock llama.cpp drops from 186 to 144 tok/s between 10K and
250K, while this build goes from 249-276 to 248:

| How full the context is | empty | 128K | 256K | 360K |
|---|---:|---:|---:|---:|
| Reading 8K more | 4,499-4,731 tok/s | 4,148 | 3,699 | 3,491 |
| Decode, code / prose | 249-276 / 199-203 tok/s | 248 / 185 | 248 / 179 | 228 / 174 |

(The depth runs are short, 2 x 256 tokens per point, so they wobble by about 10%. The headline speeds above are 3 runs
of 6 prompts x 768 tokens.)

**Memory.** My card has 24,095 MiB free with the desktop running, so 384K leaves about 1.8 GB spare. That's enough
for a browser game alongside it. Smaller contexts peak at 19,708 MiB (192K), 18,910 (128K) and 18,128 (64K). Reading an
image takes about 0.6 GB more for a second or two.

**Long context works.** I hid 6 codes in a 378K-token prompt. The model found all 6 on a cold read, and all 6 again on a
follow-up, which came back in half a second because the prompt was cached.

## How good is it at 3 bits?

Two checks.

**Divergence from the full model.** KLD measures how far a quantized model's predictions drift from the original.
Lower is better. I compared against Unsloth's `Q8_0`, the most precise version that fits this machine, on two of my own
text sets: code, and real coding-agent sessions.

| | code | agent sessions |
|---|---:|---:|
| ISTA `IQ3_S`, as downloaded | 0.0470 | 0.1742 |
| ISTA `IQ3_S` + the uncensoring edit | 0.0551 | 0.1919 |
| **This recipe** (upgraded layers + the edit) | **0.0477** | **0.164** |

Uncensoring nudges the model away from the original, and the six upgraded layers pull it back. The finished recipe is
about as close to `Q8_0` as the untouched download on code, and closer on agent sessions.

**A task eval.** 23 tasks, each run twice (code that has to pass tests, reasoning, pulling facts out of a 12K-token
table, following an output format), with thinking on. The recipe passed **45 of 46**: code 15/16, everything else
perfect. The one miss was an expression parser whose code threw an error on the second try. For comparison, ISTA's
plain `IQ3_S` with an older uncensoring edit scored 42/46. A 46-question eval can't tell 42 from 45 apart reliably, so
read this as "no damage" rather than "better". Raw results are in [`results/2026-12-13/quality/`](results/2026-12-13/quality/).

## In daily use

This is from my own request log over three days of coding-agent work (pi, omp, hermes, freehand): 1,847 requests, with
thinking on and drafting enabled. Only counts and timings were kept, no text
([`results/2026-12-13/real-use/`](results/2026-12-13/real-use/)).

| Prompt length | 0-8K | 8-32K | 32-64K | 64-128K | 128-192K | 192K+ |
|---|---:|---:|---:|---:|---:|---:|
| Requests | 761 | 287 | 176 | 248 | 249 | 126 |
| Decode speed (tok/s) | 255 | 272 | 273 | 256 | 243 | 245 |
| Tokens per step (drafting gain) | 2.38 | 2.53 | 2.62 | 2.66 | 3.13 | 2.82 |

Real sessions decode at 243-273 tok/s whether the prompt is 2K or 200K. The server spent 85% of its time generating and
only 15% reading prompts, since long sessions mostly reuse the cache instead of being read again.

## LocalMaxxing

For the [LocalMaxxing](https://www.localmaxxing.com) board I ran its standard prompts on ISTA's stock `IQ3_S` file. The
board can only match files that are on Hugging Face, so the grafted file and the edit weren't used here. At 384K: **296.1
tok/s** on reasoning-v1 and **325.6 tok/s** on code-v1, peak 20.6 GB (greedy, thinking off, 512 tokens, median of 3).
Both runs are posted and verified on the board: [reasoning-v1](https://www.localmaxxing.com/runs/cmxmqzknp000cl6010it2jl8r),
[code-v1](https://www.localmaxxing.com/runs/cmxmqzp4i000fl601tg01op99).
Raw runs are in [`results/2026-12-13/localmaxxing/`](results/2026-12-13/localmaxxing/).

## Setup

What I ran it on:

- RTX 3090 (24 GB, stock 350 W limit), also driving the desktop
- Ryzen 7 9800X3D, 32 GB RAM. The RAM holds the 8 GB prompt cache and the 11.5 GB n-gram table.
- Ubuntu 26.04.1, kernel 7.0.0-48, NVIDIA driver 620.73.04, CUDA 13.1.115, GCC 15.2.0

### 1. Build the patched llama.cpp

```bash
RECIPE=$HOME/Dev/qwen4-3090
LLAMA=$HOME/Dev/llama.cpp-qwen4-3090

git clone https://github.com/feveromo/qwen4-3090.git "$RECIPE"
git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA"
cd "$LLAMA"
git checkout 418fe97b5f01b11eeb89f30d8a0459433edbf1d2
sha256sum "$RECIPE/patches/runtime-qwen4-3090-20261213.patch"   # a636a3ebb77da5783a88b13bc75776fe10c07523591108b2fa9d51a81fab2933
git apply "$RECIPE/patches/runtime-qwen4-3090-20261213.patch"

cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=86-real \
  -DGGML_CUDA=ON -DGGML_NATIVE=ON -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  '-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3' \
  -DGGML_CUDA_COMPRESSION_MODE=size -DGGML_CUDA_NCCL=OFF \
  -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON -DGGML_BACKEND_DL=OFF \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_UI=OFF

cmake --build build-cuda --target llama-server --parallel 12
```

Applied to that commit, the patch gives exactly the source tree I measured (git tree `19cb2bd7`). The kernels were tuned
on an RTX 3090 (sm_86); other cards weren't tested and need their own `CMAKE_CUDA_ARCHITECTURES`.

### 2. Get the model files

| File | Where | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6` |
| `UD-IQ4_XS/...-00001-of-00002.gguf` | `unsloth/Qwen4-35B-A3B-GGUF` | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` |
| `UD-IQ4_XS/...-00002-of-00002.gguf` (n-gram table) | `unsloth/Qwen4-35B-A3B-GGUF` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `mmproj-BF16.gguf` (optional, for images) | `unsloth/Qwen4-35B-A3B-GGUF` | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

Then build the upgraded model file. It takes about half a minute on an NVMe drive:

```bash
cd "$RECIPE"
MODELS=$HOME/Models/qwen4-35b-a3b
LLAMA=$LLAMA python3 scripts/graft.py \
  Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  $MODELS/Qwen4-35B-A3B-GSQ-graft-iq3s-e6-00001-of-00002.gguf
# the second file (the n-gram table) goes next to it under the matching name
ln -s /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf $MODELS/Qwen4-35B-A3B-GSQ-graft-iq3s-e6-00002-of-00002.gguf
```

The script checks its inputs and its output. You should end up with SHA-256
`0004f4778ab19d7a32b80a716f7dcdb736993c0da88e65e674890a6bb7314669`. If an older `UD-IQ4_XS` download gives a different
hash, that's fine: Unsloth re-uploaded the file on 2026-12-07, the script accepts both versions, and the tensors it
copies are identical in them. [`scripts/verify_graft.py`](scripts/verify_graft.py) proves the output tensor by tensor either way.

### 3. Run it

Put the model files and `mmproj-BF16.gguf` in one folder, then:

```bash
LLAMA=$HOME/Dev/llama.cpp-qwen4-3090 MODELS=$HOME/Models/qwen4-35b-a3b ./qwen4-server
```

It serves an OpenAI-compatible API on `127.0.0.1:8080` and picks the context from free VRAM: 384K on an idle card,
less if something else is using the GPU. A few switches:

- `CTX=196608` fixes the context size.
- `SHARD=` (empty) turns the uncensoring edit off.
- `MMPROJ=` (empty) turns image input off.
- `NGRAM=` (empty) turns n-gram drafting off.

To run it as a systemd user service, see [`qwen4-server.service.example`](qwen4-server.service.example).

### Why these settings

| Setting | Why |
|---|---|
| `--ubatch-size 2048 --batch-size 2048` | Bigger prompt chunks. With the sparse attention below, prompts read 1.6x to 2.7x faster than at 512. |
| `--cache-type-k q8_0 --cache-type-v q8_0` | 8-bit KV cache. 4-bit measurably hurt quality. |
| `--cache-type-k-idx q4_0` | The attention index cache at 4 bits saves 480 MiB at 384K with no measurable quality cost. |
| `--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2` | Qwen4's built-in MTP head drafts 2 tokens ahead. N-gram drafting takes over when the model is copying text. |
| `--spec-draft-sampling probabilistic` | Drafts are sampled and verified properly at temperature 1, so more of them get accepted. |
| `--spec-draft-vocab ... --spec-draft-vocab-n 16384` | The drafter only considers the 16K most common tokens, which makes drafting about 8% faster. |
| `--cache-ram 8192` | Keeps up to 8 GB of old prompts in RAM, so switching back to an earlier long chat doesn't re-read it. |
| `--mmproj-offload-compute` | Images are processed on the GPU without holding VRAM between images. |
| `--n-predict 98304` | Hard cap per reply. The runtime also stops replies that get stuck repeating themselves. |
| `--lazy-mode on` | Keeps the 11.5 GB n-gram table in system RAM instead of VRAM. |

## Rerun the benchmarks

The scripts in [`bench/`](bench/) only need Python and a running server. Start the server the way I measured it,
without n-gram drafting (it would just copy answers from earlier runs) and without the prompt cache:

```bash
NGRAM= CACHE_RAM=0 CTX=393216 ./qwen4-server &
python3 bench/speed.py      # decode speed and 8K prompt reads, peak VRAM
python3 bench/depth.py      # speed as the context fills up (about 3 minutes)
python3 bench/recall.py http://127.0.0.1:8080 379000 recall.json   # the 378K hidden-codes test
```

Run each one twice, or once after the model has been loaded before. On a fresh boot the model file isn't in the page
cache yet, and my first 8K read came out at 2,320 tok/s instead of 4,897. All raw output behind this README is in
[`results/2026-12-13/`](results/2026-12-13/), and its README explains the files.

## How I checked things

- **Speed:** fixed prompt sets, 3 runs each, the things being compared run back to back in one session on an idle GPU.
  Smaller changes were A/B tested in alternating order with a confidence interval.
- **Correctness:** kernel changes had to give identical output, or KLD against the previous build no higher than a
  noise floor measured in the same run. The drafting changes were checked token for token, including 8,000 recomputed
  verify steps.
- **Model files:** KLD against `Q8_0` on code and agent sessions, the 46-request task eval, and a 28-prompt refusal set
  (0 refusals).
- **Long context:** the hidden-codes test at 378K, cold and from the cache, with peak VRAM.

## What the patch changes

The patch is 158 commits on top of upstream llama.cpp. Each one is listed with its author in
[`patches/COMMITS.md`](patches/COMMITS.md), and [`docs/experiments/`](docs/experiments/) has a write-up for each step.
The highlights:

**Long context.** Qwen4 only attends to 512 chunks of the context per token, but stock kernels still walk the whole
cache and mask out the rest. The patch copies out just the chunks that were picked before running attention, and lets
long prompts use a sparse attention kernel. That's the main reason decode and prompt reading hold up deep into the
context. Several memory savings (a 4-bit attention index, smaller rollback state for drafting, fewer temporary buffers) are
what let 384K fit in 24 GB.

**Decode.** At short context the GPU spends more time launching small kernels than doing math, about 2 µs each. The
patch fuses many of Qwen4's small steps together, adds faster kernels for the 2- and 3-bit expert weights in the GSQ
file, and speeds up the expert router. Launches per token dropped from 2,345 to 1,368.

**Speculative decoding.** Qwen4's MTP head drafts tokens and the main model checks them in one pass. The patch fuses
the draft-and-check loop into a tight cycle (10.4 → 8.5 ms, +22%), restricts drafting to the 16K most common tokens
(+8%), and samples drafts properly at temperature 1 (+5.5%).

**The uncensoring edit.** The edit amounts to subtracting a small projection from each block's output. The patch does
that inside a kernel that already runs, so it costs 0.9% instead of the roughly 45% that loading it as a `--lora` costs.

**Server.** Long chat sessions reuse their cache even when the agent harness re-renders the conversation slightly
differently. Replies stuck in a loop get stopped. Tool-call grammars are more forgiving about argument order. Images
are processed on the GPU without permanently holding VRAM. Plus a handful of upstream bug fixes.

## What I tried that didn't make it

The full list, with numbers, is in [`docs/log.md`](docs/log.md). The ones worth knowing:

- **Upgrading 15 layers instead of 6.** A bit closer to full precision (KLD 0.0438 / 0.153), but it needed 1 GB more at
  384K, and a WebGL game running on the same GPU lost its graphics context.
- **UkisAI's Swift fine-tune.** With the same upgrade and edit it scored 42/46 and gave about 15% shorter answers. Its
  author says it cuts 3D and design work short, and I use the model for that, so I went back to stock Qwen4.
- **Other uncensoring edits.** SC117's edit moves the model further from the original than Cyber does on agent
  sessions. OS-Software's Heretic, baked into the weights, moved code output more than Cyber.
- **ISTA's smaller `IQ3_XXS`.** It saves about 1 GB but is noticeably less accurate (KLD against BF16: 0.153 vs 0.122).
- **Drafting variations.** Drafting 3-4 tokens instead of 2, adaptive draft length and other draft vocabulary sizes:
  none were faster. DFlash2 drafting was faster on code (+14%) but slower on prose (-11%).
- **4- or 5-bit V cache.** 4-bit measurably hurt quality. 5-bit cost a little quality to save 600-720 MiB, which wasn't
  worth it.

## Known issues

- **Little room to spare at 384K.** About 1.8 GB is left on my card. With less free VRAM the launcher picks a smaller
  context.
- **Upstream has moved on.** The patch sits on `418fe97b5` and hasn't been rebased. Current upstream has its own sparse
  attention now, but it's still 16% slower at reading prompts deep in the context, and it can't fit 384K.
- **Images run in FP16 on the GPU.** Embeddings differ about 4.5% from the CPU version, but OCR results come out the same.
- **One flaky backend test.** `test-backend-ops` uses random inputs, and one Qwen4 fusion test sits right at its error
  limit. It fails about half the time, also on builds without these changes.

## Files

- [`qwen4-server`](qwen4-server), [`qwen4-server.service.example`](qwen4-server.service.example): the launcher, and a
  systemd unit for it
- [`patches/`](patches/): the runtime patch and the list of its commits
- [`scripts/`](scripts/): build and verify the model file (`graft.py`, `verify_graft.py`), rebuild and compare the
  uncensoring shard (`make_ablate.py`, `compare_shards.py`, `lora_dirs.py`), and `mkocr.py`, which makes the test
  images for the OCR check
- [`shards/`](shards/): the uncensoring edit, with its source and license in `NOTICE.md`
- [`bench/`](bench/): the benchmark scripts, prompts and text
- [`draft-vocab-generic.txt`](draft-vocab-generic.txt): the 16K-token drafting vocabulary list
- [`docs/`](docs/): my lab notes, with a write-up of each change and a log of every experiment, including the failures
- [`results/`](results/): raw benchmark output
- [`LICENSE`](LICENSE): MIT for this repository's own files. The patch's upstream code stays under llama.cpp's MIT
  license, and the uncensoring shard (Apache-2.0) and the benchmark text keep their own licenses, see their `NOTICE.md`

## Previous recipes

- [Qwen3.8 27B on an RTX 3090](https://github.com/feveromo/recipes-qwen3.8-27b-3090) (October 2026)
- [Qwen3.8 27B on an RTX 5070 Ti](https://github.com/feveromo/recipes-qwen3.8-27b-5070ti) (August-September 2026)

## Credits

- Upstream llama.cpp, and the authors of the pull requests picked into the patch (see `patches/COMMITS.md`)
- ISTA-DASLab for the GSQ-RCO quant and its MTP update; Unsloth for the GGUF files, the n-gram table and the vision
  encoder; sergiogmn for the Cyber LoRA (Apache-2.0); SC117 for the earlier uncensoring edit
- AjHomelab for DSpine draft model support, carried over from the Qwen3.8 runtime
- Project Maya ([alesha-pro/maya-inkling-mini](https://github.com/alesha-pro/maya-inkling-mini), MIT), whose Inkling
  kernels were ported into the patch with their notice kept
- Benchmark text: llama.cpp sources and docs (MIT) and WikiText-2 (CC BY-SA 3.0), see `bench/data/NOTICE.md`
- The code was written by Claude agents (Opus 5.5 and Fable 5.2) under my direction and measurement rules
