# llamAmpere v0.8.1 for Qwen4: survey of 2026-12-06

Copied from the author's research notes ([index](../README.md)). Paths such as `reports/...` or `~/Dev/ai/...` are on the author's machine and not in this repository; the result files behind the recipe's numbers are in [`results/`](../../results/).

Scope: [llamAmpere v0.8.1](https://github.com/JakeATX/llamAmpere/releases/tag/v0.8.1) (MIT, released 2026-12-06, commit `56cec26e1`) adds `qwen4exp` support and its own Qwen4-35B-A3B files. Compared from published notes only against `qwen4gsq` / `qwen4gsq-384k` on runtime v7k. Nothing was run here. Earlier notes on this fork: the 2026-11-24 and 2026-11-26 surveys.

## Their published numbers

Same card class as ours: RTX 3090 at 350 W (ours: 350 W, the default).

| | llamacpp-local `qwen4gsq` / `qwen4gsq-384k`, v7k | llamAmpere v0.8.1, [24GB-1M 3.7 bpw](https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-24GB-1M-3.7bpw-GGUF) |
|---|---|---|
| Weights | ISTA GSQ-RCO IQ3_XXS + run-time rank-2 refusal edit | own AmpInt+ trellis / AI6.5NL formats, 16.63 GB, stock model (not uncensored), does not load on other llama.cpp builds |
| Decode | 281 code / 223 prose (decode-only bench, temp 1), 233-247 at 190K | 270.0 at 100K (131K context, 5,120+ token replies, temp 1, ABBA 6 seeds, MTP + Q8_0 n-gram table) |
| Prefill | about 3,600 at 32K, 2,200 at 176K (`qwen4u` on v7i; not benched on the GSQ file) | 5,327 at 100K |
| K/V | q8_0 | SJ-KVaRN 4/4 (4-bit, Walsh-Hadamard rotated) |
| Context | 192K (`qwen4gsq`), 384K (`qwen4gsq-384k`) | 1M on the card (claimed; 19,531 MiB weights resident) |
| Drafter | MTP n-max 2, exact sampling, + n-gram | MTP, or DFlash2 auto when it fits |
| KLD vs BF16 | not measured against BF16 | 0.030 (4-bit K/V in both the reference and the quant run) |

Their 4.6 bpw file: MTP 258.0 decode, 4,922 prefill at 100K; DFlash2 237.3 / 4,485 (different seed counts). The author's post claims "320+" at 100K, but that includes RAG prompts; without RAG it is 275.

## Caveats

- Their [speculative.md](https://github.com/JakeATX/llamAmpere/blob/main/docs/speculative.md) says mode-biased MTP (mb-MTP) is on by default with MTP and changes output; `--no-spec-mb-mtp` gives exact sampling. The v0.8.1 notes do not say whether the 270 run turned it off. llamacpp-local's numbers are exact.
- Different prompts and depths: not comparable to our bench without a same-session run. The "about 2x" prefill gap below is an estimate: our 100K figure is interpolated between 32K and 176K, on another file.
- Their KLD table uses 4-bit K/V for the reference too, so it does not show the K/V quantization loss.
- Their default n-gram table is Q8_0 (streamed from NVMe). Our 2026-12-06 test found no gain over IQ4_NL; their card agrees (IQ4_NL table +0.0004 to +0.0008 KLD against the BF16 table).
- DFlash2 is below MTP on their own 4.6 bpw numbers (237.3 against 258.0, different seed counts). Ours on 2026-12-06 was mixed: +14.4% code, −10.7% prose against MTP, not adopted.

## Leads

1. **Same-session A/B (S):** their Linux binary and the 3.7 bpw file with `--no-spec-mb-mtp`, against `qwen4gsq`, with `speed-bench.py` and a 100K and 190K depth probe. It decides whether the leads below are real. Their file is not uncensored, so it is not a profile candidate unless the refusal edit is ported.
2. **Prefill (M-L):** their 5,327 at 100K is roughly 2x ours (estimate, see Caveats). Candidates in their tree: int8 prompt attention, 4-bit K/V reads, auxiliary stream overlap. Profile their prefill with nsys before porting.
3. **4-bit K/V (L, low priority):** the [2026-12-05 survey](2026-12-05-qwen4-upstream-kernels-survey.md) ruled this out for the QSA layers: BasinKV measured WHT-INT4 K/V at 6/18 against 15/18 for INT8 on 18-turn coding, and K8V4 attention error is about 10x K8V8. Their SJ-KVaRN adds a rotation, an FP16 sink and edge tiers, so reopen only if lead 1 shows their file holding quality at depth: a long multi-turn coding replay and the 190K recall probe, not short-context KLD.
4. **N-gram table from NVMe (S-M):** the machine has 30 GB RAM; our 11.5 GB table lives in page cache. Their on-demand streaming with page warm-up may free RAM. Check decode cost when pages are cold.
