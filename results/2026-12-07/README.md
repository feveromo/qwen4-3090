# Result files of 2026-12-07 (runtime v7l to v7o)

Raw output of the bench tools for the v7l to v7o steps (write-ups in `docs/experiments/`), as written by the tools. Each file records the
command it ran, including model paths on the author's machine (home folder shortened to `~`). On 2026-12-07 the local setup was renamed: paths
and branch names in these files were updated to the new folders and version tags; no number changed. Folder names are `date-time-label`. Labels:

| label | what | runtime |
|---|---|---|
| `mtp-old-*`, `mtp-new-*` | decode speed of the GSQ file before and after ISTA's December 7 MTP layer, draft n-max 2 / 3 / 4, orders a and b | v7m |
| `gate-mtp1207` (`quality/`) | 20-task quality gate on the new MTP layer: 19/20, as before | v7m |
| `mtp1207-recall-379k` | 6 codes hidden in a 379K prompt, cold read and follow-up | v7m |
| `p3-dr-*`, `p3-dr2-*` | drafting sweep with the new MTP layer: draft vocabulary 8K / 32K, unfused greedy / rejection / block verify, n-max 3 adaptive, coupled sampling | v7n |
| `p4c-v7n-*`, `p4c-new-*` | v7n against v7o (`new`), same session, orders a and b: decode (`speed/`) and prompt speed at 0 and 128K (`depth/`) | v7n, v7o |
| `p4c-recall-379k`, `p4d-recall-*` | recall at 379K and 190K with peak VRAM | v7o |
| `p4d-128k`, `p4d-64k` | prompt speed and peak VRAM of the 128K and 64K context tiers | v7o |
| `p4c-restore`, `p4c-cold2cold` | first-token logprobs after a prompt-cache restore against a cold read, and cold against cold | v7o |
| `p4d-tiel-*`, `p4d-qwen4u-mtp-*` | other profiles on v7n and v7o (no change) | v7n, v7o |
| `kld/*-p4*` | mean KLD at 64K: v7o against v7n with a repeat floor (`final`), the V-cache format study (`v-q4_0*`, `v-q5_*`) | v7o |
| `images/` | image prompts on the 384K server, CPU encoder against `--mmproj-offload-compute`; OCR of 6 synthetic screenshots (`truth.json`, made with `scripts/mkocr.py`); encoder-only timings | v7n |
| `mmq/` | MMQ tile sweep for the IQ expert types (`test-backend-ops`, no change) | v7n |

Reading them:
- `speed/*/summary.json`: `categories.code` / `.prose`: `decode_tps`, `acceptance` (drafts kept per draft), noise in %.
- `depth/*/summary.json`: `rates` in prompt tokens per second, `meta.peak_mib`. The first run after a model load reads
  3-7% slower (`p4c-depth-v7n-a`); compare runs of the same order.
- `restore.json`: `pass` is a bit-exactness check, which Qwen4's pool selection never meets even between two cold reads
  (near-ties flip). Compare `dmean` of the restore (0.118) with cold against cold (0.136).
- `kld/*.log`: `llama-perplexity --kl-divergence` output; the floor (`repeat@base`, `floor@base`) is the same build run
  twice.
