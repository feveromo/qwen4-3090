# Result files of 2026-12-07/08 (runtime v7p)

Raw output of the bench tools for the v7p step, as written by the tools (model paths are the author's, home folder
shortened to `~`). Folder names are `date-time-label`. Builds: v7o = `faf390bb4`; "first replay" = v7p with the replay as first
written (its own kernel choice) and upstream #34030; "second" = prompt ubatches unfused above 16 tokens; "third" = one
kernel to 8 tokens, unfused above 8; final = `e1406fe7e` (the snapshot path's kernels: one kernel to 8, fused 9-63,
unfused from 64). The write-up explains the steps: `docs/experiments/2026-12-08-qwen4-upstream-replay.md`.

| label | what | build |
|---|---|---|
| `speed/*-v7p-s-*` | decode speed, v7o / first replay (`all`) / #34030 without replay (`alloc`) | v7o, first |
| `speed/*-v7p-s3-*` | decode speed | v7o, second |
| `speed/*-v7p-sc-*`, `*-v7p-sd-*` | decode speed, two A/B pairs each (the first `sc-v7p` run is an outlier) | v7o, final |
| `kld/*-v7p-64k` | KLD at 64K against v7o: first replay 0.0084, #34030 alone 0 | first |
| `kld/*-v7p-b-64k` | KLD at 64K: 0 (replay and snapshots) | second |
| `kld/*-v7p-ub8`, `*-ub12` | KLD with 8- / 12-token ubatches: 0 / 0.0146 (`fuse0` = no fusion) | second |
| `kld/*-v7p-c-ub*` | 8 / 12 / 24: 0 / 0.013 / 0.013 | third |
| `kld/*-v7p-d-ub*`, `*-v7p-c-64k` | 8 / 12 / 24 / 100 / 2048 and 64K: all 0 | final |
| `depth/*-v7p-dc-*` | prompt speed at 0 and 131K, 2K and 8K chunks, two A/B pairs | v7o, final |
| `depth/*-recall-*`, `*-v7p-d-128k`, `*-v7p-d-64k` | 379K (3 runs) and 190K recall with peaks; tier peaks at 123K / 57K | final |
| `greedy/*.json` | temperature 0 with MTP drafting, 6 prompts x 640 tokens: qwen4gsq, tiel, qwen4u-mtp; v7p identical to v7o | v7o, final |
| `memory/*.json` | 384K load and after a request | v7o, final |
