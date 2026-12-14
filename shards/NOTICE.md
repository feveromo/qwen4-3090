# The Cyber refusal-edit shard

`Qwen4-35B-A3B-out-ablate-Cyber-F32.gguf` (921,824 bytes, SHA-256
`1468a2aabff502382b415eeb7ba863fccb7db777ed4649c662c04ec433b08d6e`) is derived from sergiogmn's Cyber LoRA:

- Source: `sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`, revision `a9f200d7d361c32648c305201b919bf5f826dd95`, file
  `Qwen4-35B-A3B-Cyber-LoRA.gguf` (SHA-256 `db31a6e7ae257a6ccc723ed8599ffc2ce14f911f6a0a871afd9277d6d7892533`).
- License: Apache-2.0, as the source repository and the base model `Qwen/Qwen4-35B-A3B`.
- Contents: 56 F32 tensors `blk.N.attn_out_ablate.weight` and `blk.N.ffn_out_ablate.weight`, `[2048, 2]`, for layers
  8-35. The runtime applies `y - A (Aᵀ y)` to each block's attention and FFN output (`--shard`).
- Made with `scripts/make_ablate.py` from the LoRA against Unsloth's `Q8_0` file of Qwen4-35B-A3B: both eigenvalues of
  the fitted projection 1.550 in all 28 layers, fit residual at most 0.8%, routed experts within 0.08% of the shared
  expert's projection. The shard's GGUF metadata (`ablate.source`, `ablate.source.sha256`, `ablate.math`) records the same.

Changes made: the LoRA's per-writer weight edit `W - 1.55 B Bᵀ W` was refitted as one rank-2 projection per block
output. No other change.
