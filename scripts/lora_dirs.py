#!/usr/bin/env python3
"""Read SC117's rank-2 LoRA of its refusal edit and print, per layer and writer, the structure of the up factor
(lora_b, [n_embd, 2]): Gram matrix, whether the routed experts share one up factor, and its span against the shared
expert's. With --ud STOCK EDITED (the UD-IQ4_XS pair) it also checks lora_b @ lora_a against the baked difference.
usage: lora_dirs.py LORA.gguf [--ud STOCK EDITED] [--layers 8,11]"""
import sys, re, argparse
import numpy as np
import os
sys.path.insert(0, os.path.join(os.environ.get("LLAMA", "."), "gguf-py"))  # the patched llama.cpp checkout
from gguf import GGUFReader
from gguf.quants import dequantize
ap = argparse.ArgumentParser(); ap.add_argument("lora"); ap.add_argument("--ud", nargs=2); ap.add_argument("--layers", default="8,11,20,33")
args = ap.parse_args()
r = GGUFReader(args.lora)
T = {t.name: t for t in r.tensors}
def arr(name):
    t = T[name]
    a = np.asarray(t.data).astype(np.float64)
    return a.reshape([int(x) for x in t.shape][::-1])
layers = [int(x) for x in args.layers.split(",")]
if args.ud:
    s0, s1 = GGUFReader(args.ud[0]), GGUFReader(args.ud[1])
    U0, U1 = {t.name: t for t in s0.tensors}, {t.name: t for t in s1.tensors}
    def mat(t): return dequantize(np.asarray(t.data), t.tensor_type).astype(np.float64).reshape([int(x) for x in t.shape][::-1])
for il in layers:
    for kind in ("ssm_out", "attn_output", "ffn_down_shexp", "ffn_down_exps"):
        nb = f"blk.{il}.{kind}.weight.lora_b"
        if nb not in T: continue
        b, a = arr(nb), arr(f"blk.{il}.{kind}.weight.lora_a")
        if kind == "ffn_down_exps":
            # b (256, 2048, 2), a (256, 2, 512)
            same = np.abs(b - b[0]).max()
            g = b[0].T @ b[0]
            sh = arr(f"blk.{il}.ffn_down_shexp.weight.lora_b")
            c = np.linalg.svd(np.linalg.qr(sh)[0].T @ np.linalg.qr(b[0])[0], compute_uv=False)
            print(f"L{il:02d} {kind:15s} b {b.shape} a {a.shape}  max |b_e - b_0| {same:.2e}  |b_0 - b_shexp| {np.abs(b[0]-sh).max():.2e}  gram {g.round(4).tolist()}  cos to shexp span {c.round(6)}")
            continue
        g = b.T @ b
        print(f"L{il:02d} {kind:15s} b {b.shape} a {a.shape}  gram(b) {g.round(5).tolist()}  |a rows| {np.linalg.norm(a, axis=1).round(3)}")
        if args.ud:
            n = f"blk.{il}.{kind}.weight"
            w0, w1 = mat(U0[n]), mat(U1[n])
            d = w1 - w0
            pred = b @ a
            # is a = -(scaled B)^T W ?  fit M (2x2) with a = M b^T W0
            btw = b.T @ w0
            M = a @ np.linalg.pinv(btw)
            print(f"      baked diff |d| {np.linalg.norm(d):.3f}  |d - b a|/|d| {np.linalg.norm(d - pred)/np.linalg.norm(d):.4f}   a = M b^T W: M {M.round(4).tolist()}  fit residual {np.linalg.norm(a - M @ btw)/np.linalg.norm(a):.4f}")
