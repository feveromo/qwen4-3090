#!/usr/bin/env python3
"""A rank-2 refusal LoRA (SC117's P3, sergiogmn's Cyber) -> a GGUF shard of output ablations for the qwen4exp runtime.

The edit is W' = W - P W for every matrix that writes to the residual streams in layers 8-33, with one symmetric
rank-2 P per (layer, attention writer) and one per (layer, FFN writers: the shared expert and all 256 routed experts).
The LoRA stores delta = b a = -P W (from BF16). With b's columns spanning P: a = M b^T W, P = -b M b^T. M (2x2) is
fitted against W from a reference GGUF that stores these tensors in Q8_0 (Unsloth's stock UD file), then P is
symmetrized and written as A = V sqrt(lambda): blk.N.attn_out_ablate.weight and blk.N.ffn_out_ablate.weight, F32
[n_embd, 2]. The runtime computes y - A (A^T y) on the block output.

usage: LLAMA=path/to/patched/llama.cpp python3 scripts/make_ablate.py LORA.gguf REF.gguf OUT.gguf [--name ...] [--source ...]
REF must hold the edited writers (ssm_out / attn_output / ffn_down_shexp / ffn_down_exps of the LoRA layers) in a type
gguf-py dequantizes. The shipped Cyber shard was fitted against Unsloth's Q8_0 file 1 (revision 3260a77d) with
--name "Qwen4-35B-A3B output ablation (sergiogmn Cyber rank 2)" --source "sergiogmn/Qwen4-35B-A3B-Cyber-GGUF@a9f200d7
Qwen4-35B-A3B-Cyber-LoRA.gguf". Eigenvector signs depend on the LAPACK build, so a rebuilt shard can differ in bytes
but not in A A^T: check it against the shipped one with compare_shards.py."""
import sys, re, argparse, hashlib
import numpy as np
import os
sys.path.insert(0, os.path.join(os.environ.get("LLAMA", "."), "gguf-py"))  # the patched llama.cpp checkout
from gguf import GGUFReader, GGUFWriter
from gguf.quants import dequantize

ap = argparse.ArgumentParser()
ap.add_argument("lora"); ap.add_argument("ref"); ap.add_argument("out")
ap.add_argument("--name", default="Qwen4-35B-A3B output ablation (SC117 P3 rank 2)")
ap.add_argument("--source", default="SC117/Qwen4-35B-A3B-abliterated-UD-GGUF Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf")
ap.add_argument("--check-experts", type=int, default=3, help="routed experts per layer whose P is compared with the shared expert's")
args = ap.parse_args()

lr = GGUFReader(args.lora)
L = {t.name: t for t in lr.tensors}
alpha = float(lr.fields["adapter.lora.alpha"].contents())
rr = GGUFReader(args.ref)
R = {t.name: t for t in rr.tensors}

def larr(name):
    t = L[name]
    return np.asarray(t.data).astype(np.float64).reshape([int(x) for x in t.shape][::-1])
def wmat(name):
    t = R[name]
    return dequantize(np.asarray(t.data), t.tensor_type).astype(np.float64).reshape([int(x) for x in t.shape][::-1]), t.tensor_type.name

def p_of(b, a, w):
    """b [n_embd, r], a [r, n_in], w [n_embd, n_in] -> (P restricted to span(b) as Q K Q^T: Q, K), fit residual"""
    scale = alpha / b.shape[1]
    btw = b.T @ w
    M = (scale * a) @ np.linalg.pinv(btw)
    fit = np.linalg.norm(scale * a - M @ btw) / np.linalg.norm(scale * a)
    q, r = np.linalg.qr(b)
    K = -(r @ M @ r.T)
    return q, K, fit

layers = sorted({int(m.group(1)) for n in L for m in [re.match(r"blk\.(\d+)\.", n)] if m})
out = {}
print(f"lora alpha {alpha}, layers {layers[0]}..{layers[-1]} ({len(layers)})")
print("layer writer           ref type  fit resid  asym    eigenvalues        experts: max |P_e - P| / |P|")
worst = 0.0
for il in layers:
    for branch, kinds in (("attn", ("ssm_out", "attn_output")), ("ffn", ("ffn_down_shexp",))):
        kind = next((k for k in kinds if f"blk.{il}.{k}.weight.lora_b" in L), None)
        if kind is None:
            continue
        n = f"blk.{il}.{kind}.weight"
        b, a = larr(n + ".lora_b"), larr(n + ".lora_a")
        w, wt = wmat(n)
        q, K, fit = p_of(b, a, w)
        asym = np.abs(K - K.T).max() / np.abs(K).max()
        Ks = (K + K.T) / 2
        lam, v = np.linalg.eigh(Ks)
        assert (lam > 0).all(), (il, kind, lam)
        A = (q @ v) * np.sqrt(lam)            # [n_embd, r], P = A A^T
        P = A @ A.T
        chk = ""
        if branch == "ffn" and args.check_experts:
            be, ae = larr(f"blk.{il}.ffn_down_exps.weight.lora_b"), larr(f"blk.{il}.ffn_down_exps.weight.lora_a")
            we, wet = wmat(f"blk.{il}.ffn_down_exps.weight")
            ds = []
            for e in np.linspace(0, be.shape[0] - 1, args.check_experts).astype(int):
                qe, Ke, fe = p_of(be[e], ae[e], we[e])
                Pe = qe @ ((Ke + Ke.T) / 2) @ qe.T
                ds.append(np.linalg.norm(Pe - P) / np.linalg.norm(P))
            chk = f"{max(ds):.4f} ({wet})"
            worst = max(worst, max(ds))
        print(f"L{il:02d}   {kind:16s} {wt:8s}  {fit:.4f}     {asym:.4f}  {lam[::-1].round(4)}  {chk}")
        out[f"blk.{il}.{branch}_out_ablate.weight"] = np.ascontiguousarray(A.T.astype(np.float32))   # ggml [n_embd, r]
print(f"worst expert difference {worst:.4f}")

gw = GGUFWriter(args.out, "qwen4exp")
gw.add_name(args.name)
gw.add_string("ablate.source", args.source)
gw.add_string("ablate.source.sha256", hashlib.sha256(open(args.lora, "rb").read()).hexdigest())
gw.add_string("ablate.math", "y - A (A^T y) on the block output; A = blk.N.{attn,ffn}_out_ablate.weight [n_embd, r]")
for name, arr in out.items():
    gw.add_tensor(name, arr)
gw.write_header_to_file(); gw.write_kv_data_to_file(); gw.write_tensors_to_file(); gw.close()
print(f"wrote {len(out)} tensors to {args.out}")
