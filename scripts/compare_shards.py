#!/usr/bin/env python3
"""Compare two output-ablation shards by what the runtime applies, P = A A^T per tensor, not by bytes: the columns of A
can come out with other signs or rotated within their span on another LAPACK build and still give the same edit.

usage: LLAMA=path/to/patched/llama.cpp python3 scripts/compare_shards.py SHARD_A SHARD_B [--tol 1e-3]
Prints the largest relative difference |P_a - P_b| / |P_b| over all tensors; exit status 1 above --tol."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.environ.get("LLAMA", "."), "gguf-py"))
from gguf import GGUFReader  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("a"), ap.add_argument("b")
ap.add_argument("--tol", type=float, default=1e-3)
args = ap.parse_args()


def projections(path):
    out = {}
    for t in GGUFReader(path).tensors:
        A = np.asarray(t.data, dtype=np.float64).reshape([int(x) for x in t.shape][::-1]).T  # [n_embd, r]
        out[t.name] = A @ A.T
    return out


pa, pb = projections(args.a), projections(args.b)
if pa.keys() != pb.keys():
    sys.exit(f"tensor names differ: {sorted(set(pa) ^ set(pb))[:6]}")
worst = max((np.linalg.norm(pa[n] - pb[n]) / np.linalg.norm(pb[n]), n) for n in pa)
print(f"{len(pa)} tensors, largest relative difference of A A^T: {worst[0]:.2e} ({worst[1]})")
sys.exit(0 if worst[0] <= args.tol else 1)
