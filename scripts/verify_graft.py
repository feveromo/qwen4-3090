#!/usr/bin/env python3
"""Check a grafted file 1 against its base and donor: same metadata as the base, same tensor names, order, shapes;
each tensor's bytes equal to the base's or the donor's copy; reports which tensors came from the donor.

usage: LLAMA=path/to/patched/llama.cpp python3 scripts/verify_graft.py BASE DONOR GRAFT [--sample N]   (default: compare every tensor)
"""
import sys, random
import os
sys.path.insert(0, os.path.join(os.environ.get("LLAMA", "."), "gguf-py"))  # the patched llama.cpp checkout
import numpy as np
from gguf import GGUFReader

base, donor, graft = (GGUFReader(p) for p in sys.argv[1:4])
sample = int(sys.argv[sys.argv.index('--sample') + 1]) if '--sample' in sys.argv else 0

bf = {f.name: f.contents() for f in base.fields.values() if not f.name.startswith('GGUF.')}
gf = {f.name: f.contents() for f in graft.fields.values() if not f.name.startswith('GGUF.')}
assert bf.keys() == gf.keys(), f'metadata keys differ: {set(bf) ^ set(gf)}'
diff = [k for k in bf if bf[k] != gf[k]]
assert not diff, f'metadata values differ: {diff}'
assert [t.name for t in base.tensors] == [t.name for t in graft.tensors], 'tensor names or order differ'

dt = {t.name: t for t in donor.tensors}
tensors = list(zip(base.tensors, graft.tensors))
if sample:
    random.seed(0)
    swapped = [p for p in tensors if p[1].tensor_type != p[0].tensor_type or p[1].n_bytes != p[0].n_bytes]
    tensors = swapped + random.sample(tensors, min(sample, len(tensors)))
from_donor, from_base = [], 0
for b, g in tensors:
    assert list(b.shape) == list(g.shape), b.name
    if g.tensor_type == b.tensor_type and np.array_equal(g.data, b.data):
        from_base += 1
    elif g.tensor_type == dt[b.name].tensor_type and np.array_equal(g.data, dt[b.name].data):
        from_donor.append(b.name)
    else:
        sys.exit(f'FAIL {b.name}: bytes match neither base nor donor')
print(f'OK {sys.argv[3].split("/")[-1]}: metadata equal ({len(bf)} keys), {len(graft.tensors)} tensors, '
      f'checked {len(tensors)}: {from_base} = base, {len(from_donor)} = donor')
