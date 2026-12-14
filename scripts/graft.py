#!/usr/bin/env python3
"""Build the recipe's model file: ISTA-DASLab's GSQ-RCO IQ3_S file 1 with the routed-expert gate, up and down tensors
of layers 0-4 and 22 copied byte for byte from Unsloth's UD-IQ4_XS file 1. No requantization.

Those six layers are where the GSQ-RCO search left the experts at 1-2 bits (gate/up IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S).
Their UD-IQ4_XS copies (gate/up IQ4_XS, down Q4_K) cost +1,012 MiB. Everything else (attention, delta-net, shared
expert, routers, norms, embedding, output head, the MTP layer) and all metadata stay ISTA's, so file 2 (the n-gram table)
is found as before.

usage: LLAMA=path/to/patched/llama.cpp python3 scripts/graft.py BASE_IQ3_S_FILE1 DONOR_UD_IQ4_XS_FILE1 OUT_FILE1 [--layers 0,1,2,3,4,22]
It checks the inputs' SHA-256 against the recipe's, writes OUT, then checks OUT's. A different gguf-py could write the
same tensors with other padding; verify_graft.py then still proves each tensor's bytes."""
import argparse
import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.environ.get("LLAMA", "."), "gguf-py"))
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402

SHA = {  # file 1 of each, as on the Hub at the revisions in README.md
    "base": {"4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6"},
    # Unsloth re-uploaded UD-IQ4_XS on 2026-12-07 (9ac1d6d2, current) over the 2026-12-04 file (513d029c). Same header,
    # and the 18 grafted tensors are byte-identical in both (checked by HTTP Range on 2026-12-13), so either gives OUT.
    "donor": {"9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832",
              "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c"},
    "out": {"0004f4778ab19d7a32b80a716f7dcdb736993c0da88e65e674890a6bb7314669"},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("base"), ap.add_argument("donor"), ap.add_argument("out")
ap.add_argument("--layers", default="0,1,2,3,4,22")
ap.add_argument("--no-hash", action="store_true", help="skip the SHA-256 checks (they read 50 GB)")
a = ap.parse_args()
if not a.no_hash:
    for key, path in (("base", a.base), ("donor", a.donor)):
        got = sha256(path)
        print(f"{key}: {got} {'OK' if got in SHA[key] else 'DIFFERENT from the recipe'}", flush=True)
        if got not in SHA[key]:
            sys.exit(f"{path} is not the recipe's {key} file")

base, donor = GGUFReader(a.base), GGUFReader(a.donor)
dt = {t.name: t for t in donor.tensors}
bt = {t.name: t for t in base.tensors}
take = {f"blk.{L}.ffn_{k}_exps.weight" for L in map(int, a.layers.split(",")) for k in ("gate", "up", "down")}
for n in sorted(take, key=lambda s: (int(s.split(".")[1]), s)):
    assert list(bt[n].shape) == list(dt[n].shape), n
    print(f"  {n}: {bt[n].tensor_type.name} -> {dt[n].tensor_type.name}")

w = GGUFWriter(a.out, base.fields["general.architecture"].contents())
w.data_alignment = base.alignment
for field in base.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue
    vt = field.types[0]
    w.add_key_value(field.name, field.contents(), vt, sub_type=field.types[-1] if vt == GGUFValueType.ARRAY else None)
src = [dt[t.name] if t.name in take else t for t in base.tensors]
for t, s in zip(base.tensors, src):
    w.add_tensor_info(t.name, s.data.shape, s.data.dtype, s.data.nbytes, s.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for s in src:
    w.write_tensor_data(s.data)
w.close()
print(f"wrote {a.out}: {len(take)} tensors from the donor")
if not a.no_hash and a.layers == "0,1,2,3,4,22":
    got = sha256(a.out)
    print(f"out: {got} {'OK: the recipe file' if got in SHA['out'] else 'DIFFERENT: run verify_graft.py'}")
