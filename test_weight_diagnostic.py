#!/usr/bin/env python3
"""weight_diagnostic synthetic proof: delta math exact, layer
aggregate, identical=zero, hint order-na, hash unchanged.
Torch lage na (activation ongsho alada)."""
import hashlib
import json
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import weight_diagnostic as WD  # noqa: E402


def write_st(path, tensors):
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        raw = np.asarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32",
                        "shape": list(np.asarray(arr).shape),
                        "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hb = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# 1. delta math known: old [3,4] new [3,0] delta [0,-4]
d = WD.delta_stats([3.0, 4.0], [3.0, 0.0])
assert d["delta_norm"] == 4.0 and d["old_norm"] == 5.0
assert abs(d["rel_delta"] - 0.8) < 1e-9
assert abs(d["cosine"] - 0.6) < 1e-9, d["cosine"]
assert d["max_abs_delta"] == 4.0
assert d["frac_exact_same"] == 0.5
print("delta math exact (norm/rel/cosine)")

# 2. identical -> zero delta, cosine 1
d0 = WD.delta_stats([[1.0, -2.0]], [[1.0, -2.0]])
assert d0["delta_norm"] == 0.0 and d0["cosine"] == 1.0
assert d0["frac_exact_same"] == 1.0
print("identical zero delta")

# 3. shape mismatch refuse
try:
    WD.delta_stats([1.0], [1.0, 2.0])
    raise AssertionError("shape mismatch pass hoye gelo")
except ValueError:
    print("shape mismatch refuse")

# 4. file compare: layer1 beshi bodlalo, layer0 same
rng = np.random.default_rng(3)
old = {
    "tokEmb": rng.normal(0, 0.05, (16, 8)).astype(np.float32),
    "layers.0.gatew": rng.normal(0, 0.05, (8, 16)).astype(np.float32),
    "layers.0.rms1w": np.ones(8, dtype=np.float32),
    "layers.1.gatew": rng.normal(0, 0.05, (8, 16)).astype(np.float32),
    "layers.1.rms1w": np.ones(8, dtype=np.float32),
    "headb": rng.normal(-2, 0.5, 16).astype(np.float32),
}
new = dict(old)
new["layers.1.gatew"] = old["layers.1.gatew"] * 2.0  # boro bodol
new["headb"] = old["headb"] + 0.01
with tempfile.TemporaryDirectory() as td:
    po, pn = os.path.join(td, "old.safetensors"), \
        os.path.join(td, "new.safetensors")
    write_st(po, old)
    write_st(pn, new)
    h_before = (sha(po), sha(pn))
    rep = WD.diagnostic_report(po, pn, "old", "new",
                               activation=False)
    assert (sha(po), sha(pn)) == h_before
    assert rep["originals_unchanged"] is True
    w = rep["weights"]
    assert w["tensors_compared"] == 6 and not w["skipped"]
    assert w["layers"]["layer0"]["delta_norm"] == 0.0
    assert w["layers"]["layer1"]["delta_share"] > 0.99
    top = w["top_rel_delta_tensors"][0]
    assert top["name"] == "layers.1.gatew", top
    assert abs(top["rel_delta"] - 1.0) < 1e-5  # 2x scale
    assert w["kinds"]["mlp"]["delta_share"] > 0.99
    # meaning change: gatew std double
    row = [r for r in w["tensors"]
           if r["name"] == "layers.1.gatew"][0]
    mc = row["meaning_change"]["std"]
    assert abs(mc["new"] / mc["old"] - 2.0) < 1e-4, mc
    # hints: order False sob, evidence ache
    assert rep["curriculum_hints"]
    assert all(h["order"] is False
               for h in rep["curriculum_hints"])
    assert any(h["kind"] == "where_training_moved"
               for h in rep["curriculum_hints"])
    md = WD.render_md(rep)
    assert "layer1" in md and "order NA" in md
    print("file compare + layer share + meaning + hint OK")

# 5. missing tensor skipped karon shoho, fake compare na
with tempfile.TemporaryDirectory() as td:
    po, pn = os.path.join(td, "a.safetensors"), \
        os.path.join(td, "b.safetensors")
    write_st(po, {"layers.0.gatew": np.ones((2, 2), np.float32),
                  "gone": np.ones(3, np.float32)})
    write_st(pn, {"layers.0.gatew": np.ones((2, 2), np.float32),
                  "notun": np.ones(3, np.float32)})
    w = WD.compare_weights(po, pn)
    assert w["tensors_compared"] == 1
    assert len(w["skipped"]) == 2
    print("missing tensor skipped karon shoho")

print("ALL PASS weight_diagnostic")
