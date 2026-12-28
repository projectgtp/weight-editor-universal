#!/usr/bin/env python3
"""Task D tests: .npz full inspect+edit (allow_pickle=False,
object refuse), sharded safetensors index.json inspect+edit
copied shard set, ONNX external-data resolve/self-contained/
missing/traversal refuse. Synthetic fixture, original hash
verify. Run: python kit/test_weight_editor_npz_shard.py
"""
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_formats as WF  # noqa: E402

_base = os.environ.get("WEIGHT_EDITOR_TEST_TMP") or None
TMP = tempfile.mkdtemp(prefix="weight-editor-npz-shard-", dir=_base)
rng = np.random.RandomState(7)


def check(cond, msg):
    assert cond, msg
    print("PASS", msg)


def npy_raw(descr, shape, body, fortran=False):
    header = ("{'descr': %r, 'fortran_order': %r, 'shape': %r, }"
              % (descr, fortran, tuple(shape)))
    pad = 64 - (10 + len(header) + 1) % 64
    hb = (header + " " * pad + "\n").encode("latin1")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hb)) + hb + body


# ---------------- .npz ----------------
emb = rng.randn(4, 3).astype(np.float32)
gate = np.asfortranarray(rng.randn(3, 3).astype(np.float32))
ids = np.array([5, -7, 9], dtype=np.int64)
npz_path = os.path.join(TMP, "model.npz")
np.savez_compressed(
    npz_path,
    **{"model.embed_tokens.weight": emb,
       "model.layers.0.mlp.gate_proj.weight": gate,
       "lm_head.weight": ids})
# object + string entry haate jog (pickle payload execute hobe na)
marker = os.path.join(TMP, "PWNED")
evil = b"cos\nsystem\n(Vtouch " + marker.encode() + b"\ntR."
with zipfile.ZipFile(npz_path, "a") as z:
    z.writestr("obj.npy", npy_raw("|O8", (1,), evil.ljust(8, b"\x00")[:8]))
    z.writestr("labels.npy",
               npy_raw("<U3", (2,),
                       np.array(["cat", "dog"]).tobytes()))
    z.writestr("notes.txt", "preserve me")
check(WF.detect_format(npz_path) == "npz", "detect npz zip content diye")
rep = WF.inspect_universal(npz_path)
check(rep["params"] == 12 + 9 + 3 + 1 + 2
      and "embedding" in rep["groups"]
      and "layer0.mlp" in rep["groups"],
      "npz inspect params/roles (object+string shoho)")
by = {t["name"]: t for t in rep["tensors"]}
check(by["obj"]["editable"] is False
      and "allow_pickle=False" in by["obj"]["edit_refuse_reason"],
      "npz object array honest refuse")
check(by["labels"]["editable"] is False, "npz string array refuse")
check(not os.path.exists(marker), "npz object pickle EXECUTE hoy nai")
info = WF.parse(npz_path)
iby = {t["name"]: t for t in info["tensors"]}
check(np.allclose(WF.read_tensor(npz_path, info, iby[
    "model.layers.0.mlp.gate_proj.weight"]), gate),
    "npz fortran_order decode exact")
with zipfile.ZipFile(npz_path) as z:
    before_entries = {n: z.read(n) for n in z.namelist()}
h0 = WF.sha256(npz_path)
out = os.path.join(TMP, "model-edited.npz")
WF.edit_universal(npz_path, {"ops": [
    {"op": "scale", "alpha": 2.0,
     "select": "model.embed_tokens.weight"}]}, out)
check(WF.sha256(npz_path) == h0, "npz original unchanged")
with zipfile.ZipFile(out) as z:
    after_entries = {n: z.read(n) for n in z.namelist()}
check(all(after_entries[n] == before_entries[n]
          for n in before_entries
          if n != "model.embed_tokens.weight.npy"),
      "npz unedited entry byte-identical (notes/object shoho)")
info2 = WF.parse(out)
by2 = {t["name"]: t for t in info2["tensors"]}
check(np.allclose(WF.read_tensor(
    out, info2, by2["model.embed_tokens.weight"]), emb * 2)
    and np.allclose(WF.read_tensor(
        out, info2, by2["model.layers.0.mlp.gate_proj.weight"]), gate)
    and np.allclose(WF.read_tensor(out, info2, by2["lm_head.weight"]), ids),
    "npz edit exact, baki tensor preserved")
for sel, frag in (("obj", "allow_pickle"), ("labels", "string")):
    try:
        WF.edit_universal(npz_path, {"ops": [
            {"op": "scale", "alpha": 2.0, "select": sel}]},
            os.path.join(TMP, "bad.npz"))
        raise AssertionError(f"{sel} edit refuse hoy nai")
    except ValueError as e:
        check(frag in str(e), f"npz {sel} edit honest refuse")
check(not os.path.exists(marker), "npz edit try teo pickle execute na")
# cross-format: npz source -> npz target blend
src_path = os.path.join(TMP, "src.npz")
np.savez(src_path, **{"model.embed_tokens.weight":
                      np.ones((4, 3), dtype=np.float32)})
out2 = os.path.join(TMP, "model-blend.npz")
WF.edit_universal(npz_path, {"ops": [
    {"op": "blend_toward", "source": src_path, "alpha": 1.0,
     "select": "model.embed_tokens.weight"}]}, out2)
info2 = WF.parse(out2)
by2 = {t["name"]: t for t in info2["tensors"]}
check(np.allclose(WF.read_tensor(
    out2, info2, by2["model.embed_tokens.weight"]), 1.0),
    "cross-format npz -> npz blend")

# ---------------- sharded safetensors ----------------
def safetensors_bytes(tensors):
    """tensors: name -> float32 array"""
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        raw = arr.astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape),
                        "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hb = json.dumps(header).encode()
    return struct.pack("<Q", len(hb)) + hb + b"".join(blobs)


shard_dir = os.path.join(TMP, "sharded")
os.makedirs(shard_dir)
s_emb = rng.randn(4, 3).astype(np.float32)
s_gate = rng.randn(3, 3).astype(np.float32)
s_down = rng.randn(3, 2).astype(np.float32)
shard1 = {"model.embed_tokens.weight": s_emb,
          "model.layers.0.mlp.gate_proj.weight": s_gate}
shard2 = {"model.layers.0.mlp.down_proj.weight": s_down}
b1, b2 = safetensors_bytes(shard1), safetensors_bytes(shard2)
with open(os.path.join(shard_dir, "model-00001-of-00002.safetensors"),
          "wb") as fh:
    fh.write(b1)
with open(os.path.join(shard_dir, "model-00002-of-00002.safetensors"),
          "wb") as fh:
    fh.write(b2)
index = {"metadata": {"total_size": len(b1) + len(b2)},
         "weight_map": {
             "model.embed_tokens.weight":
                 "model-00001-of-00002.safetensors",
             "model.layers.0.mlp.gate_proj.weight":
                 "model-00001-of-00002.safetensors",
             "model.layers.0.mlp.down_proj.weight":
                 "model-00002-of-00002.safetensors"}}
index_path = os.path.join(shard_dir, "model.safetensors.index.json")
with open(index_path, "w") as fh:
    json.dump(index, fh)
check(WF.detect_format(index_path) == "safetensors-sharded",
      "detect sharded index.json")
check(WF.detect_format(shard_dir) == "safetensors-sharded",
      "detect sharded directory diyeo")
rep = WF.inspect_universal(index_path)
check(rep["params"] == 12 + 9 + 6 and rep["params_known"] is True
      and rep["metadata"]["weight_map"][
          "model.layers.0.mlp.down_proj.weight"]
      == "model-00002-of-00002.safetensors"
      and rep["metadata"]["total_size"] == len(b1) + len(b2),
      "sharded inspect total params + tensor->shard map")
orig_hashes = {p: WF.sha256(os.path.join(shard_dir, p))
               for p in os.listdir(shard_dir)}
out_dir = os.path.join(TMP, "sharded-edited")
res = WF.edit_universal(index_path, {"ops": [
    {"op": "scale", "alpha": 0.5,
     "select": "model.layers.0.mlp.down_proj.weight"}]}, out_dir)
check(all(WF.sha256(os.path.join(shard_dir, p)) == h
          for p, h in orig_hashes.items()),
      "sharded original index+shard hash unchanged")
check(sorted(os.listdir(out_dir)) == sorted(os.listdir(shard_dir))
      and res["shards_patched"] == ["model-00002-of-00002.safetensors"],
      "sharded copied set complete, shudhu target shard patched")
with open(os.path.join(out_dir, "model-00001-of-00002.safetensors"),
          "rb") as fh:
    check(fh.read() == b1, "sharded unedited shard byte-identical")
info2 = WF.parse(res["out"])
by2 = {t["name"]: t for t in info2["tensors"]}
check(np.allclose(WF.read_tensor(
    res["out"], info2,
    by2["model.layers.0.mlp.down_proj.weight"]), s_down * 0.5)
    and np.allclose(WF.read_tensor(
        res["out"], info2, by2["model.embed_tokens.weight"]), s_emb),
    "sharded single tensor edit exact, baki preserved")
# missing shard: inspect honest partial, edit refuse
miss_dir = os.path.join(TMP, "sharded-missing")
shutil.copytree(shard_dir, miss_dir)
os.remove(os.path.join(miss_dir, "model-00002-of-00002.safetensors"))
rep = WF.inspect_universal(
    os.path.join(miss_dir, "model.safetensors.index.json"))
check(rep["params_known"] is False and rep["params"] == 21
      and rep["metadata"]["missing_shards"]
      == ["model-00002-of-00002.safetensors"],
      "sharded missing shard inspect params_known=false honest")
try:
    WF.edit_universal(
        os.path.join(miss_dir, "model.safetensors.index.json"),
        {"ops": [{"op": "scale", "alpha": 2.0,
                  "select": "model.embed_tokens.weight"}]},
        os.path.join(TMP, "missing-out"))
    raise AssertionError("missing shard edit refuse hoy nai")
except ValueError as e:
    check("missing" in str(e), "sharded missing shard edit refuse")
# traversal shard path refuse
trav_dir = os.path.join(TMP, "sharded-trav")
os.makedirs(trav_dir)
trav_index = {"metadata": {"total_size": 0},
              "weight_map": {"w": "../outside.safetensors"}}
with open(os.path.join(trav_dir, "model.safetensors.index.json"),
          "w") as fh:
    json.dump(trav_index, fh)
rep = WF.inspect_universal(
    os.path.join(trav_dir, "model.safetensors.index.json"))
check(rep["params_known"] is False
      and rep["metadata"]["refused_shards"]
      == ["../outside.safetensors"],
      "sharded traversal shard path refuse")

# ---------------- ONNX external-data ----------------
def varint(v):
    out = bytearray()
    v &= (1 << 64) - 1
    while True:
        b = v & 0x7F
        v >>= 7
        out.append(b | 0x80 if v else b)
        if not v:
            return bytes(out)


def f_var(num, v):
    return varint((num << 3) | 0) + varint(v)


def f_len(num, payload):
    if isinstance(payload, str):
        payload = payload.encode()
    return varint((num << 3) | 2) + varint(len(payload)) + payload


def f_packed(num, vals):
    return f_len(num, b"".join(varint(v) for v in vals))


def ext_tensor(name, dims, location, offset, length):
    t = f_packed(1, dims) + f_var(2, 1) + f_len(8, name)
    t += f_len(13, f_len(1, "location") + f_len(2, location))
    t += f_len(13, f_len(1, "offset") + f_len(2, str(offset)))
    t += f_len(13, f_len(1, "length") + f_len(2, str(length)))
    return t + f_var(14, 1)


def onnx_model(initializers):
    graph = f_len(2, "ext-graph")
    graph += f_len(1, f_len(1, "x") + f_len(2, "y")
                   + f_len(4, "Identity"))
    for t in initializers:
        graph += f_len(5, t)
    graph += f_len(13, f_len(1, "x")) + f_len(14, f_len(1, "y"))
    return f_var(1, 8) + f_len(2, f_var(2, 18)) + f_len(7, graph)


ext_dir = os.path.join(TMP, "onnx-ext")
os.makedirs(ext_dir)
a_vals = np.array([[1, 2], [3, 4]], dtype=np.float32)
b_vals = np.array([10, 20, 30], dtype=np.float32)
with open(os.path.join(ext_dir, "weights.data"), "wb") as fh:
    fh.write(a_vals.astype("<f4").tobytes())   # offset 0, len 16
    fh.write(b_vals.astype("<f4").tobytes())   # offset 16, len 12
emb_t = (f_packed(1, [2]) + f_var(2, 1)
         + f_len(8, "model.embed_tokens.weight")
         + f_len(9, np.array([7, 8], dtype="<f4").tobytes()))
model_bytes = onnx_model([
    emb_t,
    ext_tensor("model.layers.0.mlp.gate_proj.weight", [2, 2],
               "weights.data", 0, 16),
    ext_tensor("lm_head.weight", [3], "weights.data", 16, 12)])
onnx_path = os.path.join(ext_dir, "model.onnx")
with open(onnx_path, "wb") as fh:
    fh.write(model_bytes)
rep = WF.inspect_universal(onnx_path)
by = {t["name"]: t for t in rep["tensors"]}
check(rep["params"] == 2 + 4 + 3
      and by["lm_head.weight"]["external"]["offset"] == 16
      and by["lm_head.weight"]["external"]["status"]
      == "resolved read-only"
      and abs(by["lm_head.weight"]["mean"] - 20.0) < 1e-6,
      "onnx external inspect offset/length/stats resolve")
info = WF.parse(onnx_path)
iby = {t["name"]: t for t in info["tensors"]}
check(np.allclose(WF.read_tensor(
    onnx_path, info, iby["model.layers.0.mlp.gate_proj.weight"]),
    a_vals), "onnx external decode exact (offset slice)")
h_model, h_ext = WF.sha256(onnx_path), WF.sha256(
    os.path.join(ext_dir, "weights.data"))
out = os.path.join(TMP, "onnx-self-contained.onnx")
res = WF.edit_universal(onnx_path, {"ops": [
    {"op": "scale", "alpha": 10.0, "select": "lm_head.weight"}]}, out)
check(WF.sha256(onnx_path) == h_model
      and WF.sha256(os.path.join(ext_dir, "weights.data")) == h_ext,
      "onnx external original model+data hash unchanged")
check(res.get("self_contained") is True,
      "onnx edit result self_contained flag")
# output ekla alada dir e niyeo pora jay = sotti self-contained
alone_dir = os.path.join(TMP, "alone")
os.makedirs(alone_dir)
alone = os.path.join(alone_dir, "alone.onnx")
shutil.copyfile(out, alone)
info2 = WF.parse(alone)
by2 = {t["name"]: t for t in info2["tensors"]}
check(not any(t.get("external") for t in info2["tensors"])
      and np.allclose(WF.read_tensor(alone, info2,
                                     by2["lm_head.weight"]),
                      b_vals * 10)
      and np.allclose(WF.read_tensor(
          alone, info2,
          by2["model.layers.0.mlp.gate_proj.weight"]), a_vals),
      "onnx output self-contained: edited+unedited external embedded")
# missing external: inspect honest, edit refuse exact karon
miss_onnx_dir = os.path.join(TMP, "onnx-missing")
os.makedirs(miss_onnx_dir)
miss_path = os.path.join(miss_onnx_dir, "model.onnx")
with open(miss_path, "wb") as fh:
    fh.write(model_bytes)
rep = WF.inspect_universal(miss_path)
by = {t["name"]: t for t in rep["tensors"]}
check(by["lm_head.weight"]["editable"] is False
      and "external file nai" in
      by["lm_head.weight"]["edit_refuse_reason"],
      "onnx missing external inspect honest refuse note")
try:
    WF.edit_universal(miss_path, {"ops": [
        {"op": "scale", "alpha": 2.0,
         "select": "model.embed_tokens.weight"}]},
        os.path.join(TMP, "bad-ext.onnx"))
    raise AssertionError("missing external edit refuse hoy nai")
except ValueError as e:
    check("self-contained" in str(e) and "external file nai" in str(e),
          "onnx missing external edit refuse exact karon")
# traversal location refuse
trav_path = os.path.join(ext_dir, "trav.onnx")
with open(trav_path, "wb") as fh:
    fh.write(onnx_model([
        ext_tensor("w", [2], "../weights.data", 0, 8)]))
rep = WF.inspect_universal(trav_path)
check(rep["tensors"][0]["editable"] is False
      and "traversal" in rep["tensors"][0]["edit_refuse_reason"],
      "onnx external traversal location refuse")

print("ALL NPZ/SHARD/EXTERNAL TESTS PASS", TMP)
