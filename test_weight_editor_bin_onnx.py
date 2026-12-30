#!/usr/bin/env python3
"""ONNX + .bin tests: haate banano ONNX protobuf, raw bin +
manifest, fake PyTorch zip (malicious pickle shoho -- execute
hobe na proof), legacy pickle. Inspect/edit/refuse/original-
unchanged verify. Run: python kit/test_weight_editor_bin_onnx.py
"""
import json
import os
import struct
import sys
import tempfile
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_formats as WF  # noqa: E402

_base = os.environ.get("WEIGHT_EDITOR_TEST_TMP") or None
TMP = tempfile.mkdtemp(prefix="weight-editor-bin-onnx-", dir=_base)
rng = np.random.RandomState(11)


def check(cond, msg):
    assert cond, msg
    print("PASS", msg)


# --- haate protobuf encode (test fixture, tool er code na) ---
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


def f_packed_var(num, vals):
    return f_len(num, b"".join(varint(v) for v in vals))


def tensor(name, dims, dtype_id, storage_field):
    # dims packed, data_type, name, storage
    return (f_packed_var(1, dims) + f_var(2, dtype_id)
            + f_len(8, name) + storage_field)


def node(op, ins, outs, name=""):
    out = b""
    for i in ins:
        out += f_len(1, i)
    for o in outs:
        out += f_len(2, o)
    if name:
        out += f_len(3, name)
    return out + f_len(4, op)


emb = rng.randn(4, 3).astype(np.float32)
q = rng.randn(3, 3).astype(np.float32)
down = rng.randn(3, 2).astype(np.float32)
head_ids = np.array([5, -7, 9], dtype=np.int64)

initializers = [
    # FLOAT raw_data
    tensor("model.embed_tokens.weight", [4, 3], 1,
           f_len(9, emb.astype("<f4").tobytes())),
    # FLOAT float_data packed fixed32
    tensor("model.layers.0.self_attn.q_proj.weight", [3, 3], 1,
           f_len(4, q.astype("<f4").tobytes())),
    # FLOAT16 int32_data packed (half bits)
    tensor("model.layers.0.mlp.down_proj.weight", [3, 2], 10,
           f_packed_var(5, [int(x) for x in
                             down.astype("<f2").view("<u2")
                             .reshape(-1)])),
    # INT64 int64_data packed (negative = 10-byte varint)
    tensor("lm_head.weight", [3], 7,
           f_packed_var(7, [int(x) for x in head_ids])),
    # STRING string_data: inspect hoy, edit refuse
    tensor("labels", [2], 8, f_len(6, "cat") + f_len(6, "dog")),
    # external data: pashe ext.data thakle resolve, edit output
    # self-contained embedded (Task D; missing hole refuse,
    # notun npz/shard test e proof)
    (f_packed_var(1, [2, 2]) + f_var(2, 1)
     + f_len(8, "model.layers.1.mlp.gate_proj.weight")
     + f_len(13, f_len(1, "location") + f_len(2, "ext.data"))
     + f_len(13, f_len(1, "length") + f_len(2, "16"))
     + f_var(14, 1)),
]
graph = f_len(2, "tiny-graph")
graph += f_len(1, node("MatMul", ["x", "model.embed_tokens.weight"],
                       ["h"], "mm0"))
graph += f_len(1, node("Add", ["h", "lm_head.weight"], ["y"]))
for t in initializers:
    graph += f_len(5, t)
graph += f_len(11, f_len(1, "x"))  # real GraphProto input
graph += f_len(12, f_len(1, "y"))  # real output
onnx_bytes = (f_var(1, 8)                       # ir_version
              + f_len(2, "weight-editor-test")  # real producer_name
              + f_len(7, graph)
              + f_len(8, f_var(2, 18)))         # real opset_import 18

onnx_path = os.path.join(TMP, "tiny.onnx")
with open(onnx_path, "wb") as fh:
    fh.write(onnx_bytes)
ext_vals = np.array([[1, 2], [3, 4]], dtype=np.float32)
with open(os.path.join(TMP, "ext.data"), "wb") as fh:
    fh.write(ext_vals.astype("<f4").tobytes())
check(WF.detect_format(onnx_path) == "onnx", "detect onnx")
# extension .bin holeo content diye onnx chinbe
bin_named = os.path.join(TMP, "actually-onnx.bin")
with open(bin_named, "wb") as fh:
    fh.write(onnx_bytes)
check(WF.detect_format(bin_named) == "onnx",
      "detect onnx content, .bin name holeo")
rep = WF.inspect_universal(onnx_path)
check(rep["params"] == 12 + 9 + 6 + 3 + 2 + 4,
      "onnx inspect params (external+string shoho)")
check(rep["metadata"]["opset_import"] ==
      [{"domain": "ai.onnx", "version": 18}]
      and rep["metadata"]["node_count"] == 2
      and rep["metadata"]["op_types"] == ["Add", "MatMul"],
      "onnx metadata opset/nodes discover")
check("layer0.attn" in rep["groups"]
      and "layer0.mlp" in rep["groups"]
      and "embedding" in rep["groups"],
      "onnx group/role inference")
by = {t["name"]: t for t in rep["tensors"]}
check(by["model.layers.1.mlp.gate_proj.weight"]["editable"]
      is True and by["model.layers.1.mlp.gate_proj.weight"]
      ["external"]["status"] == "resolved read-only",
      "onnx external resolved read-only note")
check(by["labels"]["editable"] is False, "onnx string not editable")
info = WF.parse(onnx_path)
iby = {t["name"]: t for t in info["tensors"]}
check(np.allclose(WF.read_tensor(
    onnx_path, info, iby["model.embed_tokens.weight"]), emb),
    "onnx raw_data decode exact")
check(np.allclose(WF.read_tensor(
    onnx_path, info,
    iby["model.layers.0.self_attn.q_proj.weight"]), q),
    "onnx float_data decode exact")
check(np.allclose(WF.read_tensor(
    onnx_path, info,
    iby["model.layers.0.mlp.down_proj.weight"]), down, atol=1e-3),
    "onnx float16 int32_data decode approx")
check(np.allclose(WF.read_tensor(
    onnx_path, info, iby["lm_head.weight"]), head_ids),
    "onnx int64_data decode exact (negative shoho)")

h0 = WF.sha256(onnx_path)
out = os.path.join(TMP, "tiny-edited.onnx")
WF.edit_universal(onnx_path, {"ops": [
    {"op": "scale", "alpha": 2.0,
     "select": "model.embed_tokens.weight"},
    {"op": "zero",
     "select": "model.layers.0.self_attn.q_proj.weight"},
]}, out)
check(WF.sha256(onnx_path) == h0, "onnx original unchanged")
info2 = WF.parse(out)
by2 = {t["name"]: t for t in info2["tensors"]}
check(np.allclose(WF.read_tensor(
    out, info2, by2["model.embed_tokens.weight"]), emb * 2),
    "onnx edit raw_data scale exact")
check(np.allclose(WF.read_tensor(
    out, info2, by2["model.layers.0.self_attn.q_proj.weight"]), 0),
    "onnx edit float_data->raw_data zero exact")
check(np.allclose(WF.read_tensor(
    out, info2, by2["model.layers.0.mlp.down_proj.weight"]),
    down, atol=1e-3), "onnx unedited tensor preserved")
rep2 = WF.inspect_universal(out)
check(rep2["metadata"]["node_count"] == 2
      and rep2["metadata"]["opset_import"][0]["version"] == 18
      and rep2["params"] == rep["params"],
      "onnx rebuild graph/opset/params preserve")
check(np.allclose(WF.read_tensor(
    out, info2, by2["model.layers.1.mlp.gate_proj.weight"]),
    ext_vals) and not by2["model.layers.1.mlp.gate_proj.weight"]
    .get("external"),
    "onnx external unedited-o embedded self-contained")
for sel, frag in (("labels", "string"),):
    try:
        WF.edit_universal(onnx_path, {"ops": [
            {"op": "scale", "alpha": 2.0, "select": sel}]},
            os.path.join(TMP, "bad.onnx"))
        raise AssertionError(f"{sel} edit refuse hoy nai")
    except ValueError as e:
        check(frag in str(e), f"onnx {sel} honest refuse")

# --- raw .bin + sidecar manifest ---
w1 = rng.randn(4, 4).astype(np.float32)
w2 = rng.randn(8).astype(np.float32)
raw_path = os.path.join(TMP, "weights.bin")
with open(raw_path, "wb") as fh:
    fh.write(w1.astype("<f4").tobytes())
    fh.write(WF.encode_st(w2, "BF16"))
manifest = {"format": "raw-bin", "byte_order": "little",
            "tensors": [
                {"name": "model.layers.0.mlp.gate_proj.weight",
                 "shape": [4, 4], "dtype": "float32", "offset": 0},
                {"name": "model.layers.0.input_layernorm.weight",
                 "shape": [8], "dtype": "bf16", "offset": 64}]}
with open(raw_path + ".json", "w") as fh:
    json.dump(manifest, fh)
check(WF.detect_format(raw_path) == "raw-bin",
      "detect raw-bin sidecar manifest diye")
rep = WF.inspect_universal(raw_path)
check(rep["params"] == 24 and "layer0.mlp" in rep["groups"]
      and "layer0.norm" in rep["groups"],
      "raw-bin inspect params/roles")
h0, hm0 = WF.sha256(raw_path), WF.sha256(raw_path + ".json")
out = os.path.join(TMP, "weights-edited.bin")
res = WF.edit_universal(raw_path, {"ops": [
    {"op": "scale", "alpha": 0.5,
     "select": "model.layers.0.mlp.gate_proj.weight"}]}, out)
check(WF.sha256(raw_path) == h0
      and WF.sha256(raw_path + ".json") == hm0,
      "raw-bin original + manifest unchanged")
check(os.path.isfile(res["manifest_out"]),
      "raw-bin output manifest copy lekha hoyeche")
info = WF.parse(out)
by = {t["name"]: t for t in info["tensors"]}
check(np.allclose(WF.read_tensor(
    out, info, by["model.layers.0.mlp.gate_proj.weight"]),
    w1 * 0.5), "raw-bin edit exact")
check(np.allclose(WF.read_tensor(
    out, info, by["model.layers.0.input_layernorm.weight"]),
    w2, atol=0.05), "raw-bin unedited bf16 preserved")
# manifest chara raw bin refuse
orphan = os.path.join(TMP, "orphan.bin")
with open(orphan, "wb") as fh:
    fh.write(w1.astype("<f4").tobytes())
try:
    WF.detect_format(orphan)
    raise AssertionError("manifest chara raw bin refuse hoy nai")
except ValueError as e:
    check("manifest" in str(e), "raw-bin manifest chara honest refuse")
# cross-format: raw-bin source -> onnx target blend
cross_manifest = {"format": "raw-bin", "tensors": [
    {"name": "model.embed_tokens.weight", "shape": [4, 3],
     "dtype": "F32", "offset": 0}]}
cross_path = os.path.join(TMP, "cross.bin")
with open(cross_path, "wb") as fh:
    fh.write(np.ones((4, 3), dtype="<f4").tobytes())
with open(cross_path + ".json", "w") as fh:
    json.dump(cross_manifest, fh)
out = os.path.join(TMP, "cross-edited.onnx")
WF.edit_universal(onnx_path, {"ops": [
    {"op": "blend_toward", "source": cross_path, "alpha": 1.0,
     "select": "model.embed_tokens.weight"}]}, out)
info = WF.parse(out)
by = {t["name"]: t for t in info["tensors"]}
check(np.allclose(WF.read_tensor(
    out, info, by["model.embed_tokens.weight"]), 1.0),
    "cross-format raw-bin -> onnx blend")

# --- PyTorch .bin zip: malicious pickle execute hobe na ---
marker = os.path.join(TMP, "PWNED")
# protocol-0 pickle: os.system("touch marker") -- unpickle
# korlei marker toiri hoto. Tool shudhu opcode scan kore.
evil_pickle = (b"cos\nsystem\np0\n(Vtouch " + marker.encode()
               + b"\np1\ntp2\nRp3\n.")
pt_path = os.path.join(TMP, "pytorch_model.bin")
with zipfile.ZipFile(pt_path, "w") as z:
    z.writestr("archive/data.pkl", evil_pickle)
    z.writestr("archive/data/0", w1.astype("<f4").tobytes())
    z.writestr("archive/data/1", w2.astype("<f4").tobytes())
    z.writestr("archive/version", "3")
    z.writestr("archive/byteorder", "little")
check(WF.detect_format(pt_path) == "pytorch-bin-zip",
      "detect pytorch bin zip")
rep = WF.inspect_universal(pt_path)
check(rep["params_known"] is False
      and rep["metadata"]["storage_bytes"] == 64 + 32
      and rep["metadata"]["storage_entries"] == 2,
      "pytorch bin archive inspect, params unknown honest")
check(not os.path.exists(marker),
      "pytorch pickle EXECUTE hoy nai (marker nai)")
try:
    WF.edit_universal(pt_path, {"ops": [
        {"op": "scale", "alpha": 2.0, "select": "*"}]},
        os.path.join(TMP, "bad.bin"))
    raise AssertionError("pytorch bin edit refuse hoy nai")
except ValueError as e:
    check("refuse" in str(e), "pytorch bin edit honest refuse")
check(not os.path.exists(marker), "edit try teo pickle execute na")

# --- legacy pickle .bin ---
legacy = os.path.join(TMP, "legacy.bin")
with open(legacy, "wb") as fh:
    fh.write(b"\x80\x04\x95" + struct.pack("<Q", len(evil_pickle))
             + evil_pickle)
check(WF.detect_format(legacy) == "pytorch-bin-pickle",
      "detect legacy pickle bin")
rep = WF.inspect_universal(legacy)
check(rep["params_known"] is False and rep["tensor_count"] == 0,
      "legacy pickle recognised-only inspect")
check(not os.path.exists(marker), "legacy pickle execute hoy nai")

print("ALL BIN/ONNX TESTS PASS", TMP)
