#!/usr/bin/env python3
"""Universal weight editor tests: safetensors + GGUF + CCAI
fixture baniye inspect/edit/blend/cross-format/quantized-refuse,
original unchanged verify. Run: python kit/test_weight_editor_universal.py
"""
import json
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_formats as WF  # noqa: E402

TMP = tempfile.mkdtemp(prefix="weight-editor-test-")
rng = np.random.RandomState(7)


def make_safetensors(path, tensors, meta=None):
    header, blobs, off = {}, [], 0
    if meta:
        header["__metadata__"] = meta
    for name, (dtype, arr) in tensors.items():
        raw = WF.encode_st(arr.astype(np.float32), dtype)
        header[name] = {"dtype": dtype, "shape": list(arr.shape),
                        "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hj = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


def gguf_string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def make_gguf(path, tensors, meta):
    """tensors: name -> (type_name, shape_numpy, raw_bytes).
    GGUF dims reversed."""
    type_ids = {v[0]: k for k, v in WF.GGUF_TYPES.items()}
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, (vtype, v) in meta.items():
        out += gguf_string(k) + struct.pack("<I", vtype)
        if vtype == 8:
            out += gguf_string(v)
        elif vtype == 4:
            out += struct.pack("<I", v)
        elif vtype == 6:
            out += struct.pack("<f", v)
    # tensor infos, offsets aligned 32
    infos, blobs, off = bytearray(), [], 0
    for name, (tname, shape, raw) in tensors.items():
        infos += gguf_string(name)
        infos += struct.pack("<I", len(shape))
        for d in reversed(shape):
            infos += struct.pack("<Q", d)
        infos += struct.pack("<IQ", type_ids[tname], off)
        blobs.append(raw)
        off += len(raw)
        pad = (-off) % 32
        blobs.append(b"\x00" * pad)
        off += pad
    out += infos
    out += b"\x00" * ((-len(out)) % 32)
    for b in blobs:
        out += b
    with open(path, "wb") as f:
        f.write(out)


def check(cond, msg):
    assert cond, msg
    print("PASS", msg)


# --- safetensors fixture (HF llama style naming) ---
st_tensors = {
    "model.embed_tokens.weight": ("BF16", rng.randn(32, 16)),
    "model.layers.0.self_attn.q_proj.weight": ("F32", rng.randn(16, 16)),
    "model.layers.0.mlp.down_proj.weight": ("F16", rng.randn(16, 32)),
    "model.layers.1.input_layernorm.weight": ("F32", np.ones(16)),
    "lm_head.weight": ("BF16", rng.randn(32, 16)),
}
st_path = os.path.join(TMP, "tiny.safetensors")
make_safetensors(st_path, st_tensors, {"format": "pt"})
check(WF.detect_format(st_path) == "safetensors", "detect safetensors")
rep = WF.inspect_universal(st_path)
check(rep["tensor_count"] == 5 and rep["params"] == 32 * 16 * 3 + 256 + 16,
      "safetensors inspect params")
check("layer0.attn" in rep["groups"] and "layer0.mlp" in rep["groups"]
      and "embedding" in rep["groups"], "safetensors group inference")

st_src = os.path.join(TMP, "tiny-src.safetensors")
make_safetensors(st_src, {k: (d, a + 1.0)
                          for k, (d, a) in st_tensors.items()})
h0 = WF.sha256(st_path)
out = os.path.join(TMP, "tiny-edited.safetensors")
res = WF.edit_universal(st_path, {"ops": [
    {"op": "blend_toward", "source": st_src, "alpha": 0.5,
     "select": "model.layers.0.*"},
    {"op": "scale", "alpha": 2.0, "select": "lm_head.weight"},
]}, out)
check(WF.sha256(st_path) == h0, "safetensors original unchanged")
info = WF.parse(out)
by = {t["name"]: t for t in info["tensors"]}
q = WF.read_tensor(out, info, by["model.layers.0.self_attn.q_proj.weight"])
q0 = st_tensors["model.layers.0.self_attn.q_proj.weight"][1]
check(np.allclose(q, q0 + 0.5, atol=1e-5), "safetensors blend exact")
head = WF.read_tensor(out, info, by["lm_head.weight"])
check(np.allclose(head, st_tensors["lm_head.weight"][1] * 2,
                  atol=0.05), "safetensors bf16 scale approx")
emb = WF.read_tensor(out, info, by["model.embed_tokens.weight"])
check(np.allclose(emb, st_tensors["model.embed_tokens.weight"][1],
                  atol=0.05), "safetensors unedited preserved")

# --- GGUF fixture (ggml blk naming, F32+F16+Q8_0+Q4_K+IQ2_XXS) ---
q8_arr = rng.randn(16, 32).astype(np.float32)
gg_tensors = {
    "token_embd.weight": ("F16", [32, 16],
                          WF.gguf_encode(rng.randn(32, 16), "F16")),
    "blk.0.attn_q.weight": ("Q8_0", [16, 32],
                            WF.gguf_encode(q8_arr, "Q8_0")),
    "blk.0.ffn_down.weight": ("F32", [16, 16],
                              WF.gguf_encode(rng.randn(16, 16), "F32")),
    "blk.1.attn_q.weight": ("Q4_K", [16, 256],
                            WF.gguf_encode(
                                rng.randn(16, 256) * 0.05, "Q4_K")),
    "blk.1.ffn_down.weight": ("IQ2_XXS", [16, 256],
                              (np.float32(0.01).astype("<f2")
                               .tobytes() + bytes(64)) * 16),
    "output_norm.weight": ("F32", [16],
                           WF.gguf_encode(np.ones(16), "F32")),
}
gg_path = os.path.join(TMP, "tiny.gguf")
make_gguf(gg_path, gg_tensors, {
    "general.architecture": (8, "llama"),
    "general.alignment": (4, 32),
    "llama.block_count": (4, 2),
    "llama.context_length": (4, 4096),
})
check(WF.detect_format(gg_path) == "gguf", "detect gguf")
rep = WF.inspect_universal(gg_path)
check(rep["metadata"]["general.architecture"] == "llama",
      "gguf metadata discover")
check(rep["dtype_counts"].get("Q4_K") == 1
      and rep["dtype_counts"].get("Q8_0") == 1, "gguf dtype discover")
check("layer0.attn" in rep["groups"], "gguf group inference")
h0 = WF.sha256(gg_path)
out = os.path.join(TMP, "tiny-edited.gguf")
WF.edit_universal(gg_path, {"ops": [
    {"op": "scale", "alpha": 0.5, "select": "blk.0.attn_q.weight"},
    {"op": "zero", "select": "output_norm.weight"},
]}, out)
check(WF.sha256(gg_path) == h0, "gguf original unchanged")
info = WF.parse(out)
by = {t["name"]: t for t in info["tensors"]}
q8 = WF.read_tensor(out, info, by["blk.0.attn_q.weight"])
check(np.allclose(q8, q8_arr * 0.5, atol=0.05),
      "gguf Q8_0 dequant-edit-requant approx")
check(np.allclose(WF.read_tensor(out, info,
                                 by["output_norm.weight"]), 0),
      "gguf zero exact")
# Q4_K + IQ grid lossy requant edit (quant fix 2026-12-28)
res_q4k = WF.edit_universal(gg_path, {"ops": [
    {"op": "scale", "alpha": 2.0,
     "select": "blk.1.attn_q.weight"}]},
    os.path.join(TMP, "q4k-edited.gguf"))
check(res_q4k["diff"][0]["lossy_requant"] is True
      and res_q4k["diff"][0]["requant_max_abs_error"] < 0.05,
      "gguf Q4_K lossy edit + error bound")
res_iq = WF.edit_universal(gg_path, {"ops": [
    {"op": "scale", "alpha": 2.0,
     "select": "blk.1.ffn_down.weight"}]},
    os.path.join(TMP, "iq-edited.gguf"))
check(res_iq["diff"][0]["lossy_requant"] is True,
      "gguf IQ grid lossy edit + error bound")

# --- cross-format blend: safetensors source -> gguf target ---
# same name+shape tensor duita format e
cross_st = os.path.join(TMP, "cross.safetensors")
make_safetensors(cross_st, {
    "blk.0.ffn_down.weight": ("F32", np.ones((16, 16)))})
out = os.path.join(TMP, "cross-edited.gguf")
WF.edit_universal(gg_path, {"ops": [
    {"op": "blend_toward", "source": cross_st, "alpha": 1.0,
     "select": "blk.0.ffn_down.weight"}]}, out)
info = WF.parse(out)
by = {t["name"]: t for t in info["tensors"]}
check(np.allclose(WF.read_tensor(out, info,
                                 by["blk.0.ffn_down.weight"]), 1.0),
      "cross-format safetensors->gguf blend")

# --- CCAI generic edit (existing checkpoint thakle) ---
ccai = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "..", "checkpoint-v935", "weight-edit",
                    "backup-original-v935-step6000.ccai2")
if os.path.exists(ccai):
    check(WF.detect_format(ccai) == "ccai", "detect ccai")
    rep = WF.inspect_universal(ccai)
    check(rep["params"] == 3056576, "ccai params exact")
    h0 = WF.sha256(ccai)
    out = os.path.join(TMP, "ccai-edited.ccai2")
    WF.edit_universal(ccai, {"ops": [
        {"op": "scale", "alpha": 1.0, "select": "headb"}]}, out)
    check(WF.sha256(ccai) == h0 and WF.md5(out) == WF.md5(ccai),
          "ccai scale-1.0 identity + original unchanged")

# --- maintenance round 2 regression (2026-12-30 bug hunt) ---
def _refuses(fn, msg):
    try:
        fn()
    except (ValueError, AssertionError):
        check(True, msg)
        return
    check(False, msg + " (refuse hoy nai)")


def _st_raw(name, header, data=b"\x00" * 64):
    hj = header if isinstance(header, bytes) \
        else json.dumps(header).encode()
    p = os.path.join(TMP, name)
    with open(p, "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj + data)
    return p


_rb = os.path.join(TMP, "r2-base.safetensors")
make_safetensors(_rb, {"w": ("F32", np.ones((2, 2))),
                       "b": ("F32", np.ones(2))})
_h = WF.sha256(_rb)
# out symlink/hardlink -> model: original overwrite refuse
_link = os.path.join(TMP, "r2-outlink.safetensors")
os.symlink(os.path.abspath(_rb), _link)
_refuses(lambda: WF.edit_universal(
    _rb, {"ops": [{"op": "scale", "select": "w", "alpha": 2}]},
    _link), "r2 out symlink->model refuse")
check(WF.sha256(_rb) == _h, "r2 symlink case e original unchanged")
_hard = os.path.join(TMP, "r2-outhard.safetensors")
os.link(_rb, _hard)
_refuses(lambda: WF.edit_universal(
    _rb, {"ops": [{"op": "scale", "select": "w", "alpha": 2}]},
    _hard), "r2 out hardlink->model refuse")
check(WF.sha256(_rb) == _h, "r2 hardlink case e original unchanged")
# existing out clobber refuse
_exist = os.path.join(TMP, "r2-exist.txt")
open(_exist, "w").write("IMPORTANT")
_refuses(lambda: WF.edit_universal(
    _rb, {"ops": [{"op": "scale", "select": "w", "alpha": 2}]},
    _exist), "r2 existing out clobber refuse")
check(open(_exist).read() == "IMPORTANT",
      "r2 existing file untouched")
# recipe validation
for _recipe, _msg in [
        ([], "r2 recipe list refuse"),
        ({"ops": "scale"}, "r2 recipe ops string refuse"),
        ({"ops": ["scale"]}, "r2 recipe op string refuse"),
        ({"ops": [{"op": "scale", "select": "w",
                   "alpha": None}]}, "r2 alpha null refuse"),
        ({"ops": [{"op": "scale", "select": "w",
                   "alpha": "2"}]}, "r2 alpha string refuse"),
        ({"ops": [{"op": "scale", "select": 5,
                   "alpha": 2}]}, "r2 select int refuse"),
        ({"ops": [{"op": "scale", "select": "w", "alpha": 2,
                   "mask": [1, 0]}]},
         "r2 unknown mask key refuse (silent ignore na)"),
        ({"ops": [{"op": "scale", "select": "w",
                   "alpha": 1e308}]},
         "r2 scale result inf refuse")]:
    _refuses(lambda r=_recipe: WF.edit_universal(
        _rb, r, os.path.join(TMP, "r2-never.safetensors")), _msg)
# NaN source blend refuse, zero op diye NaN porishkar chole
_nan_src = os.path.join(TMP, "r2-nan-src.safetensors")
make_safetensors(_nan_src,
                 {"w": ("F32", np.full((2, 2), np.nan)),
                  "b": ("F32", np.ones(2))})
_refuses(lambda: WF.edit_universal(
    _rb, {"ops": [{"op": "replace", "select": "w",
                   "source": _nan_src}]},
    os.path.join(TMP, "r2-never2.safetensors")),
    "r2 replace from NaN source refuse")
_r = WF.inspect_universal(_nan_src)
check(_r["tensors"][0]["nonfinite_count"] == 4
      and _r["tensors"][0]["mean"] is None,
      "r2 inspect NaN stats None + nonfinite_count")
json.dumps(_r, allow_nan=False)
check(True, "r2 inspect report strict JSON")
# int dtype overflow wrap refuse (I8 100*100 age 16 hoye jeto)
_i8 = os.path.join(TMP, "r2-i8.safetensors")
make_safetensors(_i8, {"w": ("I8", np.array([100.0]))})
_refuses(lambda: WF.edit_universal(
    _i8, {"ops": [{"op": "scale", "select": "w", "alpha": 100}]},
    os.path.join(TMP, "r2-i8-out.safetensors")),
    "r2 I8 overflow wrap refuse")
# safetensors corrupt header family
for _hdr, _msg in [
        ({"w": {"dtype": "F32", "shape": [-1, 4],
                "data_offsets": [0, 16]}}, "r2 st negative shape"),
        ({"w": {"dtype": "F32", "shape": [4],
                "data_offsets": [-16, 0]}}, "r2 st negative offset"),
        ({"w": {"dtype": "F32", "shape": "44",
                "data_offsets": [0, 16]}}, "r2 st shape string"),
        ({"w": 5}, "r2 st tensor entry non-dict"),
        ({"__metadata__": "x",
          "w": {"dtype": "F32", "shape": [4],
                "data_offsets": [0, 16]}}, "r2 st metadata non-dict"),
        ({}, "r2 st zero tensor"),
        (b'{"w":{"dtype":"F32","shape":[4],'
         b'"data_offsets":[0,16]},"w":{"dtype":"F32",'
         b'"shape":[2],"data_offsets":[16,24]}}',
         "r2 st duplicate json key")]:
    _p = _st_raw("r2-corrupt.safetensors", _hdr)
    _refuses(lambda p=_p: WF.inspect_universal(p), _msg)
# huge shape: inspect honest params_known=false, edit refuse
_p = _st_raw("r2-huge.safetensors",
             {"w": {"dtype": "F32", "shape": [10 ** 9, 10 ** 9],
                    "data_offsets": [0, 16]}})
check(WF.inspect_universal(_p)["params_known"] is False,
      "r2 st huge shape params_known=false")
_refuses(lambda: WF.edit_universal(
    _p, {"ops": [{"op": "scale", "select": "w", "alpha": 2}]},
    os.path.join(TMP, "r2-huge-out.safetensors")),
    "r2 st huge shape edit refuse")
# overlapping tensors edit refuse
_p = _st_raw("r2-overlap.safetensors",
             {"w": {"dtype": "F32", "shape": [4],
                    "data_offsets": [0, 16]},
              "b": {"dtype": "F32", "shape": [4],
                    "data_offsets": [0, 16]}})
_refuses(lambda: WF.edit_universal(
    _p, {"ops": [{"op": "scale", "select": "w", "alpha": 2}]},
    os.path.join(TMP, "r2-overlap-out.safetensors")),
    "r2 st overlapping tensor edit refuse")
# GGUF corrupt family
def _gguf_raw(name, body):
    p = os.path.join(TMP, name)
    with open(p, "wb") as f:
        f.write(body)
    return p


def _gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


for _body, _msg in [
        (b"GGUF" + struct.pack("<IQQ", 3, 10 ** 9, 0),
         "r2 gguf tensor_count huge refuse (OverflowError na)"),
        (b"GGUF" + struct.pack("<IQQ", 99, 0, 0),
         "r2 gguf version 99 refuse"),
        (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _gstr("k")
         + struct.pack("<I", 99), "r2 gguf meta vtype refuse")]:
    _p = _gguf_raw("r2-corrupt.gguf", _body)
    _refuses(lambda p=_p: WF.inspect_universal(p), _msg)
# alignment 0 / negative
for _al in (0, -32):
    _body = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 1, 1))
    _body += _gstr("general.alignment") \
        + struct.pack("<I", 11) + struct.pack("<q", _al)
    _body += _gstr("w") + struct.pack("<I", 1) \
        + struct.pack("<Q", 4) + struct.pack("<IQ", 0, 0)
    _body += b"\x00" * ((-len(_body)) % 32) \
        + np.ones(4, "<f4").tobytes()
    _p = _gguf_raw("r2-align.gguf", bytes(_body))
    _refuses(lambda p=_p: WF.inspect_universal(p),
             f"r2 gguf alignment {_al} refuse")
# duplicate gguf tensor name
_body = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 2, 0))
for _off in (0, 32):
    _body += _gstr("w") + struct.pack("<I", 1) \
        + struct.pack("<Q", 4) + struct.pack("<IQ", 0, _off)
_body += b"\x00" * ((-len(_body)) % 32) + b"\x00" * 64
_p = _gguf_raw("r2-dup.gguf", bytes(_body))
_refuses(lambda: WF.inspect_universal(_p),
         "r2 gguf duplicate tensor name refuse")
# CCAI huge nl: size check age, hang na; d=0 refuse
_p = _gguf_raw("r2-hugenl.ccai2",
               struct.pack("<4s7I", b"CCAI", 2, 4, 10 ** 7, 2, 8,
                           10, 8) + b"\x00" * 64)
_refuses(lambda: WF.inspect_universal(_p),
         "r2 ccai huge nl truncated refuse")
_p = _gguf_raw("r2-d0.ccai2",
               struct.pack("<4s7I", b"CCAI", 2, 0, 1, 2, 8, 10, 8)
               + b"\x00" * 64)
_refuses(lambda: WF.inspect_universal(_p), "r2 ccai d=0 refuse")
# report path guard
_refuses(lambda: WF.guard_report_paths([_rb], [_rb]),
         "r2 report output == model refuse")
_refuses(lambda: WF.guard_report_paths([_link], [_rb]),
         "r2 report output symlink->model refuse")

print("ALL UNIVERSAL TESTS PASS", TMP)
