#!/usr/bin/env python3
"""GGUF quantized decode/requant tests (Task H).

Known-value synthetic block fixture prottek type e (ggml
layout haate sajano, expected number haate hisab), roundtrip
error bound, GGUF file inspect stats + lossy edit + IQ grid
decode-only refuse + original hash unchanged.
Run: python kit/test_weight_editor_gguf_quant.py
"""
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_quant as GQ  # noqa: E402
import weight_formats as WF  # noqa: E402

TMP = tempfile.mkdtemp(prefix="gguf-quant-test-")
rng = np.random.RandomState(11)
PASS = 0


def check(cond, msg):
    global PASS
    assert cond, msg
    PASS += 1
    print("PASS", msg)


def f16(v):
    return np.float32(v).astype("<f2").tobytes()


def dec(raw, dtype, elems):
    return GQ.gguf_quant_decode(raw, dtype, (elems,))


# --- legacy known-value ---
# Q4_0: d=0.5, nibble lo=8+i%8, hi=0 -> first half i%8*0.5,
# second half -4
qs = bytes(((8 + (i % 8)) | (0 << 4)) for i in range(16))
y = dec(f16(0.5) + qs, "Q4_0", 32)
check(np.allclose(y[:16], [0.5 * (i % 8) for i in range(16)])
      and np.allclose(y[16:], -4.0), "Q4_0 known decode")
# Q4_1: d=0.5 m=-1, lo=2 hi=4 -> 0 / 1
y = dec(f16(0.5) + f16(-1) + bytes([2 | (4 << 4)] * 16),
        "Q4_1", 32)
check(np.allclose(y[:16], 0) and np.allclose(y[16:], 1),
      "Q4_1 known decode")
# Q5_0: d=0.25, qh bit0 + bit16 set, nibble 0
# -> elem0 (16-16)*d=0, elem1..15 -4, elem16 0, baki -4
qh = struct.pack("<I", 1 | (1 << 16))
y = dec(f16(0.25) + qh + bytes(16), "Q5_0", 32)
check(y[0] == 0 and y[16] == 0 and np.allclose(y[1:16], -4)
      and np.allclose(y[17:], -4), "Q5_0 known decode (qh bit)")
# Q5_1: d=0.25 m=1, same qh -> elem0/16 = 5, baki 1
y = dec(f16(0.25) + f16(1) + qh + bytes(16), "Q5_1", 32)
check(y[0] == 5 and y[16] == 5 and np.allclose(y[1:16], 1),
      "Q5_1 known decode")
# Q8_1: d=0.5 s=ignore, qs=2 -> 1
y = dec(f16(0.5) + f16(99) + bytes([2] * 32), "Q8_1", 32)
check(np.allclose(y, 1), "Q8_1 known decode")
# IQ4_NL: d=0.01, lo idx8 (kvalue 1), hi idx0 (-127)
y = dec(f16(0.01) + bytes([8 | (0 << 4)] * 16), "IQ4_NL", 32)
check(np.allclose(y[:16], 0.01, atol=1e-4)
      and np.allclose(y[16:], -1.27, atol=1e-3),
      "IQ4_NL known decode")

# --- K known-value ---
# Q2_K: scales sc=2 mn=1 sob, d=0.1 dmin=0.2, qs byte 0b11100100
# shift0 q=0, shift1 q=1... dl=0.2 ml=0.2
raw = bytes([2 | (1 << 4)] * 16) + bytes([0b11100100] * 64) \
    + f16(0.1) + f16(0.2)
y = dec(raw, "Q2_K", 256)
# pos0-31 shift0 q0 -> -0.2; pos32-63 q1 -> 0; 64-95 q2 -> 0.2;
# 96-127 q3 -> 0.4; second half same
check(np.allclose(y[:32], -0.2, atol=1e-3)
      and np.allclose(y[32:64], 0, atol=1e-3)
      and np.allclose(y[64:96], 0.2, atol=1e-3)
      and np.allclose(y[96:128], 0.4, atol=1e-3)
      and np.allclose(y[128:], y[:128]),
      "Q2_K known decode")
# Q3_K: scale raw sob 33 (dl=d=0.1), qs=0, hmask=0xFF
# -> q=0-0=0; hmask=0 -> q=-4 -> -0.4
scales12 = GQ._pack_q3k_scales(np.full((1, 16), 33))[0].tobytes()
check(np.all(GQ._q3k_scales(np.frombuffer(
    scales12, dtype=np.uint8).reshape(1, 12)) == 33),
    "Q3_K scale pack/unpack roundtrip")
y = dec(bytes([0xFF] * 32) + bytes(64) + scales12 + f16(0.1),
        "Q3_K", 256)
check(np.allclose(y, 0), "Q3_K known decode hmask set")
y = dec(bytes(32) + bytes(64) + scales12 + f16(0.1),
        "Q3_K", 256)
check(np.allclose(y, -0.4, atol=1e-3),
      "Q3_K known decode hmask clear")
# Q4_K: sc=10 mn=5 sob sub, d=0.01 dmin=0.02, nibble lo=3 hi=7
# first32: 0.1*3-0.1=0.2; second32: 0.1*7-0.1=0.6
sc12 = GQ._pack_scale_min_k4(np.full((1, 8), 10),
                             np.full((1, 8), 5))[0].tobytes()
sc_r, mn_r = GQ._scale_min_k4(
    np.frombuffer(sc12, dtype=np.uint8).reshape(1, 12))
check(np.all(sc_r == 10) and np.all(mn_r == 5),
      "Q4_K scale/min pack roundtrip")
y = dec(f16(0.01) + f16(0.02) + sc12
        + bytes([3 | (7 << 4)] * 128), "Q4_K", 256)
check(np.allclose(y[:32], 0.2, atol=1e-3)
      and np.allclose(y[32:64], 0.6, atol=1e-3),
      "Q4_K known decode")
# Q5_K: same + qh=0xFF -> q=3+16 / 7+16
y = dec(f16(0.01) + f16(0.02) + sc12 + bytes([0xFF] * 32)
        + bytes([3 | (7 << 4)] * 128), "Q5_K", 256)
check(np.allclose(y[:32], 1.8, atol=1e-3)
      and np.allclose(y[32:64], 2.2, atol=1e-3),
      "Q5_K known decode (qh bit)")
# Q6_K: ql=0 qh=0 scales=2 d=0.1 -> (0-32)*0.2 = -6.4
y = dec(bytes(128) + bytes(64) + bytes([2] * 16) + f16(0.1),
        "Q6_K", 256)
check(np.allclose(y, -6.4, atol=0.01), "Q6_K known decode")
# Q6_K ql lo=15 hi=0 qh=0b00000011 -> q1=15+48-32=31
ql = bytes([15] * 32 + [0] * 96)
y = dec(ql + bytes([3] * 32 + [0] * 32) + bytes([1] * 16)
        + f16(0.1), "Q6_K", 256)
check(np.allclose(y[:32], 3.1, atol=0.01)
      and np.allclose(y[32:64], -3.2, atol=0.01),
      "Q6_K known decode (qh 2-bit)")
# Q8_K: d=0.5 qs=4 bsums ignore -> 2
y = dec(struct.pack("<f", 0.5) + bytes([4] * 256) + bytes(32),
        "Q8_K", 256)
check(np.allclose(y, 2), "Q8_K known decode")
# IQ4_XS: d=0.01 ls=33 (dl=0.01) nibble idx8 -> 0.01
out = np.zeros((1, 136), dtype=np.uint8)
out[0, 0:2] = np.frombuffer(f16(0.01), dtype=np.uint8)
for ib in range(8):
    out[0, 4 + ib // 2] |= (33 & 0xF) << (4 * (ib % 2))
out[0, 2:4] = np.frombuffer(
    struct.pack("<H", sum(2 << (2 * ib) for ib in range(8))),
    dtype=np.uint8)
out[0, 8:] = 8 | (8 << 4)
y = dec(out.tobytes(), "IQ4_XS", 256)
check(np.allclose(y, 0.01, atol=1e-4), "IQ4_XS known decode")

# --- IQ grid known-value (index0, signs0) ---
# IQ2_XXS/XS/S: db=0.125 (d=1, scale0), grid0=8 -> 1.0
y = dec(f16(1) + bytes(64), "IQ2_XXS", 256)
check(np.allclose(y, 1.0), "IQ2_XXS known decode grid0")
y = dec(f16(1) + bytes(64) + bytes(8), "IQ2_XS", 256)
check(np.allclose(y, 1.0), "IQ2_XS known decode grid0")
y = dec(f16(1) + bytes(64) + bytes(8) + bytes(8), "IQ2_S", 256)
check(np.allclose(y, 1.0), "IQ2_S known decode grid0")
# IQ3_XXS: db=d*0.5*0.5=0.25, grid0=4 -> 1.0
y = dec(f16(1) + bytes(96), "IQ3_XXS", 256)
check(np.allclose(y, 1.0), "IQ3_XXS known decode grid0")
# IQ3_S: db=1, grid0=1 -> 1.0
y = dec(f16(1) + bytes(64) + bytes(8) + bytes(32) + bytes(4),
        "IQ3_S", 256)
check(np.allclose(y, 1.0), "IQ3_S known decode grid0")
# IQ1_S: dl=1, grid0=-1, delta=+0.125 -> -0.875
y = dec(f16(1) + bytes(32) + bytes(16), "IQ1_S", 256)
check(np.allclose(y, -0.875), "IQ1_S known decode grid0")
# IQ1_M: scale bits sajiye d=1.0, baki 0 -> -0.875
# scale_u16 = (sc0>>12)|((sc1>>8)&0xf0)|((sc2>>4)&0xf00)|(sc3&0xf000)
# f16 1.0 = 0x3c00: sc2 bits4-7=0xc (third nibble),
# sc3 top4=3; sub-scale bits 0 -> dl=1
sc = [0, 0, 0xC000, 0x3000]
raw = bytes(32) + bytes(16) + struct.pack("<4H", *sc)
y = dec(raw, "IQ1_M", 256)
check(np.allclose(y, -0.875), "IQ1_M known decode grid0")

# --- roundtrip error bound (editable sob) ---
print("\nroundtrip (randn*0.05, 16 block):")
for dtype in sorted(GQ.EDITABLE_QUANT):
    elems, nbytes = GQ.BLOCKS[dtype]
    x = (rng.randn(16, elems) * 0.05).astype(np.float32)
    raw = GQ.gguf_quant_encode(x, dtype)
    check(len(raw) == 16 * nbytes, f"{dtype} encode size")
    back = GQ.gguf_quant_decode(raw, dtype, x.shape)
    err = GQ.requant_error(x, dtype)
    # error bound sane: rmse std er 50% er niche (IQ1/TQ sobcheye
    # kharap, tao), max finite
    check(np.isfinite(back).all()
          and err["rmse"] < 0.5 * float(x.std())
          and err["max_abs_error"] < 0.25,
          f"{dtype} roundtrip rmse={err['rmse']:.5f} "
          f"max={err['max_abs_error']:.5f} lossy={err['lossy']}")
    print(f"  {dtype}: max={err['max_abs_error']:.5f} "
          f"mean={err['mean_abs_error']:.5f} "
          f"rmse={err['rmse']:.5f}")
# zero block exact
for dtype in sorted(GQ.EDITABLE_QUANT):
    elems, _ = GQ.BLOCKS[dtype]
    x = np.zeros((2, elems), dtype=np.float32)
    back = GQ.gguf_quant_decode(
        GQ.gguf_quant_encode(x, dtype), dtype, x.shape)
    check(np.allclose(back, 0, atol=1e-6), f"{dtype} zero exact")
# IQ grid + TQ edit ekhon chole (2026-12-28 fix)
for dtype in ("IQ2_XXS", "IQ3_S", "IQ1_M", "TQ1_0", "TQ2_0"):
    elems, _ = GQ.BLOCKS[dtype]
    back = GQ.gguf_quant_decode(
        GQ.gguf_quant_encode(
            np.zeros(elems, dtype=np.float32), dtype),
        dtype, (elems,))
    check(np.allclose(back, 0), f"{dtype} edit+decode chole")
check(GQ.gguf_quant_decode(bytes(54), "UNKNOWN_X", (256,))
      is None, "unknown dtype decode refuse (guess na)")

# --- GGUF file: inspect stats + lossy edit + refuse ---
def gguf_string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def make_gguf(path, tensors, meta):
    type_ids = {v[0]: k for k, v in WF.GGUF_TYPES.items()}
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, (vtype, v) in meta.items():
        out += gguf_string(k) + struct.pack("<I", vtype)
        if vtype == 8:
            out += gguf_string(v)
        elif vtype == 4:
            out += struct.pack("<I", v)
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


q4k_arr = (rng.randn(16, 256) * 0.05).astype(np.float32)
q5_arr = (rng.randn(16, 32) * 0.05).astype(np.float32)
gg_path = os.path.join(TMP, "quant.gguf")
make_gguf(gg_path, {
    "blk.0.attn_q.weight": ("Q4_K", [16, 256],
                            WF.gguf_encode(q4k_arr, "Q4_K")),
    "blk.0.attn_k.weight": ("Q5_0", [16, 32],
                            WF.gguf_encode(q5_arr, "Q5_0")),
    "blk.1.ffn_down.weight": ("IQ2_XXS", [16, 256],
                              (f16(0.01) + bytes(64)) * 16),
    "output_norm.weight": ("F32", [16],
                           WF.gguf_encode(np.ones(16), "F32")),
}, {"general.architecture": (8, "llama"),
    "general.alignment": (4, 32)})
rep = WF.inspect_universal(gg_path)
rows = {t["name"]: t for t in rep["tensors"]}
check(rows["blk.0.attn_q.weight"].get("mean") is not None
      and rows["blk.0.attn_q.weight"]["edit_lossy"] is True,
      "gguf Q4_K inspect stats + lossy label")
check(rows["blk.1.ffn_down.weight"].get("mean") is not None
      and rows["blk.1.ffn_down.weight"]["editable"] is True
      and rows["blk.1.ffn_down.weight"]["edit_lossy"] is True,
      "gguf IQ2_XXS inspect stats editable lossy")
# meaning decode quantized tensor e chole
import weight_meaning as WM  # noqa: E402
mrep = WM.decode_meaning(gg_path)
check(mrep["tensors_decoded"] == 4 and not mrep["skipped"],
      "meaning decode quantized sob tensor")
h0 = WF.sha256(gg_path)
out = os.path.join(TMP, "quant-edited.gguf")
res = WF.edit_universal(gg_path, {"ops": [
    {"op": "scale", "alpha": 0.5,
     "select": "blk.0.attn_q.weight"},
    {"op": "scale", "alpha": 2.0,
     "select": "blk.0.attn_k.weight"},
]}, out)
check(WF.sha256(gg_path) == h0, "gguf quant original unchanged")
diff = {d["name"]: d for d in res["diff"]}
check(diff["blk.0.attn_q.weight"]["lossy_requant"] is True
      and diff["blk.0.attn_q.weight"]["requant_max_abs_error"]
      < 0.02
      and diff["blk.0.attn_k.weight"]["lossy_requant"] is True,
      "edit result requant error bound report")
info = WF.parse(out)
by = {t["name"]: t for t in info["tensors"]}
back = WF.read_tensor(out, info, by["blk.0.attn_q.weight"])
check(np.allclose(back, q4k_arr * 0.5, atol=0.02),
      "gguf Q4_K scale edit approx (lossy)")
back5 = WF.read_tensor(out, info, by["blk.0.attn_k.weight"])
check(np.allclose(back5, q5_arr * 2, atol=0.02),
      "gguf Q5_0 scale edit approx (lossy)")
# IQ grid edit file level e chole, lossy bound shoho
res_iq = WF.edit_universal(gg_path, {"ops": [
    {"op": "scale", "alpha": 2.0,
     "select": "blk.1.ffn_down.weight"}]},
    os.path.join(TMP, "iq-edited.gguf"))
check(res_iq["diff"][0]["lossy_requant"] is True,
      "gguf IQ grid edit lossy bound")

print(f"\nALL PASS ({PASS} check)")
