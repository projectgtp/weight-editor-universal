#!/usr/bin/env python3
"""Quant fix tests (2026-12-28): IQ grid nearest-grid edit,
TQ1_0/TQ2_0/PTQ1_0 decode+edit, TFLite int8/uint8 requant,
weighted scale search RMSE age-pore (baseline number hardcode,
age min/max encoder randn*0.05 seed11 16 block).
Run: python kit/test_weight_editor_fix_quant.py"""
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_quant as GQ  # noqa: E402
import weight_formats as WF  # noqa: E402

TMP = tempfile.mkdtemp(prefix="fix-quant-test-")
PASS = 0


def check(cond, msg):
    global PASS
    assert cond, msg
    PASS += 1
    print("PASS", msg)


def f16(v):
    return np.float32(v).astype("<f2").tobytes()


# --- TQ known-value decode (ggml layout haate) ---
# TQ2_0: qs byte 0b11100100 -> trit -1,0,1,2-1=1 pattern
# l0: q=0->-d, l1: q=1->0, l2: q=2->d, l3: q=3->2d; d=0.5
y = GQ.gguf_quant_decode(bytes([0b11100100] * 64) + f16(0.5),
                         "TQ2_0", (256,))
check(np.allclose(y[:32], -0.5) and np.allclose(y[32:64], 0)
      and np.allclose(y[64:96], 0.5)
      and np.allclose(y[96:128], 1.0),
      "TQ2_0 known decode")
# TQ1_0: sob trit +1 (xi=2): byte=(242*256+242)//243=255,
# qh trit +1 x4: q=(80*3*256+242)//243=253; d=0.25 -> 0.25
y = GQ.gguf_quant_decode(bytes([255] * 48) + bytes([253] * 4)
                         + f16(0.25), "TQ1_0", (256,))
check(np.allclose(y, 0.25), "TQ1_0 known decode all +1")
# sob trit 0 (xi=1): byte=(121*256+242)//243=128, qh=(40*3*256+242)//243=127
y = GQ.gguf_quant_decode(bytes([128] * 48) + bytes([127] * 4)
                         + f16(0.25), "TQ1_0", (256,))
check(np.allclose(y, 0), "TQ1_0 known decode all 0")
# PTQ1_0 same byte pattern, 128 elem
y = GQ.gguf_quant_decode(bytes([255] * 24) + bytes([253] * 2)
                         + f16(0.25), "PTQ1_0", (128,))
check(np.allclose(y, 0.25), "PTQ1_0 known decode all +1")
# ternary exact pattern encode: -1,0,1 repeat, d=1 trit exact
for dtype, elems in (("TQ1_0", 256), ("TQ2_0", 256),
                     ("PTQ1_0", 128)):
    x = np.tile(np.array([-1., 0., 1.], dtype=np.float32),
                elems // 3 + 1)[:elems].reshape(1, elems)
    back = GQ.gguf_quant_decode(
        GQ.gguf_quant_encode(x, dtype), dtype, x.shape)
    check(np.allclose(back, x, atol=1e-6),
          f"{dtype} ternary pattern exact roundtrip")

# --- sob type roundtrip + zero + RMSE bound ---
BASELINE_RMSE = {  # age min/max encoder, seed11 randn*0.05
    "IQ4_NL": 0.003894, "IQ4_XS": 0.004105, "Q2_K": 0.016211,
    "Q3_K": 0.008693, "Q4_0": 0.004247, "Q4_1": 0.003709,
    "Q4_K": 0.003832, "Q5_0": 0.002133, "Q5_1": 0.001772,
    "Q5_K": 0.001881, "Q6_K": 0.000939, "Q8_0": 0.000245,
    "Q8_1": 0.000245, "Q8_K": 0.000341,
}
print("\nroundtrip randn*0.05 seed11 16 block:")
for dtype in sorted(GQ.BLOCKS):
    rng = np.random.RandomState(11)
    elems, nbytes = GQ.BLOCKS[dtype]
    x = (rng.randn(16, elems) * 0.05).astype(np.float32)
    raw = GQ.gguf_quant_encode(x, dtype)
    err = GQ.requant_error(x, dtype)
    check(len(raw) == 16 * nbytes and err["lossy"]
          and np.isfinite(err["rmse"]),
          f"{dtype} encode size + lossy label")
    # bound: rmse std er 50% niche (IQ1/TQ sobcheye kharap)
    check(err["rmse"] < 0.5 * float(x.std()),
          f"{dtype} rmse={err['rmse']:.6f} sane bound")
    if dtype in BASELINE_RMSE:
        check(err["rmse"] < BASELINE_RMSE[dtype],
              f"{dtype} weighted rmse {err['rmse']:.6f} < "
              f"age {BASELINE_RMSE[dtype]:.6f}")
    print(f"  {dtype}: rmse={err['rmse']:.6f} "
          f"max={err['max_abs_error']:.5f}"
          + (f" age={BASELINE_RMSE[dtype]:.6f}"
             if dtype in BASELINE_RMSE else " (age refuse)"))
    z = np.zeros((2, elems), dtype=np.float32)
    back = GQ.gguf_quant_decode(
        GQ.gguf_quant_encode(z, dtype), dtype, z.shape)
    check(np.allclose(back, 0, atol=1e-6), f"{dtype} zero exact")
check(not GQ.DECODE_ONLY, "DECODE_ONLY khali, sob edit chole")

# --- GGUF file IQ+TQ edit + original safe ---
def gguf_string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def make_gguf(path, tensors):
    type_ids = {v[0]: k for k, v in WF.GGUF_TYPES.items()}
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), 1)
    out += gguf_string("general.alignment") \
        + struct.pack("<II", 4, 32)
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
    open(path, "wb").write(out)


rng = np.random.RandomState(7)
iq_arr = (rng.randn(4, 256) * 0.05).astype(np.float32)
tq_arr = (rng.randn(4, 256) * 0.05).astype(np.float32)
gg_path = os.path.join(TMP, "iq-tq.gguf")
make_gguf(gg_path, {
    "blk.0.ffn_down.weight": ("IQ2_XXS", [4, 256],
                              WF.gguf_encode(iq_arr, "IQ2_XXS")),
    "blk.1.ffn_down.weight": ("TQ1_0", [4, 256],
                              WF.gguf_encode(tq_arr, "TQ1_0")),
    "blk.2.ffn_down.weight": ("PTQ1_0", [4, 128],
                              WF.gguf_encode(
                                  tq_arr[:, :128], "PTQ1_0")),
})
rep = WF.inspect_universal(gg_path)
rows = {t["name"]: t for t in rep["tensors"]}
check(all(t["editable"] and t["edit_lossy"]
          and t.get("mean") is not None
          for t in rows.values()),
      "gguf IQ/TQ/PTQ inspect editable+lossy+stats")
h0 = WF.sha256(gg_path)
out = os.path.join(TMP, "iq-tq-edited.gguf")
res = WF.edit_universal(gg_path, {"ops": [
    {"op": "scale", "alpha": 0.5,
     "select": "blk.0.ffn_down.weight"},
    {"op": "scale", "alpha": 2.0,
     "select": "blk.1.ffn_down.weight"},
]}, out)
check(WF.sha256(gg_path) == h0, "gguf IQ/TQ original unchanged")
diff = {d["name"]: d for d in res["diff"]}
check(all(d["lossy_requant"] and d["requant_rmse"] >= 0
          for d in diff.values())
      and diff["blk.0.ffn_down.weight"]["requant_rmse"] > 0,
      "gguf IQ/TQ edit requant error bound report")
info = WF.parse(out)
by = {t["name"]: t for t in info["tensors"]}
back = WF.read_tensor(out, info, by["blk.0.ffn_down.weight"])
check(np.abs(back - iq_arr * 0.5).mean() < 0.01,
      "gguf IQ2_XXS scale edit approx (lossy)")
back = WF.read_tensor(out, info, by["blk.1.ffn_down.weight"])
check(np.abs(back - tq_arr * 2).mean() < 0.045,
      "gguf TQ1_0 scale edit approx (lossy)")

# --- TFLite quant requant (fixture builder reuse) ---
_src = open(os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "test_weight_editor_tflite_pt.py")).read()
exec(_src[_src.index("# ---------- minimal flatbuffer"):
          _src.index("data, w, bias, q = tflite_fixture()")])
data, w, bias, q = tflite_fixture()
tfl_path = os.path.join(TMP, "quant.tflite")
open(tfl_path, "wb").write(data)
rep = WF.inspect_universal(tfl_path)
by = {t["name"]: t for t in rep["tensors"]}
check(by["layers.1.weight"]["editable"]
      and by["layers.1.weight"]["edit_lossy"],
      "tflite int8 per-channel editable+lossy")
h0 = WF.sha256(tfl_path)
out = os.path.join(TMP, "quant-edited.tflite")
res = WF.edit_universal(tfl_path, {"ops": [
    {"op": "scale", "alpha": 0.5,
     "select": "layers.1.weight"}]}, out)
check(WF.sha256(tfl_path) == h0, "tflite quant original unchanged")
d = res["diff"][0]
check(d["lossy_requant"] and d["requant_max_abs_error"] <= 0.05,
      f"tflite requant error bound max={d['requant_max_abs_error']}")
info = WF.parse(out)
tmap = {t["name"]: t for t in info["tensors"]}
expect_q = np.stack([(q[0].astype(float) - 1) * 0.05,
                     (q[1].astype(float) + 2) * 0.1])
back = WF.read_tensor(out, info, tmap["layers.1.weight"])
check(np.allclose(back, expect_q * 0.5, atol=0.051),
      "tflite int8 per-channel scale edit approx, scale/zp same")
# clipping: boro scale -> clip, error bound boro report
out2 = os.path.join(TMP, "quant-clip.tflite")
res2 = WF.edit_universal(tfl_path, {"ops": [
    {"op": "scale", "alpha": 100.0,
     "select": "layers.1.weight"}]}, out2)
check(res2["diff"][0]["requant_max_abs_error"] > 1.0,
      "tflite clipping error bound honest boro")
# uint8 per-tensor direct API
t_u8 = {"dtype": "U8", "shape": [4],
        "quantization": {"scale": [0.1], "zero_point": [128],
                         "quantized_dimension": 0}}
raw = WF._tflite_quant_encode(
    np.array([-12.8, 0.0, 1.0, 99.0], dtype=np.float32), t_u8)
check(list(np.frombuffer(raw, dtype=np.uint8))
      == [0, 128, 138, 255],
      "tflite uint8 per-tensor encode clip exact")
back = WF._tflite_dequant_raw(raw, t_u8)
check(np.allclose(back, [-12.8, 0.0, 1.0, 12.7], atol=1e-5),
      "tflite uint8 dequant exact")
# invalid quant refuse reason
ok, why = WF._tflite_quant_check(
    "I16", [4], {"scale": [0.1], "zero_point": [0],
                 "quantized_dimension": 0})
check(not ok and "int8/uint8" in why,
      "tflite int16 quant honest refuse")
ok, why = WF._tflite_quant_check(
    "I8", [2, 3], {"scale": [0.1, 0.2, 0.3],
                   "zero_point": [0, 0, 0],
                   "quantized_dimension": 0})
check(not ok and "mile na" in why,
      "tflite per-channel scale mismatch refuse")

print(f"\nALL PASS ({PASS} check)")
