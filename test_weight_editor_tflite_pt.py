#!/usr/bin/env python3
"""TFLite + PyTorch zip static tests: haate banano flatbuffer
fixture + haate banano torch zip pickle (malicious shoho --
execute hobe na proof) + workspace e real .tflite thakle seta.
Run: python kit/test_weight_editor_tflite_pt.py
"""
import hashlib
import os
import struct
import sys
import tempfile
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_formats as WF  # noqa: E402

_base = os.environ.get("WEIGHT_EDITOR_TEST_TMP") or None
TMP = tempfile.mkdtemp(prefix="weight-editor-tflite-pt-", dir=_base)
rng = np.random.RandomState(7)


def check(cond, msg):
    assert cond, msg
    print("PASS", msg)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ---------- minimal flatbuffer builder (fixture only) ----------
# Forward layout: vtable, table (uoffset placeholder), children.
# Uoffset shobshomoy shamne point kore bole patch kora jay.
class FBBuilder:
    def __init__(self):
        self.buf = bytearray(b"\x00\x00\x00\x00TFL3")

    def align(self, n):
        while len(self.buf) % n:
            self.buf.append(0)

    def string(self, s):
        self.align(4)
        pos = len(self.buf)
        b = s.encode()
        self.buf += struct.pack("<I", len(b)) + b + b"\x00"
        return pos

    def vec_scalars(self, fmt, vals):
        size = struct.calcsize(fmt)
        self.align(max(4, size))
        pos = len(self.buf)
        self.buf += struct.pack("<I", len(vals))
        for v in vals:
            self.buf += struct.pack(fmt, v)
        return pos

    def vec_bytes(self, raw):
        self.align(4)
        pos = len(self.buf)
        self.buf += struct.pack("<I", len(raw)) + raw
        return pos

    def vec_offsets(self, child_fns):
        self.align(4)
        pos = len(self.buf)
        self.buf += struct.pack("<I", len(child_fns))
        slots = []
        for _ in child_fns:
            slots.append(len(self.buf))
            self.buf += b"\x00\x00\x00\x00"
        for slot, fn in zip(slots, child_fns):
            target = fn()
            struct.pack_into("<I", self.buf, slot, target - slot)
        return pos

    def table(self, fields):
        """fields: [(fid, kind, value)] kind: fmt string scalar,
        ba ('off', callable) child object."""
        # inline layout: boro alignment age
        sizes = []
        for fid, kind, val in fields:
            if kind == "off":
                sizes.append((fid, kind, val, 4, 4))
            else:
                sz = struct.calcsize(kind)
                sizes.append((fid, kind, val, sz, sz))
        order = sorted(sizes, key=lambda x: -x[4])
        offsets, cursor = {}, 4  # soffset
        for fid, kind, val, sz, al in order:
            cursor = (cursor + al - 1) // al * al
            offsets[fid] = cursor
            cursor += sz
        obj_len = cursor
        max_fid = max(fid for fid, *_ in fields)
        self.align(2)
        vtable = len(self.buf)
        self.buf += struct.pack("<HH", 4 + 2 * (max_fid + 1),
                                obj_len)
        for fid in range(max_fid + 1):
            self.buf += struct.pack("<H", offsets.get(fid, 0))
        self.align(8 if any(al == 8 for *_, al in sizes) else 4)
        table = len(self.buf)
        self.buf += struct.pack("<i", table - vtable)
        self.buf += b"\x00" * (obj_len - 4)
        child_slots = []
        for fid, kind, val, sz, al in sizes:
            pos = table + offsets[fid]
            if kind == "off":
                child_slots.append((pos, val))
            else:
                struct.pack_into(kind, self.buf, pos, val)
        for pos, fn in child_slots:
            target = fn()
            struct.pack_into("<I", self.buf, pos, target - pos)
        return table

    def finish(self, root_fn):
        root = root_fn()
        struct.pack_into("<I", self.buf, 0, root)
        return bytes(self.buf)


def tflite_fixture():
    w = rng.randn(2, 3).astype(np.float32)          # buffer 1
    bias = rng.randn(3).astype(np.float16)          # buffer 2
    q = np.array([[10, -20, 30], [40, 50, -60]],
                 dtype=np.int8)                     # buffer 3
    shared = rng.randn(4).astype(np.float32)        # buffer 4 x2
    fb = FBBuilder()

    def buffer(raw):
        if raw is None:
            return lambda: fb.table([(0, "off",
                                      lambda: fb.vec_bytes(b""))])
        return lambda: fb.table(
            [(0, "off", lambda r=raw: fb.vec_bytes(r))])

    def quant():
        return fb.table([
            (2, "off", lambda: fb.vec_scalars("<f", [0.05, 0.1])),
            (3, "off", lambda: fb.vec_scalars("<q", [1, -2])),
            (6, "<i", 0)])

    def tensor(shape, type_id, buf, name, quant_=False):
        fields = [(0, "off",
                   lambda: fb.vec_scalars("<i", shape)),
                  (1, "<B", type_id), (2, "<I", buf),
                  (3, "off", lambda: fb.string(name))]
        if quant_:
            fields.append((4, "off", quant))
        return lambda: fb.table(fields)

    def subgraph():
        return fb.table([
            (0, "off", lambda: fb.vec_offsets([
                tensor([1, 4], 0, 0, "input"),
                tensor([2, 3], 0, 1, "layers.0.weight"),
                tensor([3], 1, 2, "layers.0.bias"),
                tensor([2, 3], 9, 3, "layers.1.weight", True),
                tensor([4], 0, 4, "shared.a"),
                tensor([4], 0, 4, "shared.b"),
                tensor([1, 4], 0, 0, "output"),
            ])),
            (1, "off", lambda: fb.vec_scalars("<i", [0])),
            (2, "off", lambda: fb.vec_scalars("<i", [6])),
            (3, "off", lambda: fb.vec_offsets([
                lambda: fb.table([(0, "<I", 0)])])),
            (4, "off", lambda: fb.string("main")),
        ])

    def model():
        return fb.table([
            (0, "<I", 3),
            (1, "off", lambda: fb.vec_offsets([
                lambda: fb.table([(3, "<i", 9)])])),
            (2, "off", lambda: fb.vec_offsets([subgraph])),
            (3, "off", lambda: fb.string("synthetic-test")),
            (4, "off", lambda: fb.vec_offsets([
                buffer(None),
                buffer(w.astype("<f4").tobytes()),
                buffer(bias.astype("<f2").tobytes()),
                buffer(q.tobytes()),
                buffer(shared.astype("<f4").tobytes()),
            ])),
        ])

    return fb.finish(model), w, bias, q


data, w, bias, q = tflite_fixture()
tfl_path = os.path.join(TMP, "tiny.tflite")
open(tfl_path, "wb").write(data)
check(WF.detect_format(tfl_path) == "tflite", "detect tflite TFL3")
rep = WF.inspect_universal(tfl_path)
by = {t["name"]: t for t in rep["tensors"]}
check(rep["params"] == 6 + 3 + 6 + 4 + 4
      and rep["metadata"]["constant_params"] == 23
      and rep["metadata"]["activation_tensors"] == 2
      and rep["metadata"]["subgraphs"][0]["operators"] == 1,
      "tflite inspect params/subgraph/activation alada")
check(by["layers.0.weight"]["editable"]
      and by["layers.0.bias"]["editable"]
      and by["layers.0.bias"]["dtype"] == "F16",
      "tflite float/f16 constant editable")
check(by["layers.1.weight"]["quantized"]
      and by["layers.1.weight"]["editable"]
      and by["layers.1.weight"]["edit_lossy"]
      and np.allclose(
          by["layers.1.weight"]["quantization"]["scale"],
          [0.05, 0.1])
      and by["layers.1.weight"]["quantization"]["zero_point"]
      == [1, -2]
      and "edit_refuse_reason" not in by["layers.1.weight"],
      "tflite quantized inspect scale/zp + lossy editable")
check(not by["input"]["editable"]
      and "activation" in by["input"]["edit_refuse_reason"]
      and not by["shared.a"]["editable"]
      and "share" in by["shared.a"]["edit_refuse_reason"],
      "tflite activation + shared buffer refuse")
info = WF.parse(tfl_path)
tmap = {t["name"]: t for t in info["tensors"]}
check(np.allclose(WF.read_tensor(tfl_path, info,
                                 tmap["layers.0.weight"]), w),
      "tflite float decode exact")
# per-channel dequant: row0 (q-1)*0.05, row1 (q+2)*0.1
expect_q = np.stack([(q[0].astype(float) - 1) * 0.05,
                     (q[1].astype(float) + 2) * 0.1])
check(np.allclose(WF.read_tensor(tfl_path, info,
                                 tmap["layers.1.weight"]),
                  expect_q, atol=1e-6),
      "tflite int8 per-channel dequant read exact")

before = sha(tfl_path)
out = os.path.join(TMP, "tiny-edited.tflite")
res = WF.edit_universal(tfl_path, {"ops": [
    {"op": "scale", "alpha": 2.0,
     "select": "layers.0.weight"}]}, out)
check(sha(tfl_path) == before and res["original_unchanged"],
      "tflite original unchanged")
info2 = WF.parse(out)
tmap2 = {t["name"]: t for t in info2["tensors"]}
check(np.allclose(WF.read_tensor(out, info2,
                                 tmap2["layers.0.weight"]),
                  w * 2),
      "tflite edit buffer patch exact")
check(np.allclose(
    WF.read_tensor(out, info2, tmap2["layers.0.bias"]),
    bias.astype(np.float32)),
    "tflite unedited tensor preserved")
raw_a, raw_b = open(tfl_path, "rb").read(), open(out, "rb").read()
diff = [i for i in range(len(raw_a)) if raw_a[i] != raw_b[i]]
t0 = tmap["layers.0.weight"]
check(len(raw_a) == len(raw_b) and diff and all(
    t0["file_offset"] <= i < t0["file_offset"] + t0["bytes"]
    for i in diff),
    "tflite shudhu target buffer bytes bodleche, baki byte same")
for sel, why in (("input", "activation"),
                 ("shared.a", "shared")):
    try:
        WF.edit_universal(tfl_path, {"ops": [
            {"op": "zero", "select": sel}]},
            os.path.join(TMP, f"bad-{why}.tflite"))
        raise AssertionError(f"{why} edit refuse hoy nai")
    except ValueError as e:
        check("refuse" in str(e), f"tflite {why} edit honest refuse")

# ---------- PyTorch zip: haate pickle opcode ----------
def p_global(mod, name):
    return b"c" + mod.encode() + b"\n" + name.encode() + b"\n"


def p_str(s):
    b = s.encode()
    return b"X" + struct.pack("<I", len(b)) + b


def p_int(n):
    return b"J" + struct.pack("<i", n)


def p_tuple(items):
    return b"(" + b"".join(items) + b"t"


def p_storage(stype, key, numel):
    pid = p_tuple([p_str("storage"),
                   p_global("torch", stype),
                   p_str(key), p_str("cpu"), p_int(numel)])
    return pid + b"Q"  # BINPERSID


def p_tensor(stype, key, numel, offset, shape, stride):
    args = p_tuple([
        p_storage(stype, key, numel), p_int(offset),
        p_tuple([p_int(d) for d in shape]),
        p_tuple([p_int(d) for d in stride]),
        b"\x89",  # NEWFALSE
        p_global("collections", "OrderedDict") + b")" + b"R",
    ])
    return p_global("torch._utils", "_rebuild_tensor_v2") \
        + args + b"R"


def p_state_dict(pairs):
    body = b"".join(p_str(k) + v for k, v in pairs)
    return (b"\x80\x02" + p_global("collections", "OrderedDict")
            + b")" + b"R" + b"(" + body + b"u" + b".")


w1 = rng.randn(2, 3).astype(np.float32)
b1 = rng.randn(3).astype(np.float32)
h1 = rng.randn(2, 2).astype(np.float16)
# w+b ek-i storage e non-overlap (offset 0 ar 6), head alada
# half storage, parameter wrapper shoho
param = p_global("torch._utils", "_rebuild_parameter") + \
    p_tuple([p_tensor("HalfStorage", "1", 4, 0, [2, 2], [2, 1]),
             b"\x89", b"N"]) + b"R"
pkl = p_state_dict([
    ("layers.0.weight",
     p_tensor("FloatStorage", "0", 9, 0, [2, 3], [3, 1])),
    ("layers.0.bias",
     p_tensor("FloatStorage", "0", 9, 6, [3], [1])),
    ("lm_head.weight", param),
])
pt_path = os.path.join(TMP, "model.pt")
with zipfile.ZipFile(pt_path, "w",
                     zipfile.ZIP_STORED) as z:
    z.writestr("archive/data.pkl", pkl)
    z.writestr("archive/data/0",
               np.concatenate([w1.ravel(), b1]).astype("<f4")
               .tobytes())
    z.writestr("archive/data/1", h1.astype("<f2").tobytes())
    z.writestr("archive/version", "3")
    z.writestr("archive/byteorder", "little")
check(WF.detect_format(pt_path) == "pytorch-bin-zip",
      "detect pytorch .pt zip")
rep = WF.inspect_universal(pt_path)
by = {t["name"]: t for t in rep["tensors"]}
check(rep["params_known"] and rep["params"] == 6 + 3 + 4
      and by["layers.0.weight"]["shape"] == [2, 3]
      and by["lm_head.weight"]["dtype"] == "F16"
      and all(t["editable"] for t in rep["tensors"]),
      "pytorch static map proof: name/shape/dtype/params known")
info = WF.parse(pt_path)
tmap = {t["name"]: t for t in info["tensors"]}
check(np.allclose(WF.read_tensor(pt_path, info,
                                 tmap["layers.0.bias"]), b1),
      "pytorch storage offset decode exact (shared storage)")
before = sha(pt_path)
out_pt = os.path.join(TMP, "model-edited.pt")
res = WF.edit_universal(pt_path, {"ops": [
    {"op": "scale", "alpha": 3.0,
     "select": "layers.0.weight"}]}, out_pt)
check(sha(pt_path) == before
      and res["patched_entries"] == ["archive/data/0"],
      "pytorch original unchanged, patched entry exact")
info2 = WF.parse(out_pt)
tmap2 = {t["name"]: t for t in info2["tensors"]}
check(np.allclose(WF.read_tensor(out_pt, info2,
                                 tmap2["layers.0.weight"]),
                  w1 * 3)
      and np.allclose(WF.read_tensor(out_pt, info2,
                                     tmap2["layers.0.bias"]),
                      b1)
      and np.allclose(WF.read_tensor(out_pt, info2,
                                     tmap2["lm_head.weight"]),
                      h1.astype(np.float32)),
      "pytorch storage patch exact, baki tensor preserved")
with zipfile.ZipFile(pt_path) as za, \
        zipfile.ZipFile(out_pt) as zb:
    check(za.read("archive/data.pkl")
          == zb.read("archive/data.pkl")
          and za.read("archive/data/1")
          == zb.read("archive/data/1"),
          "pytorch data.pkl + unedited entry byte-identical")

# cross-format: pytorch source -> tflite target blend
out_x = os.path.join(TMP, "tiny-blend.tflite")
WF.edit_universal(tfl_path, {"ops": [
    {"op": "replace", "select": "layers.0.weight",
     "source": pt_path}]}, out_x)
info_x = WF.parse(out_x)
check(np.allclose(WF.read_tensor(
    out_x, info_x,
    {t["name"]: t for t in info_x["tensors"]}
    ["layers.0.weight"]), w1),
    "cross-format pytorch -> tflite replace")

# stride non-contiguous: inspect known, edit refuse
pkl_nc = p_state_dict([("w", p_tensor(
    "FloatStorage", "0", 6, 0, [2, 3], [1, 2]))])
nc_path = os.path.join(TMP, "nc.pt")
with zipfile.ZipFile(nc_path, "w") as z:
    z.writestr("archive/data.pkl", pkl_nc)
    z.writestr("archive/data/0", w1.astype("<f4").tobytes())
    z.writestr("archive/byteorder", "little")
rep = WF.inspect_universal(nc_path)
check(rep["params_known"] and not rep["tensors"][0]["editable"]
      and "stride" in rep["tensors"][0]["edit_refuse_reason"],
      "pytorch non-contiguous stride inspect known edit refuse")

# overlap/tied: dutui refuse
pkl_ov = p_state_dict([
    ("a", p_tensor("FloatStorage", "0", 6, 0, [2, 3], [3, 1])),
    ("b", p_tensor("FloatStorage", "0", 6, 0, [2, 3], [3, 1]))])
ov_path = os.path.join(TMP, "overlap.pt")
with zipfile.ZipFile(ov_path, "w") as z:
    z.writestr("archive/data.pkl", pkl_ov)
    z.writestr("archive/data/0", w1.astype("<f4").tobytes())
    z.writestr("archive/byteorder", "little")
rep = WF.inspect_universal(ov_path)
check(all(not t["editable"] for t in rep["tensors"])
      and "overlap" in rep["tensors"][0]["edit_refuse_reason"],
      "pytorch tied/overlap storage edit refuse")

# untyped storage: dtype proof nai -> recognised-only
pkl_un = p_state_dict([("w", p_tensor(
    "UntypedStorage", "0", 24, 0, [2, 3], [3, 1]))])
un_path = os.path.join(TMP, "untyped.pt")
with zipfile.ZipFile(un_path, "w") as z:
    z.writestr("archive/data.pkl", pkl_un)
    z.writestr("archive/data/0", w1.astype("<f4").tobytes())
    z.writestr("archive/byteorder", "little")
rep = WF.inspect_universal(un_path)
check(rep["params_known"] is False
      and rep["metadata"]["tensor_candidates"][0]["name"] == "w",
      "pytorch untyped storage candidate-only, params unknown")
try:
    WF.edit_universal(un_path, {"ops": [
        {"op": "zero", "select": "*"}]},
        os.path.join(TMP, "bad-un.pt"))
    raise AssertionError("untyped edit refuse hoy nai")
except ValueError as e:
    check("refuse" in str(e) and "dtype" in str(e),
          "pytorch untyped edit refuse exact karon")

# numel mismatch: proof fail
pkl_mm = p_state_dict([("w", p_tensor(
    "FloatStorage", "0", 99, 0, [2, 3], [3, 1]))])
mm_path = os.path.join(TMP, "mismatch.pt")
with zipfile.ZipFile(mm_path, "w") as z:
    z.writestr("archive/data.pkl", pkl_mm)
    z.writestr("archive/data/0", w1.astype("<f4").tobytes())
    z.writestr("archive/byteorder", "little")
rep = WF.inspect_universal(mm_path)
check(rep["params_known"] is False
      and "numel" in rep["metadata"]["static_map"],
      "pytorch numel mismatch proof fail honest")

# malicious pickle: execute hobe na, recognised-only
marker = os.path.join(TMP, "PWNED")
evil = (b"cos\nsystem\np0\n(Vtouch " + marker.encode()
        + b"\np1\ntp2\nRp3\n.")
evil_path = os.path.join(TMP, "evil.pt")
with zipfile.ZipFile(evil_path, "w") as z:
    z.writestr("archive/data.pkl", evil)
    z.writestr("archive/data/0", w1.astype("<f4").tobytes())
    z.writestr("archive/byteorder", "little")
rep = WF.inspect_universal(evil_path)
check(rep["params_known"] is False
      and not os.path.exists(marker),
      "pytorch malicious pickle EXECUTE hoy nai")
try:
    WF.edit_universal(evil_path, {"ops": [
        {"op": "zero", "select": "*"}]},
        os.path.join(TMP, "bad-evil.pt"))
    raise AssertionError("evil edit refuse hoy nai")
except ValueError as e:
    check("refuse" in str(e) and not os.path.exists(marker),
          "pytorch malicious edit refuse, marker nai")

# legacy pickle: candidate map, edit refuse, execute na
legacy = os.path.join(TMP, "legacy.pt")
open(legacy, "wb").write(pkl)
rep = WF.inspect_universal(legacy)
check(rep["format"] == "pytorch-bin-pickle"
      and rep["params_known"] is False
      and len(rep["metadata"]["tensor_candidates"]) == 3,
      "legacy pickle static candidate map, params unknown")

# ---------- real .tflite workspace e thakle ----------
real = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "..", "..", "claude-code-skills",
    "Vibha-Ramprakash_claude-video-effects", "models",
    "selfie_segmenter.tflite"))
if os.path.isfile(real):
    rep = WF.inspect_universal(real)
    check(rep["format"] == "tflite" and rep["params"] > 0
          and rep["metadata"]["editable_tensors"] > 0,
          f"real tflite inspect params={rep['params']} "
          f"tensors={rep['tensor_count']} "
          f"editable={rep['metadata']['editable_tensors']}")
    first = next(t for t in rep["tensors"] if t["editable"])
    before = sha(real)
    out_real = os.path.join(TMP, "real-edited.tflite")
    WF.edit_universal(real, {"ops": [
        {"op": "scale", "alpha": 1.0,
         "select": first["name"]}]}, out_real)
    check(sha(real) == before
          and open(real, "rb").read()
          == open(out_real, "rb").read(),
          "real tflite scale1.0 copy byte-identical, "
          "original unchanged")
else:
    print("SKIP real tflite nai, synthetic-only proof")

print("ALL TFLITE/PT TESTS PASS", TMP)
