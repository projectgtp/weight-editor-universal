#!/usr/bin/env python3
"""Universal weight-file formats: safetensors (+sharded index) /
GGUF / CCAI / ONNX (+external-data) / .npz / TFLite /
raw-bin+manifest / PyTorch .pt/.bin zip (static pickle
analysis e mapping proof hole edit, na hole recognised-only).

Auto-discover by magic/header (extension na). Pure python+numpy,
no safetensors/gguf/onnx/torch package lage na. ONNX protobuf
wire format haate parse/rebuild hoy (unknown field preserve);
external-data file model er pashe thakle read-only resolve hoy
(model dir er baire path refuse), edit output self-contained
(embedded) hoy. .npz = zip of .npy, npy header haate parse,
allow_pickle=False er soman -- object array refuse, pickle
kokhono chole na. Sharded safetensors index.json diye shard
map discover hoy, edit copied shard set e. TFLite flatbuffer
haate parse, float constant buffer patch, int8/uint8
quantized per-tensor/per-channel LOSSY requant edit
(scale/zp oporibortito, error bound report).
PyTorch pickle KOKHONO execute/unpickle hoy na -- static
opcode analysis e tensor->storage proof exact holei edit.
Raw .bin er nijer header nai, tai
sidecar JSON manifest chara refuse.

- inspect: metadata/config, tensor name/shape/dtype/params/
  offset, generic role+group inference (HF llama/qwen/gpt2,
  ggml blk.N, ChromaMind layers.N sob naming), stats jekhane
  decode sombhob.
- edit: recipe ops (blend_toward/amplify/replace/scale/zero,
  select glob, alpha) jekono format e, cross-format source o
  chole jodi tensor name+shape mile. Output notun file, original
  hash verify unchanged. GGUF/CCAI byte-copy patch (unedited
  ongsho byte-identical), safetensors raw bytes preserve.
- Quantized GGUF (gguf_quant.py): legacy Q4_0/Q4_1/Q5_0/
  Q5_1/Q8_0/Q8_1, K Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K,
  IQ4_NL/IQ4_XS, IQ grid (IQ2_XXS/XS/S, IQ3_XXS/S,
  IQ1_S/M nearest-grid), ternary TQ1_0/TQ2_0/PTQ1_0 --
  sob dequant + LOSSY requant edit (weighted scale search,
  error bound edit result e max/mean/rmse). Unknown type
  decode/edit refuse, guess na.
"""
import ast
import fnmatch
import hashlib
import json
import math
import os
import pickletools
import re
import shutil
import struct
import zipfile

import numpy as np

try:
    import gguf_quant as _GQ
except ImportError:  # package hishebe import hole
    from . import gguf_quant as _GQ

# ---------------- generic role/group inference ----------------

def infer_group_role(name):
    n = name.lower()
    m = re.search(r"(?:layers?|blk|blocks?|h)\.(\d+)\.", n)
    layer = int(m.group(1)) if m else None
    if any(k in n for k in ("embed_tokens", "token_embd", "wte",
                            "tokemb", "word_embeddings",
                            "embeddings.word")):
        return "embedding", "token embedding: shobdo/token er mane"
    if layer is None and (any(k in n for k in (
            "lm_head", "headb", "final_logits"))
            or n in ("output", "output.weight")):
        return "lm_head", "output head: sesh e token bachai"
    if "pos" in n and "emb" in n:
        return "position", "position embedding: jaygar tothyo"
    if any(k in n for k in ("attn", "attention", "q_proj", "k_proj",
                            "v_proj", "o_proj", "qkvw", "projw",
                            "c_attn", "c_proj", "wq", "wk", "wv",
                            "wo", "self_attn")):
        kind, role = "attn", "attention: konta kar dike takabe, copy/bind"
    elif any(k in n for k in ("mlp", "ffn", "gate", "upw", "downw",
                              "gate_proj", "up_proj", "down_proj",
                              "c_fc", "fc1", "fc2", "feed_forward")):
        kind, role = "mlp", "MLP/feed-forward: feature + knowledge storage"
    elif any(k in n for k in ("norm", "ln_", "rms", "layernorm",
                              "finalrms")):
        kind, role = "norm", "normalization scale: signal size thik"
    else:
        kind, role = "other", "unknown part (name diye bujha jay nai)"
    if layer is not None:
        return f"layer{layer}.{kind}", role
    return kind, role


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def same_path(a, b):
    """Duto path ek-i file kina: symlink/hardlink shoho.
    abspath compare symlink diye bypass hoto (out symlink ->
    model hole original overwrite hoye jeto, hash check pore
    dhora porto kintu tokhon file sesh). realpath + samefile
    (hardlink) dutoi lage."""
    if not a or not b:
        return False
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    try:
        return os.path.exists(a) and os.path.exists(b) \
            and os.path.samefile(a, b)
    except OSError:
        return False


def guard_report_paths(outputs, inputs):
    """--json/--md/--brief jeno model/source/out/recipe file
    overwrite na kore (inspect read-only bole --json MODEL
    dile model-i json hoye jeto). Symlink/hardlink shoho.
    Duto report output ek-i file holeo refuse: --json X --md X
    dile dwitiyo report prothomta silently muche dito, rc=0
    (2027-01-02 maintenance fuzz e dhora)."""
    outs = [o for o in outputs if o]
    for i, out in enumerate(outs):
        for other in outs[i + 1:]:
            if same_path(out, other):
                raise ValueError(
                    f"report output dutoi ek-i file {out}, "
                    f"ekta arektake overwrite korbe, refuse "
                    f"-- alada naam dao")
    for out in outs:
        for inp in inputs:
            if inp and same_path(out, inp):
                raise ValueError(
                    f"report output {out} input file {inp} ke "
                    f"overwrite korbe, refuse -- alada naam dao")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _prod(shape):
    """Exact python-int product (np.prod int64 wrap kore:
    [2^40,2^40] -> 0 params, fake report hoto)."""
    n = 1
    for d in shape:
        n *= int(d)
    return n


def json_safe(obj):
    """Non-finite float -> None (strict JSON e NaN/Infinity
    literal invalid, onno parser e bhenge jay)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def _check_shape(shape, name="tensor"):
    if not isinstance(shape, (list, tuple)) or \
            not all(_is_int(d) and d >= 0 for d in shape):
        raise ValueError(
            f"{name} shape {shape!r} bhul: non-negative int "
            f"list lagbe (negative/float/string dim refuse)")
    return [int(d) for d in shape]


# ---------------- dtype helpers ----------------

def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(f32):
    u = f32.astype(np.float32).view(np.uint32)
    # round to nearest even
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


ST_DTYPES = {  # name -> (numpy dtype or None for bf16, bytes)
    "F64": (np.float64, 8), "F32": (np.float32, 4),
    "F16": (np.float16, 2), "BF16": (None, 2),
    "I64": (np.int64, 8), "I32": (np.int32, 4),
    "I16": (np.int16, 2), "I8": (np.int8, 1),
    "U8": (np.uint8, 1), "BOOL": (np.bool_, 1),
    "U16": (np.uint16, 2), "U32": (np.uint32, 4),
    "U64": (np.uint64, 8),
}


def decode_st(raw, dtype, shape):
    if dtype == "BF16":
        return bf16_to_f32(np.frombuffer(raw, dtype="<u2")).reshape(shape)
    dt = ST_DTYPES[dtype][0]
    return np.frombuffer(raw, dtype=np.dtype(dt).newbyteorder("<")) \
        .reshape(shape).astype(np.float32) \
        if np.issubdtype(dt, np.floating) or dtype == "F16" \
        else np.frombuffer(raw, dtype=np.dtype(dt).newbyteorder("<")) \
        .reshape(shape)


def encode_st(arr_f32, dtype):
    if dtype == "BF16":
        return f32_to_bf16(arr_f32).astype("<u2").tobytes()
    dt = ST_DTYPES[dtype][0]
    return arr_f32.astype(dt).astype(
        np.dtype(dt).newbyteorder("<")).tobytes()


# ---------------- GGUF ----------------

GGUF_TYPES = {  # id -> (name, block_elems, block_bytes)
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    143: ("PTQ1_0", 128, 28),
}
GGUF_EDITABLE = {"F32", "F16", "BF16", "F64", "I8", "I16",
                 "I32", "I64"} | _GQ.EDITABLE_QUANT
GGUF_DECODE = GGUF_EDITABLE | _GQ.DECODE_ONLY


class _Reader:
    def __init__(self, data):
        self.d, self.off = data, 0

    def take(self, fmt):
        size = struct.calcsize(fmt)
        if self.off + size > len(self.d):
            raise ValueError(
                "gguf header truncated/corrupt: "
                f"offset {self.off}+{size} header bytes "
                f"{len(self.d)} er baire")
        vals = struct.unpack_from(fmt, self.d, self.off)
        self.off += size
        return vals[0] if len(vals) == 1 else vals

    def string(self):
        n = self.take("<Q")
        if n > len(self.d) - self.off:
            raise ValueError(
                f"gguf string len {n} header er baire "
                f"(truncated/corrupt)")
        s = self.d[self.off:self.off + n].decode("utf-8", "replace")
        self.off += n
        return s


def _gguf_value(r, vtype):
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
           6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
    if vtype == 8:
        return r.string()
    if vtype == 9:
        etype = r.take("<I")
        count = r.take("<Q")
        if etype == 9:
            raise ValueError("gguf metadata nested array "
                             "supported na, corrupt hote pare")
        if count > len(r.d):
            raise ValueError(
                f"gguf metadata array count {count} impossible "
                f"(header {len(r.d)} bytes)")
        vals = [_gguf_value(r, etype) for _ in range(count)]
        # lomba array (tokenizer vocab) report e choto rakhi
        if count > 16:
            return {"array_len": count, "head": vals[:4]}
        return vals
    if vtype not in fmt:
        raise ValueError(f"gguf metadata value type {vtype} unknown")
    return r.take(fmt[vtype])


def parse_gguf(path):
    fsize = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(1 << 26)  # header+metadata sadharonoto choto
    assert head[:4] == b"GGUF", "bad gguf magic"
    r = _Reader(head)
    r.off = 4
    version = r.take("<I")
    if version not in (2, 3):
        raise ValueError(
            f"gguf version {version} supported na (2/3 lagbe; "
            f"v1 er dims layout alada, guess kore pora hobe na)")
    tensor_count = r.take("<Q")
    kv_count = r.take("<Q")
    # prottek entry kompokkhe koyek byte: count header er
    # cheye boro hole corrupt (range(huge) OverflowError/hang)
    if tensor_count > len(head) or kv_count > len(head):
        raise ValueError(
            f"gguf tensor_count {tensor_count}/kv_count "
            f"{kv_count} impossible (header {len(head)} bytes, "
            f"truncated/corrupt)")
    meta = {}
    for _ in range(kv_count):
        key = r.string()
        meta[key] = _gguf_value(r, r.take("<I"))
    tensors = []
    seen = set()
    for _ in range(tensor_count):
        name = r.string()
        if not name or name in seen:
            raise ValueError(
                f"gguf tensor name duplicate/khali {name!r}, "
                f"edit ambiguous refuse")
        seen.add(name)
        n_dims = r.take("<I")
        if n_dims > 8:
            raise ValueError(
                f"gguf {name} n_dims {n_dims} obastob (max 8)")
        dims = [r.take("<Q") for _ in range(n_dims)]
        ttype = r.take("<I")
        offset = r.take("<Q")
        tname, be, bb = GGUF_TYPES.get(ttype, (f"TYPE{ttype}", 1, 1))
        elems = _prod(dims) if dims else 1
        known = ttype in GGUF_TYPES
        block_ok = elems % be == 0
        nbytes = elems // be * bb if block_ok else \
            (elems + be - 1) // be * bb
        editable = tname in GGUF_EDITABLE and block_ok
        tensors.append({
            "name": name, "shape": list(reversed(dims)),
            "gguf_dims": dims, "dtype": tname, "type_id": ttype,
            "params": elems, "offset": offset, "bytes": nbytes,
            "quantized": tname not in ("F32", "F16", "BF16",
                                       "F64", "I8", "I16", "I32",
                                       "I64"),
            "editable": editable,
            "decode_supported": tname in GGUF_DECODE and block_ok,
            "edit_lossy": tname in _GQ.EDITABLE_QUANT,
        })
        if not block_ok:
            tensors[-1]["_params_suspect"] = True
            tensors[-1]["edit_refuse_reason"] = (
                f"{name} elems {elems} {tname} block {be} diye "
                f"bhag jay na, corrupt shape -- decode/edit refuse")
        elif tname in _GQ.DECODE_ONLY:
            tensors[-1]["edit_refuse_reason"] = (
                f"quantized {tname} decode-only: grid requant "
                f"quality proof nai, edit refuse")
        elif tname not in GGUF_DECODE:
            tensors[-1]["edit_refuse_reason"] = (
                f"quantized {tname} decode/edit supported na, "
                f"guess kore fake edit hobe na")
        tensors[-1]["_known_type"] = known
    alignment = meta.get("general.alignment", 32)
    if not _is_int(alignment) or alignment < 1 \
            or alignment > (1 << 20) \
            or alignment & (alignment - 1):
        raise ValueError(
            f"gguf general.alignment {alignment!r} bhul: "
            f"power-of-two int lagbe (0/negative/string hole "
            f"data offset bhul jaygay pore)")
    data_start = (r.off + alignment - 1) // alignment * alignment
    for t in tensors:
        t["file_offset"] = data_start + t["offset"]
        g, role = infer_group_role(t["name"])
        t["group"], t["role"] = g, role
        if t.pop("_known_type") and \
                t["file_offset"] + t["bytes"] > fsize:
            t["editable"] = False
            t["decode_supported"] = False
            t["_params_suspect"] = True
            t["edit_refuse_reason"] = (
                f"{t['name']} data offset {t['file_offset']}+"
                f"{t['bytes']} file size {fsize} er baire "
                f"(truncated/corrupt) -- decode/edit refuse")
    # overlapping data span: ekta edit korle onno tao bodlabe
    spans = sorted((t["file_offset"],
                    t["file_offset"] + t["bytes"], t["name"])
                   for t in tensors if t["bytes"])
    overlapped = set()
    for (s1, e1, n1), (s2, e2, n2) in zip(spans, spans[1:]):
        if s2 < e1:
            overlapped.update((n1, n2))
    for t in tensors:
        if t["name"] in overlapped and t["editable"]:
            t["editable"] = False
            t["edit_refuse_reason"] = (
                f"{t['name']} data span onno tensor er sathe "
                f"overlap (tied/shared), edit ambiguous refuse")
    return {"format": "gguf", "version": version, "metadata": meta,
            "alignment": alignment, "data_start": data_start,
            "tensors": tensors}


def gguf_decode(raw, dtype, shape):
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape) \
            .astype(np.float32)
    if dtype == "BF16":
        return bf16_to_f32(np.frombuffer(raw, dtype="<u2")) \
            .reshape(shape)
    if dtype == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(shape) \
            .astype(np.float32)
    if dtype in ("I8", "I16", "I32", "I64"):
        dt = {"I8": "<i1", "I16": "<i2", "I32": "<i4",
              "I64": "<i8"}[dtype]
        return np.frombuffer(raw, dtype=dt).reshape(shape) \
            .astype(np.float32)
    return _GQ.gguf_quant_decode(raw, dtype, shape)


def gguf_encode(arr, dtype):
    flat = arr.astype(np.float32).reshape(-1)
    if dtype == "F32":
        return flat.astype("<f4").tobytes()
    if dtype == "F16":
        return flat.astype("<f2").tobytes()
    if dtype == "BF16":
        return f32_to_bf16(flat).astype("<u2").tobytes()
    if dtype == "F64":
        return flat.astype("<f8").tobytes()
    if dtype in ("I8", "I16", "I32", "I64"):
        dt = {"I8": "<i1", "I16": "<i2", "I32": "<i4",
              "I64": "<i8"}[dtype]
        return np.round(flat).astype(dt).tobytes()
    return _GQ.gguf_quant_encode(arr, dtype)


# ---------------- safetensors ----------------

def _no_dup_object(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(
                f"safetensors header e duplicate key {k!r}, "
                f"konti asol guess hobe na -- refuse")
        obj[k] = v
    return obj


def parse_safetensors(path):
    fsize = os.path.getsize(path)
    with open(path, "rb") as f:
        raw_head = f.read(8)
        if len(raw_head) < 8:
            raise ValueError("safetensors header truncated")
        hlen = struct.unpack("<Q", raw_head)[0]
        assert 0 < hlen < (1 << 28), "bad safetensors header len"
        raw_header = f.read(hlen)
        if len(raw_header) < hlen:
            raise ValueError("safetensors header truncated")
        header = json.loads(raw_header.decode("utf-8"),
                            object_pairs_hook=_no_dup_object)
    if not isinstance(header, dict):
        raise ValueError("safetensors header JSON object na")
    data_start = 8 + hlen
    meta = header.pop("__metadata__", {})
    if not isinstance(meta, dict):
        raise ValueError("safetensors __metadata__ object na")
    if not header:
        raise ValueError("safetensors e kono tensor nai (khali model)")
    tensors = []
    for name, info in header.items():
        if not isinstance(info, dict):
            raise ValueError(f"safetensors {name} entry object na")
        dtype = info.get("dtype")
        if not isinstance(dtype, str) or not dtype:
            raise ValueError(f"safetensors {name} dtype nai/bhul")
        shape = _check_shape(info.get("shape"), name)
        offsets = info.get("data_offsets")
        if not isinstance(offsets, (list, tuple)) \
                or len(offsets) != 2 \
                or not all(_is_int(x) for x in offsets):
            raise ValueError(
                f"safetensors {name} data_offsets {offsets!r} bhul")
        s, e = offsets
        if not (0 <= s <= e <= fsize - data_start):
            raise ValueError(
                f"safetensors {name} data_offsets [{s},{e}] "
                f"data region {fsize - data_start} bytes er baire "
                f"(negative/reversed/truncated)")
        params = _prod(shape) if shape else 1
        editable = dtype in ST_DTYPES
        reason = None
        if editable and e - s != params * ST_DTYPES[dtype][1]:
            editable = False
            reason = (f"{name} bytes {e - s} shape/dtype er "
                      f"{params * ST_DTYPES[dtype][1]} er sathe "
                      f"mile na -- decode/edit refuse")
        g, role = infer_group_role(name)
        tensors.append({
            "name": name, "shape": shape, "dtype": dtype,
            "params": params,
            "offset": s, "bytes": e - s, "file_offset": data_start + s,
            "quantized": False, "editable": editable,
            "group": g, "role": role,
            **({"edit_refuse_reason": reason} if reason else {}),
            **({"decode_supported": False,
                "_params_suspect": True} if reason else {}),
        })
    spans = sorted((t["offset"], t["offset"] + t["bytes"],
                    t["name"]) for t in tensors if t["bytes"])
    overlapped = set()
    for (s1, e1, n1), (s2, e2, n2) in zip(spans, spans[1:]):
        if s2 < e1:
            overlapped.update((n1, n2))
    for t in tensors:
        if t["name"] in overlapped and t["editable"]:
            t["editable"] = False
            t["edit_refuse_reason"] = (
                f"{t['name']} data span onno tensor er sathe "
                f"overlap (tied/shared), edit ambiguous refuse")
    return {"format": "safetensors", "metadata": meta,
            "data_start": data_start, "header": header,
            "tensors": tensors}


# ---------------- CCAI ----------------

def parse_ccai(path):
    with open(path, "rb") as f:
        head = f.read(32)
    assert head[:4] == b"CCAI", "bad ccai magic"
    if len(head) < 32:
        raise ValueError("ccai header truncated (32 bytes lagbe)")
    ver, d, nl, nh, ctx, vocab, mlp = struct.unpack_from("<7I", head, 4)
    assert ver == 2, f"ccai version {ver} supported na"
    if not all(x > 0 for x in (d, nl, nh, ctx, vocab, mlp)):
        raise ValueError(
            f"ccai config bhul: d={d} nl={nl} nh={nh} ctx={ctx} "
            f"vocab={vocab} mlp={mlp} (sob >0 lagbe)")
    # file size diye agei verify: huge nl/d hole shape list
    # banate giye hang/memory sesh hoto
    per_layer = d + 3 * d * d + 3 * d + d * d + d + d \
        + d * mlp + d * mlp + mlp * d
    total_params = vocab * d + nl * per_layer + d + vocab
    expected = 32 + 4 * total_params
    fsize = os.path.getsize(path)
    if fsize < expected:
        raise ValueError(
            f"ccai truncated: config onujayi {expected} bytes "
            f"lagbe, file {fsize} bytes")
    shapes = [("tokEmb", [vocab, d])]
    for i in range(nl):
        p = f"layers.{i}."
        shapes += [(p + "rms1w", [d]), (p + "qkvw", [d, 3 * d]),
                   (p + "qkvb", [3 * d]), (p + "projw", [d, d]),
                   (p + "projb", [d]), (p + "rms2w", [d]),
                   (p + "gatew", [d, mlp]), (p + "upw", [d, mlp]),
                   (p + "downw", [mlp, d])]
    shapes += [("finalRmsw", [d]), ("headb", [vocab])]
    tensors, off = [], 32
    for name, shape in shapes:
        elems = _prod(shape)
        g, role = infer_group_role(name)
        if name == "tokEmb":
            g = "tokEmb"
        elif name in ("finalRmsw", "headb"):
            g = "head"
        tensors.append({
            "name": name, "shape": shape, "dtype": "F32",
            "params": elems, "offset": off - 32, "bytes": elems * 4,
            "file_offset": off, "quantized": False, "editable": True,
            "group": g, "role": role,
        })
        off += elems * 4
    return {"format": "ccai", "version": ver,
            "metadata": {"d_model": d, "n_layer": nl, "n_head": nh,
                         "ctx": ctx, "vocab": vocab, "mlp": mlp,
                         "arch": "RoPE+RMSNorm+SwiGLU+tied-emb"},
            "data_start": 32, "tensors": tensors}


# ---------------- protobuf wire (ONNX er jonno, haate) ----------------
# ONNX = protobuf. onnx package nai, lagbeo na: wire format
# simple -- tag varint (field<<3|wire), wire 0=varint,
# 1=64bit, 2=length-delim, 5=32bit. Unknown field raw slice
# hishebe preserve kore rebuild hoy, tai graph/node/attribute
# kichui hariye jay na.

def _pb_varint(data, pos, end):
    result, shift = 0, 0
    while pos < end:
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7
        assert shift < 70, "protobuf varint lomba beshi"
    raise ValueError("protobuf varint kata (truncated)")


def _pb_parse(data, start, end):
    """Fields in data[start:end]; offsets absolute in data.
    Value copy hoy na, shudhu offset -- boro raw_data safe."""
    fields, pos = [], start
    while pos < end:
        fstart = pos
        tag, pos = _pb_varint(data, pos, end)
        num, wire = tag >> 3, tag & 7
        assert num > 0, "protobuf field number 0 invalid"
        vstart = pos
        if wire == 0:
            value, pos = _pb_varint(data, pos, end)
        elif wire == 1:
            value, pos = None, pos + 8
        elif wire == 5:
            value, pos = None, pos + 4
        elif wire == 2:
            length, pos = _pb_varint(data, pos, end)
            vstart = pos
            value, pos = None, pos + length
        else:
            raise ValueError(f"protobuf wire type {wire} "
                             f"supported na (group/reserved)")
        assert pos <= end, "protobuf field file er baire jay"
        fields.append({"num": num, "wire": wire, "value": value,
                       "start": fstart, "end": pos,
                       "vstart": vstart, "vend": pos})
    assert pos == end, "protobuf trailing bytes mile na"
    return fields


def _pb_enc_varint(v):
    out = bytearray()
    v &= (1 << 64) - 1
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_enc_len_field(num, payload):
    return (_pb_enc_varint((num << 3) | 2)
            + _pb_enc_varint(len(payload)) + payload)


def _pb_str(data, f):
    return data[f["vstart"]:f["vend"]].decode("utf-8", "replace")


def _pb_packed_varints(data, f):
    vals, pos = [], f["vstart"]
    while pos < f["vend"]:
        v, pos = _pb_varint(data, pos, f["vend"])
        vals.append(v)
    return vals


def _signed(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


# ---------------- ONNX ----------------
# TensorProto: 1 dims, 2 data_type, 4 float_data, 5 int32_data,
# 6 string_data, 7 int64_data, 8 name, 9 raw_data,
# 10 double_data, 11 uint64_data, 13 external_data,
# 14 data_location (1=EXTERNAL). GraphProto: 1 node, 2 name,
# 5 initializer, 11 input, 12 output (legacy synthetic fixture:
# 13/14). ModelProto REAL: 1 ir_version, 2 producer_name,
# 3 producer_version, 4 domain, 5 model_version, 7 graph,
# 8 opset_import, 14 metadata_props. Legacy fixture mapping
# (2 opset, 3 producer, 8 metadata) o support, detect kore.

ONNX_DTYPES = {  # id -> (onnx name, safetensors dtype or None)
    0: ("UNDEFINED", None), 1: ("FLOAT", "F32"),
    2: ("UINT8", "U8"), 3: ("INT8", "I8"),
    4: ("UINT16", "U16"), 5: ("INT16", "I16"),
    6: ("INT32", "I32"), 7: ("INT64", "I64"),
    8: ("STRING", None), 9: ("BOOL", "BOOL"),
    10: ("FLOAT16", "F16"), 11: ("DOUBLE", "F64"),
    12: ("UINT32", "U32"), 13: ("UINT64", "U64"),
    14: ("COMPLEX64", None), 15: ("COMPLEX128", None),
    16: ("BFLOAT16", "BF16"), 17: ("FLOAT8E4M3FN", None),
    18: ("FLOAT8E4M3FNUZ", None), 19: ("FLOAT8E5M2", None),
    20: ("FLOAT8E5M2FNUZ", None), 21: ("UINT4", None),
    22: ("INT4", None), 23: ("FLOAT4E2M1", None),
}
_ONNX_STORAGE = {4: "float_data", 5: "int32_data",
                 6: "string_data", 7: "int64_data",
                 9: "raw_data", 10: "double_data",
                 11: "uint64_data"}


def _resolve_beside(base_dir, location):
    """External file shudhu model dir er bhitorei resolve hobe.
    Absolute / ../ traversal = refuse (surprise read na)."""
    if not location or os.path.isabs(location):
        return None, "absolute/khali location"
    base = os.path.realpath(base_dir)
    cand = os.path.realpath(os.path.join(base, location))
    if os.path.commonpath([base, cand]) != base:
        return None, "model dir er baire jay (path traversal)"
    return cand, None


def _onnx_tensor(data, f, base_dir="."):
    """Initializer TensorProto field f -> tensor dict."""
    fields = _pb_parse(data, f["vstart"], f["vend"])
    dims, dtype_id, name = [], 0, ""
    storage, chunks, external, location = None, [], {}, 0
    for tf in fields:
        if tf["num"] == 1:  # dims: packed ba unpacked varint
            if tf["wire"] == 2:
                dims += _pb_packed_varints(data, tf)
            else:
                dims.append(tf["value"])
        elif tf["num"] == 2:
            dtype_id = tf["value"]
        elif tf["num"] == 8:
            name = _pb_str(data, tf)
        elif tf["num"] == 14:
            location = tf["value"]
        elif tf["num"] == 13:  # external_data key/value entry
            kv = _pb_parse(data, tf["vstart"], tf["vend"])
            k = v = ""
            for e in kv:
                if e["num"] == 1:
                    k = _pb_str(data, e)
                elif e["num"] == 2:
                    v = _pb_str(data, e)
            external[k] = v
        elif tf["num"] in _ONNX_STORAGE:
            kind = _ONNX_STORAGE[tf["num"]]
            if storage is not None and storage != kind:
                raise ValueError(
                    f"onnx tensor {name!r} ekadhik storage "
                    f"({storage}+{kind}), refuse")
            storage = kind
            chunks.append((tf["vstart"], tf["vend"]))
    assert dtype_id in ONNX_DTYPES, \
        f"onnx data_type {dtype_id} unknown"
    assert all(0 <= d < (1 << 40) for d in dims), \
        f"onnx dims obastob {dims}"
    dname, st_dtype = ONNX_DTYPES[dtype_id]
    params = _prod(dims) if dims else 1
    payload = sum(e - s for s, e in chunks)
    is_external = location == 1 or bool(external)
    # external-data resolve (read-only): location model er pashe,
    # offset/length diye slice. Resolve na hole exact karon shoho
    # refuse -- fake data na.
    ext_path = ext_offset = ext_length = None
    ext_status = None
    if is_external:
        loc = external.get("location", "")
        ext_path, why = _resolve_beside(base_dir, loc)
        try:
            ext_offset = int(external.get("offset", "0") or 0)
            ext_length = (int(external["length"])
                          if external.get("length") else None)
        except ValueError:
            ext_status = "offset/length number na"
        if why:
            ext_status = f"location {loc!r} refuse: {why}"
            ext_path = None
        elif ext_status is None and not os.path.isfile(ext_path):
            ext_status = (f"external file nai: {loc!r} model er "
                          f"pashe paoa jay nai")
            ext_path = None
        elif ext_status is None:
            fsize = os.path.getsize(ext_path)
            if ext_length is None:
                ext_length = fsize - ext_offset
            if ext_offset < 0 or ext_length < 0 or \
                    ext_offset + ext_length > fsize:
                ext_status = (f"external offset {ext_offset}+"
                              f"length {ext_length} file size "
                              f"{fsize} er baire")
                ext_path = None
            elif st_dtype is not None and \
                    ext_length != params * ST_DTYPES[st_dtype][1]:
                ext_status = (f"external length {ext_length} "
                              f"shape/dtype er {params * ST_DTYPES[st_dtype][1]} "
                              f"bytes er sathe mile na")
                ext_path = None
            else:
                ext_status = "resolved read-only"
    editable, reason = True, None
    if is_external and ext_path is None:
        editable = False
        reason = f"external data edit refuse: {ext_status}"
    elif is_external and st_dtype is None:
        editable = False
        reason = (f"external data resolved, kintu onnx dtype "
                  f"{dname} er exact decode/encode nai -- refuse")
    elif is_external:
        pass  # resolved: edit e output self-contained embedded hobe
    elif storage == "string_data":
        editable = False
        reason = "string tensor number edit hoy na -- refuse"
    elif st_dtype is None:
        editable = False
        reason = (f"onnx dtype {dname} er exact numpy "
                  f"decode/encode nai -- edit refuse")
    elif storage is None:
        editable = False
        reason = "onnx tensor e kono data nai -- edit refuse"
    elif storage == "raw_data" and \
            payload != params * ST_DTYPES[st_dtype][1]:
        editable = False
        reason = (f"raw_data bytes {payload} shape/dtype er "
                  f"sathe mile na -- edit refuse")
    elif storage in ("float_data", "double_data",
                     "int32_data", "int64_data", "uint64_data"):
        # storage element count shape er sathe na mille inspect
        # stats decode e crash korto; ekhanei refuse mark
        if storage == "float_data":
            count = payload // 4 if payload % 4 == 0 else -1
        elif storage == "double_data":
            count = payload // 8 if payload % 8 == 0 else -1
        else:
            count = 0
            for s, e in chunks:
                pos = s
                while pos < e:
                    _v, pos = _pb_varint(data, pos, e)
                    count += 1
        if count != params:
            editable = False
            reason = (f"{storage} element count {count} params "
                      f"{params} er sathe mile na -- "
                      f"decode/edit refuse")
    g, role = infer_group_role(name) if name else \
        ("other", "unnamed initializer")
    return {
        "name": name, "shape": [int(d) for d in dims],
        "dtype": dname, "params": params,
        "bytes": ext_length if is_external
        and ext_length is not None else payload,
        "file_offset": ext_offset if is_external
        and ext_offset is not None
        else (chunks[0][0] if chunks else f["vstart"]),
        "quantized": False, "editable": editable,
        "group": g, "role": role,
        "edit_refuse_reason": reason,
        "external": ({"location": external.get("location"),
                      "offset": ext_offset,
                      "length": ext_length,
                      "status": ext_status}
                     if is_external else None),
        "_st_dtype": st_dtype, "_storage": storage,
        "_chunks": chunks, "_external": external,
        "_external_path": ext_path,
        "_external_offset": ext_offset,
        "_external_length": ext_length,
        "_tensor_start": f["vstart"], "_tensor_end": f["vend"],
        "_params_suspect": bool(reason and "mile na" in reason),
    }


def parse_onnx(path):
    with open(path, "rb") as fh:
        data = fh.read()
    try:
        top = _pb_parse(data, 0, len(data))
    except Exception as e:
        raise ValueError(f"onnx protobuf parse fail: {e}")
    meta, graph_f = {}, None
    opsets = []
    # real mapping detect: field 8 opset / 14 metadata thakle real;
    # field 2 printable string hole producer (real), na hole legacy opset
    real = any(f["num"] in (8, 14) and f["wire"] == 2
               for f in top)
    if not real:
        for f in top:
            if f["num"] == 2 and f["wire"] == 2:
                raw = data[f["vstart"]:f["vend"]]
                if raw and all(32 <= b < 127 for b in raw):
                    real = True
    meta["field_mapping"] = "real" if real else "legacy-fixture"
    def _opset(f):
        dom, ver = "", None
        for e in _pb_parse(data, f["vstart"], f["vend"]):
            if e["num"] == 1:
                dom = _pb_str(data, e)
            elif e["num"] == 2:
                ver = e["value"]
        opsets.append({"domain": dom or "ai.onnx",
                       "version": ver})
    def _meta_kv(f):
        k = v = ""
        for e in _pb_parse(data, f["vstart"], f["vend"]):
            if e["num"] == 1:
                k = _pb_str(data, e)
            elif e["num"] == 2:
                v = _pb_str(data, e)
        if k:
            meta.setdefault("metadata_props", {})[k] = v
    for f in top:
        if f["num"] == 1 and f["wire"] == 0:
            meta["ir_version"] = f["value"]
        elif f["num"] == 7 and f["wire"] == 2:
            assert graph_f is None, "onnx e ekadhik graph"
            graph_f = f
        elif real and f["num"] == 2 and f["wire"] == 2:
            meta["producer_name"] = _pb_str(data, f)
        elif real and f["num"] == 3 and f["wire"] == 2:
            meta["producer_version"] = _pb_str(data, f)
        elif real and f["num"] == 5 and f["wire"] == 0:
            meta["model_version"] = f["value"]
        elif real and f["num"] == 8 and f["wire"] == 2:
            _opset(f)
        elif real and f["num"] == 14 and f["wire"] == 2:
            _meta_kv(f)
        elif not real and f["num"] == 2 and f["wire"] == 2:
            _opset(f)
        elif not real and f["num"] == 3 and f["wire"] == 2:
            meta["producer_name"] = _pb_str(data, f)
        elif not real and f["num"] == 4 and f["wire"] == 2:
            meta["producer_version"] = _pb_str(data, f)
        elif not real and f["num"] == 6 and f["wire"] == 0:
            meta["model_version"] = f["value"]
        elif not real and f["num"] == 8 and f["wire"] == 2:
            _meta_kv(f)
    assert graph_f is not None, "onnx graph (field 7) nai"
    assert 1 <= meta.get("ir_version", 0) <= 20, \
        "onnx ir_version nai/obastob"
    if opsets:
        meta["opset_import"] = opsets
    gfields = _pb_parse(data, graph_f["vstart"], graph_f["vend"])
    nodes, tensors, inputs, outputs = [], [], [], []
    for f in gfields:
        if f["num"] == 2:
            meta["graph_name"] = _pb_str(data, f)
        elif f["num"] == 1:  # node: op_type field 4
            op = ""
            for e in _pb_parse(data, f["vstart"], f["vend"]):
                if e["num"] == 4:
                    op = _pb_str(data, e)
            assert op and all(32 <= ord(c) < 127 for c in op), \
                "onnx node op_type obastob"
            nodes.append(op)
        elif f["num"] == 5:
            tensors.append(_onnx_tensor(
                data, f,
                base_dir=os.path.dirname(
                    os.path.abspath(path))))
        elif f["num"] in ((11, 12) if real else (13, 14)):
            for e in _pb_parse(data, f["vstart"], f["vend"]):
                if e["num"] == 1:
                    (inputs if f["num"] in (11, 13)
                     else outputs).append(_pb_str(data, e))
                    break
    assert nodes or tensors or inputs, \
        "onnx graph khali (node/initializer/input kichui nai)"
    names = [t["name"] for t in tensors]
    assert len(set(names)) == len(names), \
        "onnx initializer name duplicate, edit ambiguous refuse"
    meta["node_count"] = len(nodes)
    meta["op_types"] = sorted(set(nodes))
    meta["graph_inputs"] = inputs[:16]
    meta["graph_outputs"] = outputs[:16]
    warnings = []
    for t in tensors:
        if t.get("external"):
            warnings.append(
                f"external-data tensor {t['name']}: "
                f"{t['external']['status']} "
                f"(location={t['external']['location']!r} "
                f"offset={t['external']['offset']} "
                f"length={t['external']['length']}); edit hole "
                f"output self-contained embedded hobe, original "
                f"external file bodlabe na")
    return {"format": "onnx", "metadata": meta, "tensors": tensors,
            "warnings": warnings,
            "_graph_start": graph_f["vstart"],
            "_graph_end": graph_f["vend"]}


def _onnx_decode(path, t):
    if t.get("_external_path"):
        with open(t["_external_path"], "rb") as fh:
            fh.seek(t["_external_offset"])
            raw = fh.read(t["_external_length"])
        arr = decode_st(raw, t["_st_dtype"], t["shape"])
        return arr.astype(np.float32) \
            if arr.dtype != np.float32 else arr
    if not t["editable"]:
        return None
    with open(path, "rb") as fh:
        chunks = []
        for s, e in t["_chunks"]:
            fh.seek(s)
            chunks.append(fh.read(e - s))
    shape, st = t["shape"], t["_st_dtype"]
    storage = t["_storage"]
    if storage == "raw_data":
        arr = decode_st(b"".join(chunks), st, shape)
    elif storage == "float_data":
        arr = np.frombuffer(b"".join(chunks), dtype="<f4")
    elif storage == "double_data":
        arr = np.frombuffer(b"".join(chunks), dtype="<f8")
    elif storage in ("int32_data", "int64_data", "uint64_data"):
        vals = []
        for c in chunks:
            pos = 0
            while pos < len(c):
                v, pos = _pb_varint(c, pos, len(c))
                vals.append(v)
        if storage == "int32_data" and st in ("F16", "BF16"):
            # ONNX: half/bf16 bits int32_data te thake
            bits = np.array([v & 0xFFFF for v in vals],
                            dtype="<u2")
            arr = (bits.view("<f2").astype(np.float32)
                   if st == "F16" else bf16_to_f32(bits))
        elif storage == "int32_data":
            arr = np.array([_signed(v, 32) for v in vals],
                           dtype=np.int64).astype(
                               ST_DTYPES[st][0])
        elif storage == "int64_data":
            arr = np.array([_signed(v, 64) for v in vals],
                           dtype=np.int64)
        else:
            arr = np.array(vals, dtype=np.uint64)
    else:
        return None
    assert arr.size == t["params"], \
        f"onnx {t['name']} data count {arr.size} != params " \
        f"{t['params']}"
    return arr.reshape(shape).astype(np.float32) \
        if arr.dtype != np.float32 else arr.reshape(shape)


def _onnx_rebuild(path, info, edited, by_name):
    """Edited tensor gulo raw_data diye replace, baki sob field
    (node/attribute/unknown) byte-identical preserve. External
    tensor (edited hok ba na) sob embedded hoye jay -- output
    self-contained, external file er upor nirbhor na. Kono
    external resolve na hole puro edit refuse, ordhek output na."""
    embed = dict(edited)
    for name, t in by_name.items():
        if t.get("external"):
            if not t.get("_external_path"):
                raise ValueError(
                    f"{name}: external data self-contained copy "
                    f"banano jay nai -- {t['external']['status']}"
                    f" -- edit refuse")
            if name not in embed:
                embed[name] = _onnx_decode(path, t)
    with open(path, "rb") as fh:
        data = fh.read()
    new_tensor = {}
    for name, arr in embed.items():
        t = by_name[name]
        raw = encode_st(arr, t["_st_dtype"])
        fields = _pb_parse(data, t["_tensor_start"],
                           t["_tensor_end"])
        parts, inserted = [], False
        for f in fields:
            if f["num"] in _ONNX_STORAGE or f["num"] in (13, 14):
                if not inserted:
                    parts.append(_pb_enc_len_field(9, raw))
                    inserted = True
                continue
            parts.append(data[f["start"]:f["end"]])
        if not inserted:
            parts.append(_pb_enc_len_field(9, raw))
        new_tensor[t["_tensor_start"]] = b"".join(parts)
    gparts = []
    for f in _pb_parse(data, info["_graph_start"],
                       info["_graph_end"]):
        if f["num"] == 5 and f["vstart"] in new_tensor:
            gparts.append(_pb_enc_len_field(
                5, new_tensor[f["vstart"]]))
        else:
            gparts.append(data[f["start"]:f["end"]])
    new_graph = b"".join(gparts)
    parts = []
    for f in _pb_parse(data, 0, len(data)):
        if f["num"] == 7 and f["vstart"] == info["_graph_start"]:
            parts.append(_pb_enc_len_field(7, new_graph))
        else:
            parts.append(data[f["start"]:f["end"]])
    return b"".join(parts)


# ---------------- .npz (zip of .npy, allow_pickle=False) ----
# npy header haate parse (ast.literal_eval shudhu dict literal,
# code chole na). Object/string/complex/void/datetime descr
# inspect hoy, edit refuse. Edit e unedited zip entry byte-
# identical preserve, edited entry notun npy (same descr/shape/
# fortran_order) diye replace, output notun file.

_NPY_DESCR = {  # descr kind+size -> ST dtype name
    ("f", 8): "F64", ("f", 4): "F32", ("f", 2): "F16",
    ("i", 8): "I64", ("i", 4): "I32", ("i", 2): "I16",
    ("i", 1): "I8", ("u", 8): "U64", ("u", 4): "U32",
    ("u", 2): "U16", ("u", 1): "U8", ("b", 1): "BOOL",
}


def _parse_npy_header(raw, entry):
    assert raw[:6] == b"\x93NUMPY", f"{entry}: npy magic nai"
    assert len(raw) >= 10, f"{entry}: npy header kata"
    major = raw[6]
    if major == 1:
        hlen = struct.unpack_from("<H", raw, 8)[0]
        hstart = 10
    elif major in (2, 3):
        hlen = struct.unpack_from("<I", raw, 8)[0]
        hstart = 12
    else:
        raise ValueError(f"{entry}: npy version {major} "
                         f"supported na")
    assert hstart + hlen <= len(raw), f"{entry}: header kata"
    header = ast.literal_eval(
        raw[hstart:hstart + hlen].decode("latin1").strip())
    assert isinstance(header, dict), f"{entry}: header dict na"
    descr = header["descr"]
    assert isinstance(descr, str), \
        f"{entry}: structured descr {descr!r} supported na"
    shape = _check_shape(header.get("shape"), entry)
    return descr, bool(header.get("fortran_order", False)), \
        shape, hstart + hlen


def _npy_dtype(descr):
    """descr -> (ST dtype name ba None, itemsize, refuse reason)"""
    m = re.fullmatch(r"([<>=|])([A-Za-z])(\d+)", descr or "")
    if not m:
        return None, None, f"descr {descr!r} bujha gelo na"
    _order, kind, size = m.group(1), m.group(2), int(m.group(3))
    if kind == "O":
        return None, size, ("object array (pickle lage, "
                            "allow_pickle=False) -- refuse, "
                            "pickle execute hobe na")
    if kind in ("U", "S"):
        return None, size * (4 if kind == "U" else 1), \
            "string array number edit hoy na -- refuse"
    if kind == "c":
        return None, size, "complex dtype edit supported na -- refuse"
    if kind in ("V", "M", "m"):
        return None, size, f"descr kind {kind!r} edit supported na -- refuse"
    st = _NPY_DESCR.get((kind, size))
    if st is None:
        return None, size, f"descr {descr!r} edit supported na -- refuse"
    return st, size, None


def _npz_entry_names(path):
    with zipfile.ZipFile(path) as z:
        return [i.filename for i in z.infolist()]


def parse_npz(path):
    assert zipfile.is_zipfile(path), "npz zip na"
    tensors, extra, seen = [], [], set()
    with zipfile.ZipFile(path) as z:
        for info_i in z.infolist():
            entry = info_i.filename
            if entry.endswith("/"):
                continue
            if not entry.lower().endswith(".npy"):
                extra.append(entry)
                continue
            name = entry[:-4]
            assert name and name not in seen, \
                f"npz tensor name duplicate/khali {name!r}"
            seen.add(name)
            raw = z.read(entry)
            descr, fortran, shape, data_off = \
                _parse_npy_header(raw, entry)
            st, itemsize, reason = _npy_dtype(descr)
            params = _prod(shape) if shape else 1
            payload = len(raw) - data_off
            editable = reason is None
            if editable and payload != params * itemsize:
                editable = False
                reason = (f"npy data {payload} bytes shape/dtype "
                          f"er {params * itemsize} er sathe mile "
                          f"na -- edit refuse")
            g, role = infer_group_role(name)
            tensors.append({
                "name": name, "shape": shape,
                "dtype": st or descr, "params": params,
                "bytes": payload,
                "file_offset": info_i.header_offset,
                "quantized": False, "editable": editable,
                "group": g, "role": role,
                "edit_refuse_reason": reason,
                "entry": entry,
                "_descr": descr, "_fortran_order": fortran,
                "_data_offset": data_off,
                "_params_suspect": bool(
                    reason and "mile" in reason),
            })
    assert tensors, "npz e .npy entry nai"
    warnings = []
    if extra:
        warnings.append(f"npz non-npy entry preserve hobe: {extra}")
    refused = [t["name"] for t in tensors if not t["editable"]]
    if refused:
        warnings.append(f"edit-refused tensor: {refused} "
                        f"(karon prottek tensor e)")
    return {"format": "npz",
            "metadata": {"entries": len(tensors) + len(extra),
                         "extra_entries": extra},
            "tensors": tensors, "warnings": warnings}


def _npz_decode(path, t):
    if not t["editable"]:
        return None
    with zipfile.ZipFile(path) as z:
        raw = z.read(t["entry"])
    data = raw[t["_data_offset"]:]
    dt = np.dtype(t["_descr"])
    arr = np.frombuffer(data, dtype=dt)
    arr = arr.reshape(t["shape"],
                      order="F" if t["_fortran_order"] else "C")
    return arr.astype(np.float32)


def _npy_bytes(arr, t):
    dt = np.dtype(t["_descr"])
    body = np.asarray(arr, dtype=np.float32) \
        .reshape(t["shape"]).astype(dt) \
        .tobytes(order="F" if t["_fortran_order"] else "C")
    header = ("{'descr': %r, 'fortran_order': %r, 'shape': %r, }"
              % (t["_descr"], t["_fortran_order"],
                 tuple(t["shape"])))
    # npy v1.0: magic+ver+u16 len, total 64-byte aligned
    pad = 64 - (10 + len(header) + 1) % 64
    header_b = (header + " " * pad + "\n").encode("latin1")
    assert len(header_b) < 65536, "npy header boro beshi"
    return (b"\x93NUMPY\x01\x00"
            + struct.pack("<H", len(header_b)) + header_b + body)


def _npz_rebuild(path, info, edited, by_name):
    """Unedited entry byte-identical (decompressed), zip entry
    order/compress_type/date preserve; edited entry notun npy."""
    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(path) as zin, \
            zipfile.ZipFile(buf, "w") as zout:
        for info_i in zin.infolist():
            raw = zin.read(info_i.filename)
            name = info_i.filename[:-4] \
                if info_i.filename.lower().endswith(".npy") \
                else None
            if name in edited:
                raw = _npy_bytes(edited[name], by_name[name])
            zi = zipfile.ZipInfo(info_i.filename,
                                 date_time=info_i.date_time)
            zi.compress_type = info_i.compress_type
            zi.external_attr = info_i.external_attr
            zi.create_system = info_i.create_system
            zout.writestr(zi, raw)
    return buf.getvalue()


# ---------------- sharded safetensors (index.json) ----
# model.safetensors.index.json: {"metadata": {"total_size": N},
# "weight_map": {tensor: shard_file}}. Inspect: tensor->shard
# map + total params; shard missing hole params_known=false,
# oi tensor UNKNOWN/edit-refuse (guess na). Edit: output dir e
# puro shard set copy + index copy, edited tensor copied shard
# e patch, original index+shard hash age-pore verify.

def _is_shard_index(path):
    if os.path.isdir(path):
        return os.path.isfile(os.path.join(
            path, "model.safetensors.index.json"))
    if not (os.path.isfile(path)
            and path.lower().endswith(".json")):
        return False
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except Exception:
        return False
    return isinstance(doc, dict) \
        and isinstance(doc.get("weight_map"), dict) \
        and bool(doc["weight_map"])


def parse_sharded_safetensors(path):
    if os.path.isdir(path):
        index_path = os.path.join(
            path, "model.safetensors.index.json")
    else:
        index_path = path
    base_dir = os.path.dirname(os.path.abspath(index_path))
    with open(index_path, encoding="utf-8") as fh:
        doc = json.load(fh)
    weight_map = doc["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map or \
            not all(isinstance(k, str) and k
                    and isinstance(v, str) and v
                    for k, v in weight_map.items()):
        raise ValueError(
            "shard index weight_map bhul: {tensor_name: "
            "shard_file_string} lagbe")
    total_size = (doc.get("metadata") or {}).get("total_size") \
        if isinstance(doc.get("metadata"), (dict, type(None))) \
        else None
    shard_names = sorted(set(weight_map.values()))
    shard_info, missing, refused_shards = {}, [], []
    for shard in shard_names:
        spath, why = _resolve_beside(base_dir, shard)
        if why or spath == os.path.realpath(index_path):
            refused_shards.append(shard)
            continue
        if not os.path.isfile(spath):
            missing.append(shard)
            continue
        shard_info[shard] = (spath, parse_safetensors(spath))
    tensors, warnings = [], []
    for name in sorted(weight_map):
        shard = weight_map[name]
        if shard in shard_info:
            spath, sinfo = shard_info[shard]
            match = [t for t in sinfo["tensors"]
                     if t["name"] == name]
            assert len(match) == 1, \
                f"{name} shard {shard} e {len(match)} bar, " \
                f"index/shard mile na"
            t = dict(match[0])
            t["shard"] = shard
            t["_shard_path"] = spath
            tensors.append(t)
        else:
            why = ("shard path refuse (index dir er baire)"
                   if shard in refused_shards
                   else "shard file missing")
            g, role = infer_group_role(name)
            tensors.append({
                "name": name, "shape": [], "dtype": "UNKNOWN",
                "params": 0, "bytes": 0, "file_offset": 0,
                "quantized": False, "editable": False,
                "group": g, "role": role, "shard": shard,
                "edit_refuse_reason":
                    f"{why}: {shard} -- shape/dtype jana nai, "
                    f"edit refuse",
                "_shard_path": None,
            })
    # shard e extra tensor index e na thakle warning (lukano na)
    for shard, (_spath, sinfo) in shard_info.items():
        extra = [t["name"] for t in sinfo["tensors"]
                 if weight_map.get(t["name"]) != shard]
        if extra:
            warnings.append(f"shard {shard} e index-baire tensor "
                            f"{extra}: copy te thakbe, edit hobe na")
    if missing:
        warnings.append(f"missing shard: {missing} -- params "
                        f"partial, params_known=false")
    if refused_shards:
        warnings.append(f"refused shard path: {refused_shards}")
    present_bytes = sum(os.path.getsize(sp)
                        for sp, _ in shard_info.values())
    return {"format": "safetensors-sharded",
            "metadata": {
                "index": index_path,
                "total_size": total_size,
                "shards": shard_names,
                "missing_shards": missing,
                "refused_shards": refused_shards,
                "weight_map": dict(sorted(weight_map.items())),
                "params_known": not (missing or refused_shards),
                "shard_bytes_present": present_bytes,
            },
            "tensors": tensors, "warnings": warnings,
            "_index_path": index_path, "_base_dir": base_dir,
            "_shard_paths": {s: sp for s, (sp, _)
                             in shard_info.items()}}


# ---------------- .bin: raw+manifest / PyTorch zip / pickle ----

RAW_DTYPE_ALIASES = {
    "float64": "F64", "f64": "F64", "double": "F64",
    "float32": "F32", "f32": "F32", "float": "F32",
    "float16": "F16", "f16": "F16", "half": "F16",
    "bfloat16": "BF16", "bf16": "BF16",
    "int64": "I64", "i64": "I64", "int32": "I32", "i32": "I32",
    "int16": "I16", "i16": "I16", "int8": "I8", "i8": "I8",
    "uint64": "U64", "u64": "U64", "uint32": "U32",
    "u32": "U32", "uint16": "U16", "u16": "U16",
    "uint8": "U8", "u8": "U8", "bool": "BOOL",
}


def find_manifest(path, manifest=None):
    if manifest:
        return manifest
    for cand in (path + ".json",
                 path[:-4] + ".json"
                 if path.lower().endswith(".bin") else None):
        if cand and os.path.isfile(cand):
            return cand
    return None


def parse_raw_bin(path, manifest=None):
    mpath = find_manifest(path, manifest)
    assert mpath and os.path.isfile(mpath), (
        f"raw .bin er header nai, sidecar manifest lagbe: "
        f"{path}.json ba {os.path.splitext(path)[0]}.json "
        f"(schema: {{\"format\":\"raw-bin\",\"byte_order\":"
        f"\"little\",\"tensors\":[{{\"name\":...,\"shape\":[...],"
        f"\"dtype\":\"F32\",\"offset\":0}}]}})")
    with open(mpath, encoding="utf-8") as fh:
        man = json.load(fh)
    assert isinstance(man, dict), "manifest JSON object hote hobe"
    if man.get("format") not in (None, "raw-bin"):
        raise ValueError(f"manifest format {man.get('format')!r} "
                         f"raw-bin na")
    order = str(man.get("byte_order", "little")).lower()
    assert order in ("little", "big", "<", ">"), \
        f"byte_order {order!r} bujha gelo na"
    order = "big" if order in ("big", ">") else "little"
    raw_tensors = man.get("tensors")
    if raw_tensors is None and "shape" in man:
        raw_tensors = [man]  # single-tensor shorthand
    if isinstance(raw_tensors, dict):
        raw_tensors = [dict(v, name=k)
                       for k, v in raw_tensors.items()]
    assert isinstance(raw_tensors, list) and raw_tensors, \
        "manifest e tensors list nai/khali"
    fsize = os.path.getsize(path)
    tensors, cursor, seen = [], 0, set()
    for spec in raw_tensors:
        if not isinstance(spec, dict):
            raise ValueError(
                f"manifest tensor spec object na: {spec!r}")
        name = spec.get("name")
        if not isinstance(name, str) or not name \
                or name in seen:
            raise ValueError(
                f"manifest tensor name duplicate/khali/bhul "
                f"{name!r}")
        seen.add(name)
        if not isinstance(spec.get("dtype"), str):
            raise ValueError(f"manifest {name} dtype string na")
        dtype = RAW_DTYPE_ALIASES.get(
            spec["dtype"].lower(), spec["dtype"].upper())
        assert dtype in ST_DTYPES, \
            f"manifest dtype {spec['dtype']!r} supported na"
        shape = _check_shape(spec.get("shape"), name)
        params = _prod(shape) if shape else 1
        nbytes = params * ST_DTYPES[dtype][1]
        offset = spec.get("offset", cursor)
        if not _is_int(offset):
            raise ValueError(
                f"manifest {name} offset {offset!r} int na "
                f"(float/bool offset chupchap truncate hobe na)")
        assert 0 <= offset and offset + nbytes <= fsize, \
            f"{name} offset {offset}+{nbytes} file size " \
            f"{fsize} er baire"
        cursor = max(cursor, offset + nbytes)
        g, role = infer_group_role(name)
        tensors.append({
            "name": name, "shape": shape, "dtype": dtype,
            "params": params, "offset": offset, "bytes": nbytes,
            "file_offset": offset, "quantized": False,
            "editable": True, "group": g, "role": role,
        })
    spans = sorted((t["file_offset"],
                    t["file_offset"] + t["bytes"], t["name"])
                   for t in tensors)
    for (s1, e1, n1), (s2, e2, n2) in zip(spans, spans[1:]):
        assert e1 <= s2, \
            f"manifest tensor overlap {n1}/{n2}, edit ambiguous " \
            f"refuse (tied/shared weight ekhane supported na)"
    return {"format": "raw-bin",
            "metadata": {"manifest": mpath, "byte_order": order,
                         "file_bytes": fsize,
                         "trailing_bytes": fsize - cursor},
            "tensors": tensors, "_manifest_path": mpath,
            "_manifest": man, "_byte_order": order}


def _raw_decode(raw, dtype, shape, order):
    if dtype == "BF16":
        bits = np.frombuffer(
            raw, dtype=">u2" if order == "big" else "<u2")
        return bf16_to_f32(bits.astype(np.uint16)).reshape(shape)
    dt = ST_DTYPES[dtype][0]
    arr = np.frombuffer(
        raw, dtype=np.dtype(dt).newbyteorder(
            ">" if order == "big" else "<")).reshape(shape)
    return arr.astype(np.float32) \
        if np.issubdtype(dt, np.floating) else arr


def _raw_encode(arr, dtype, order):
    if order == "little":
        return encode_st(arr, dtype)
    if dtype == "BF16":
        return f32_to_bf16(arr).astype(">u2").tobytes()
    dt = ST_DTYPES[dtype][0]
    return arr.astype(dt).astype(
        np.dtype(dt).newbyteorder(">")).tobytes()


def parse_pytorch_bin(path):
    """Zip .pt/.bin (torch.save/HF pytorch_model.bin) ba legacy
    pickle. Pickle KOKHONO execute hoy na: data.pkl static
    opcode stack analysis e tensor->storage mapping proof
    exact hole inspect+storage-patch edit, na hole
    recognised-only candidate + edit refuse exact karon shoho.
    Legacy pickle storage inline bole candidate-only."""
    with open(path, "rb") as fh:
        head = fh.read(4)
    if head[:2] != b"PK":
        meta = {"params_known": False,
                "tensor_shapes_known": False}
        if os.path.getsize(path) <= (64 << 20):
            with open(path, "rb") as fh:
                value, complete, notes = _abstract_pickle(
                    fh.read())
            flat, flat_notes = [], []
            _flatten_abstract(value, "", flat, flat_notes)
            meta["pickle_static_complete"] = complete
            meta["pickle_static_notes"] = list(dict.fromkeys(
                notes + flat_notes))[:24]
            meta["tensor_candidates"] = [
                {"name": n, "shape": t["shape"],
                 "storage_key": t["storage"]["key"],
                 "dtype": t["storage"]["dtype"]}
                for n, t in flat[:64]]
        return {"format": "pytorch-bin-pickle", "tensors": [],
                "metadata": meta,
                "warnings": ["legacy pickle .bin: unpickle "
                             "unsafe, tensor inspect/edit "
                             "refuse; safetensors/ONNX/raw+"
                             "manifest e convert kore anle "
                             "full support"],
                "edit_refuse_reason":
                    "legacy pickle .bin unpickle chara edit "
                    "sombhob na, ar unpickle unsafe -- refuse"}
    assert zipfile.is_zipfile(path), "PK magic kintu zip na"
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        pkl = [n for n in names
               if os.path.basename(n) == "data.pkl"]
        storages = [i for i in infos
                    if re.search(r"(?:^|/)data/[^/]+$",
                                 i.filename)
                    and os.path.basename(i.filename)
                    != "data.pkl"]
        meta = {"params_known": False,
                "tensor_shapes_known": False,
                "zip_entries": len(infos),
                "storage_entries": len(storages),
                "storage_bytes": sum(i.file_size
                                     for i in storages),
                "entries_head": names[:16]}
        for n in names:
            if os.path.basename(n) in ("version", "byteorder",
                                       ".format_version"):
                info_i = z.getinfo(n)
                if info_i.file_size < 1024:
                    meta[os.path.basename(n)] = z.read(n) \
                        .decode("utf-8", "replace").strip()
        candidates = []
        if pkl and z.getinfo(pkl[0]).file_size <= (64 << 20):
            try:
                for _op, arg, _pos in pickletools.genops(
                        z.read(pkl[0])):
                    if isinstance(arg, str) and \
                            0 < len(arg) < 512 and \
                            arg not in candidates:
                        candidates.append(arg)
                        if len(candidates) >= 200:
                            break
            except Exception as e:  # opcode scan fail = note
                meta["pickle_scan_error"] = str(e)[:200]
        if candidates:
            meta["pickle_string_candidates"] = candidates[:64]
    is_torch = bool(pkl or storages)
    if is_torch:
        proven = _pytorch_zip_tensors(path, infos, names, meta)
        if proven is not None:
            return {"format": "pytorch-bin-zip",
                    "metadata": meta, "tensors": proven,
                    "warnings": [
                        "pickle execute hoy nai; data.pkl "
                        "static opcode analysis e tensor->"
                        "storage mapping proof exact, tai "
                        "inspect+storage-patch edit supported"]}
    tensors = []
    for i in storages:
        tensors.append({
            "name": i.filename, "shape": [], "dtype": "UNKNOWN",
            "params": 0, "bytes": i.file_size,
            "file_offset": i.header_offset, "quantized": False,
            "editable": False, "group": "storage",
            "role": "pytorch storage blob (shape/dtype pickle "
                    "na chaliye jana jay na)",
            "edit_refuse_reason":
                "pytorch .bin tensor edit pickle execute chara "
                "safe na -- refuse",
        })
    return {"format": "pytorch-bin-zip" if is_torch
            else "zip-archive",
            "metadata": meta, "tensors": tensors,
            "warnings": ["pickle execute hoy nai; static "
                         "mapping proof exact hoy nai bole "
                         "params/shape unknown "
                         "(params_known=false), storage "
                         "bytes + candidate-i shudhu"],
            "edit_refuse_reason":
                "pytorch/zip direct edit refuse: static "
                "tensor->storage mapping proof exact hoy nai "
                f"({meta.get('static_map', 'proof nai')}) "
                "ar pickle execute unsafe; "
                "safetensors/ONNX/raw+manifest e convert kore "
                "anle edit hobe"}


# ---------------- TFLite (flatbuffer, haate parse) ----------------
# Schema (tensorflow/lite/schema/schema.fbs) field number:
# Model: version0 operator_codes1 subgraphs2 description3
#   buffers4 metadata_buffer5 metadata6 signature_defs7
# Buffer: data0:[ubyte] offset1:ulong size2:ulong
# SubGraph: tensors0 inputs1 outputs2 operators3 name4
# Tensor: shape0:[int] type1:byte buffer2:uint name3
#   quantization4 is_variable5 sparsity6 shape_signature7
# QuantizationParameters: min0 max1 scale2 zero_point3:[long]
#   details_type4 details5 quantized_dimension6
# OperatorCode: deprecated_builtin_code0 custom_code1 version2
#   builtin_code3
# Flatbuffer: root uoffset @0, "TFL3" identifier @4; table =
# soffset -> vtable (u16 vlen, u16 objlen, u16 field offsets);
# vector = u32 len + elements; string = u32 len + bytes + NUL.
# Edit: float constant buffer patch exact; int8/uint8
# quantized constant LOSSY requant (2026-12-28 fix):
# dequantized value edit -> q=round(v/scale+zp) clip,
# scale/zero_point oporibortito, per-tensor + per-channel
# (quantized_dimension), error bound edit result e.
# Onno quantized dtype (int16/int32) ekhono refuse.

TFLITE_DTYPES = {  # TensorType id -> (name, ST dtype, elem bytes)
    0: ("FLOAT32", "F32", 4), 1: ("FLOAT16", "F16", 2),
    2: ("INT32", "I32", 4), 3: ("UINT8", "U8", 1),
    4: ("INT64", "I64", 8), 5: ("STRING", None, None),
    6: ("BOOL", "BOOL", 1), 7: ("INT16", "I16", 2),
    8: ("COMPLEX64", None, 8), 9: ("INT8", "I8", 1),
    10: ("FLOAT64", "F64", 8), 11: ("COMPLEX128", None, 16),
    12: ("UINT64", "U64", 8), 13: ("RESOURCE", None, None),
    14: ("VARIANT", None, None), 15: ("UINT32", "U32", 4),
    16: ("UINT16", "U16", 2), 17: ("INT4", None, None),
    18: ("BFLOAT16", "BF16", 2),
}


class _FB:
    """Minimal flatbuffer reader, bounds-checked. Kono code
    execute hoy na, shudhu offset arithmetic."""

    def __init__(self, data):
        self.d = data

    def _need(self, pos, n):
        if pos < 0 or pos + n > len(self.d):
            raise ValueError(
                f"tflite flatbuffer offset {pos}+{n} file size "
                f"{len(self.d)} er baire (corrupt/truncated)")

    def u8(self, p):
        self._need(p, 1)
        return self.d[p]

    def i8(self, p):
        return struct.unpack_from("<b", self.d, p)[0] \
            if not self._need(p, 1) else None

    def u16(self, p):
        self._need(p, 2)
        return struct.unpack_from("<H", self.d, p)[0]

    def u32(self, p):
        self._need(p, 4)
        return struct.unpack_from("<I", self.d, p)[0]

    def i32(self, p):
        self._need(p, 4)
        return struct.unpack_from("<i", self.d, p)[0]

    def u64(self, p):
        self._need(p, 8)
        return struct.unpack_from("<Q", self.d, p)[0]

    def field(self, table, fid):
        """Field er absolute pos, na thakle None."""
        vtable = table - self.i32(table)
        vlen = self.u16(vtable)
        slot = 4 + 2 * fid
        if slot + 2 > vlen:
            return None
        off = self.u16(vtable + slot)
        return table + off if off else None

    def scalar(self, table, fid, fmt, default):
        p = self.field(table, fid)
        if p is None:
            return default
        size = struct.calcsize(fmt)
        self._need(p, size)
        return struct.unpack_from(fmt, self.d, p)[0]

    def indirect(self, table, fid):
        p = self.field(table, fid)
        return None if p is None else p + self.u32(p)

    def vector(self, table, fid):
        """(elem_start, count) ba None."""
        p = self.indirect(table, fid)
        if p is None:
            return None
        n = self.u32(p)
        if n > (len(self.d) // 1) + 1:
            raise ValueError(f"tflite vector len {n} impossible")
        return p + 4, n

    def vec_scalars(self, table, fid, fmt):
        v = self.vector(table, fid)
        if v is None:
            return []
        start, n = v
        size = struct.calcsize(fmt)
        self._need(start, n * size)
        return list(struct.unpack_from(f"<{n}{fmt[-1]}",
                                       self.d, start)) if n else []

    def vec_tables(self, table, fid):
        v = self.vector(table, fid)
        if v is None:
            return []
        start, n = v
        self._need(start, n * 4)
        return [start + 4 * i + self.u32(start + 4 * i)
                for i in range(n)]

    def string(self, table, fid):
        p = self.indirect(table, fid)
        if p is None:
            return None
        n = self.u32(p)
        self._need(p + 4, n)
        return self.d[p + 4:p + 4 + n].decode("utf-8", "replace")



def _tflite_quant_check(st_dtype, shape, quant):
    """(ok, reason): int8/uint8 per-tensor/per-channel
    requant supported kina, scale/zp proof shoho."""
    if st_dtype not in ("I8", "U8"):
        return False, (f"dtype {st_dtype} quantized requant "
                       f"supported na (shudhu int8/uint8)")
    scale = quant.get("scale") or []
    zp = quant.get("zero_point") or []
    if not scale or not all(np.isfinite(v) and v > 0
                            for v in scale):
        return False, f"scale invalid {scale}"
    lo, hi = (-128, 127) if st_dtype == "I8" else (0, 255)
    if zp and not all(lo <= v <= hi for v in zp):
        return False, f"zero_point dtype range er baire {zp}"
    if len(scale) == 1:
        if len(zp) > 1:
            return False, "per-tensor scale kintu zp onek"
        return True, ""
    dim = quant.get("quantized_dimension", 0)
    if dim < 0:
        dim += len(shape)
    if not (0 <= dim < len(shape)) or len(scale) != shape[dim]:
        return False, (f"per-channel scale len {len(scale)} "
                       f"shape[{dim}]={shape} mile na")
    if zp and len(zp) not in (1, len(scale)):
        return False, f"zero_point len {len(zp)} scale er sathe mile na"
    return True, ""


def _tflite_scale_zp(t):
    """Broadcast-ready (scale, zp) array ba scalar."""
    q = t["quantization"]
    scale = np.asarray(q["scale"], dtype=np.float64)
    zp = np.asarray(q["zero_point"] or [0], dtype=np.float64)
    if scale.size == 1:
        return scale.flat[0], zp.flat[0]
    dim = q["quantized_dimension"]
    if dim < 0:
        dim += len(t["shape"])
    view = [1] * len(t["shape"])
    view[dim] = scale.size
    zp_b = zp.reshape(view) if zp.size == scale.size \
        else zp.flat[0]
    return scale.reshape(view), zp_b


def _tflite_dequant_raw(raw, t):
    arr = decode_st(raw, t["dtype"], t["shape"]) \
        .astype(np.float64)
    if t.get("quantization") and t["quantization"]["scale"]:
        scale, zp = _tflite_scale_zp(t)
        arr = (arr - zp) * scale
    return arr.astype(np.float32)


def _tflite_quant_encode(arr, t):
    """Desired float -> int8/uint8 bytes, scale/zp same.
    LOSSY rounding/clipping, error caller report kore."""
    scale, zp = _tflite_scale_zp(t)
    lo, hi = (-128, 127) if t["dtype"] == "I8" else (0, 255)
    q = np.round(arr.astype(np.float64) / scale + zp) \
        .clip(lo, hi)
    return encode_st(q.astype(np.float32), t["dtype"])


def parse_tflite(path):
    with open(path, "rb") as fh:
        data = fh.read()
    assert len(data) >= 8 and data[4:8] == b"TFL3", \
        "TFL3 identifier nai, tflite na"
    fb = _FB(data)
    root = fb.u32(0)
    fb._need(root, 4)
    version = fb.scalar(root, 0, "<I", 0)
    description = fb.string(root, 3)
    op_codes = []
    for oc in fb.vec_tables(root, 1):
        builtin = fb.scalar(oc, 3, "<i", None)
        if builtin is None:  # purano file: deprecated byte
            builtin = fb.scalar(oc, 0, "<b", 0) & 0xFF
        op_codes.append({"builtin_code": int(builtin),
                         "custom_code": fb.string(oc, 1),
                         "version": fb.scalar(oc, 2, "<i", 1)})
    buffers = []
    for b in fb.vec_tables(root, 4):
        v = fb.vector(b, 0)
        if v is None:
            dpos, dlen = None, 0
        else:
            dpos, dlen = v
            fb._need(dpos, dlen)
        buffers.append({"data_offset": dpos, "data_len": dlen,
                        "ext_offset": fb.scalar(b, 1, "<Q", 0),
                        "ext_size": fb.scalar(b, 2, "<Q", 0)})
    tensors, subgraphs = [], []
    name_counts = {}
    raw_tensors = []
    for si, sg in enumerate(fb.vec_tables(root, 2)):
        sg_name = fb.string(sg, 4) or f"subgraph{si}"
        inputs = fb.vec_scalars(sg, 1, "<i")
        outputs = fb.vec_scalars(sg, 2, "<i")
        ops = fb.vector(sg, 3)
        subgraphs.append({"name": sg_name, "inputs": inputs,
                          "outputs": outputs,
                          "operators": ops[1] if ops else 0})
        for ti, tt in enumerate(fb.vec_tables(sg, 0)):
            shape = fb.vec_scalars(tt, 0, "<i")
            type_id = fb.scalar(tt, 1, "<B", 0)
            buf_idx = fb.scalar(tt, 2, "<I", 0)
            name = fb.string(tt, 3) or ""
            quant = None
            qp = fb.indirect(tt, 4)
            if qp is not None:
                quant = {
                    "min": fb.vec_scalars(qp, 0, "<f"),
                    "max": fb.vec_scalars(qp, 1, "<f"),
                    "scale": fb.vec_scalars(qp, 2, "<f"),
                    "zero_point": fb.vec_scalars(qp, 3, "<q"),
                    "quantized_dimension":
                        fb.scalar(qp, 6, "<i", 0),
                }
                if not any(quant[k] for k in
                           ("min", "max", "scale", "zero_point")):
                    quant = None
            raw_tensors.append({
                "subgraph": sg_name, "subgraph_index": si,
                "tensor_index": ti, "orig_name": name,
                "shape": shape, "type_id": type_id,
                "buffer_index": buf_idx, "quantization": quant,
                "is_variable": bool(fb.scalar(tt, 5, "<B", 0)),
                "has_sparsity": fb.field(tt, 6) is not None,
                "shape_signature": fb.vec_scalars(tt, 7, "<i"),
            })
            name_counts[name] = name_counts.get(name, 0) + 1
    buf_users = {}
    for rt in raw_tensors:
        b = buffers[rt["buffer_index"]] \
            if rt["buffer_index"] < len(buffers) else None
        if b and b["data_len"]:
            buf_users[rt["buffer_index"]] = \
                buf_users.get(rt["buffer_index"], 0) + 1
    params_known = True
    for rt in raw_tensors:
        type_name, st_dtype, elem = TFLITE_DTYPES.get(
            rt["type_id"], (f"TYPE{rt['type_id']}", None, None))
        shape = rt["shape"]
        shape_known = all(d >= 0 for d in shape)
        params = _prod(shape) if shape else 1
        if not shape_known:
            params = 0
        b = buffers[rt["buffer_index"]] \
            if rt["buffer_index"] < len(buffers) else None
        constant = bool(b and b["data_len"])
        expected = params * elem if (elem and shape_known) else None
        quant = rt["quantization"]
        quantized = bool(quant and quant["scale"])
        reasons = []
        if not constant:
            reasons.append("constant weight na (buffer khali/"
                           "activation tensor), edit korar "
                           "weight bytes nai -- edit refuse")
            if b and (b["ext_offset"] or b["ext_size"]):
                reasons.append(
                    f"external/mmap buffer offset="
                    f"{b['ext_offset']} size={b['ext_size']}, "
                    f"file er bhitor data nai -- edit refuse")
        if rt["buffer_index"] >= len(buffers):
            reasons.append(f"buffer index {rt['buffer_index']} "
                           f"buffers {len(buffers)} er baire")
            params_known = False
        if not shape_known:
            reasons.append(f"shape e dynamic dim {shape}, "
                           f"params exact na")
            if constant:
                params_known = False
        if st_dtype is None:
            reasons.append(f"dtype {type_name} exact numpy "
                           f"decode/encode nai, edit refuse")
        if constant and expected is not None \
                and b["data_len"] != expected:
            reasons.append(
                f"buffer bytes {b['data_len']} != shape*dtype "
                f"{expected}, offset proof exact na -- refuse")
            params_known = False
        quant_requant = False
        if quantized:
            ok, why = _tflite_quant_check(
                st_dtype, shape, quant)
            quant_requant = ok
            if not ok:
                reasons.append(
                    "quantized tensor requant refuse: " + why)
        if not quantized and \
                st_dtype not in ("F32", "F16", "F64", "BF16"):
            if constant:
                reasons.append(
                    f"dtype {type_name} float na, ei round e "
                    f"shudhu float constant edit supported")
        if rt["has_sparsity"]:
            reasons.append("sparsity-compressed tensor, buffer "
                           "dense weight na -- edit refuse")
        if rt["is_variable"]:
            reasons.append("variable tensor, constant weight na -- edit refuse")
        if constant and buf_users.get(rt["buffer_index"], 0) > 1:
            reasons.append(
                f"buffer {rt['buffer_index']} "
                f"{buf_users[rt['buffer_index']]} tensor share "
                f"kore, ekta edit korle onno tao bodle jabe "
                f"-- refuse")
        editable = constant and not reasons
        name = rt["orig_name"]
        if not name or name_counts.get(name, 0) > 1:
            name = (f"{rt['subgraph']}.tensor"
                    f"{rt['tensor_index']}"
                    + (f":{name}" if name else ""))
        g, role = infer_group_role(rt["orig_name"] or name)
        tensors.append({
            "name": name, "shape": shape,
            "dtype": st_dtype or type_name,
            "params": params if constant else 0,
            "shape_params": params,
            "bytes": b["data_len"] if b else 0,
            "file_offset": b["data_offset"] if b else 0,
            "quantized": quantized, "editable": editable,
            "edit_lossy": bool(quantized and quant_requant),
            "group": g, "role": role,
            "subgraph": rt["subgraph"],
            "buffer_index": rt["buffer_index"],
            "quantization": quant,
            "is_variable": rt["is_variable"],
            "_stats_ok": bool(constant and st_dtype),
            **({"edit_refuse_reason": "; ".join(reasons)}
               if reasons else {}),
        })
    const_params = sum(t["params"] for t in tensors)
    meta = {"params_known": params_known,
            "tflite_version": version,
            "description": description,
            "operator_codes": op_codes[:64],
            "operator_code_count": len(op_codes),
            "subgraphs": subgraphs,
            "buffer_count": len(buffers),
            "constant_tensors": sum(
                1 for t in tensors if t["bytes"]),
            "activation_tensors": sum(
                1 for t in tensors if not t["bytes"]),
            "constant_params": const_params,
            "quantized_tensors": sum(
                1 for t in tensors if t["quantized"]),
            "editable_tensors": sum(
                1 for t in tensors if t["editable"])}
    warnings = ["params = constant weight tensor er jogfol; "
                "activation tensor shape ache kintu params 0 "
                "(weight na)"]
    if meta["quantized_tensors"]:
        warnings.append("int8/uint8 quantized tensor LOSSY "
                        "requant edit (scale/zp same, error "
                        "bound report); onno quant refuse")
    return {"format": "tflite", "metadata": meta,
            "tensors": tensors, "warnings": warnings}


def _tflite_decode(path, t):
    if not t["bytes"] or t["dtype"] not in ST_DTYPES:
        return None
    with open(path, "rb") as f:
        f.seek(t["file_offset"])
        raw = f.read(t["bytes"])
    try:
        return _tflite_dequant_raw(raw, t)
    except Exception:
        return None


# ---------------- PyTorch zip: pickle STATIC analysis -------
# pickletools.genops diye opcode stack simulate hoy, pickle
# KOKHONO execute/unpickle hoy na (REDUCE shudhu known torch
# rebuild pattern chinle abstract tensor banay, onno sob
# unknown/dangerous mark). Mapping proof exact holei storage
# byte patch edit: data.pkl complete parse + prottek tensor er
# storage key->zip entry, dtype, numel, offset, contiguous
# stride, overlap nai -- ekta o proof na hole recognised-only.

_TORCH_STORAGE_DTYPES = {
    "FloatStorage": "F32", "DoubleStorage": "F64",
    "HalfStorage": "F16", "BFloat16Storage": "BF16",
    "LongStorage": "I64", "IntStorage": "I32",
    "ShortStorage": "I16", "CharStorage": "I8",
    "ByteStorage": "U8", "BoolStorage": "BOOL",
    "UInt16Storage": "U16", "UInt32Storage": "U32",
    "UInt64Storage": "U64",
}
_TORCH_DTYPE_NAMES = {
    "float32": "F32", "float": "F32", "float64": "F64",
    "double": "F64", "float16": "F16", "half": "F16",
    "bfloat16": "BF16", "int64": "I64", "long": "I64",
    "int32": "I32", "int": "I32", "int16": "I16",
    "short": "I16", "int8": "I8", "uint8": "U8",
    "uint16": "U16", "uint32": "U32", "uint64": "U64",
    "bool": "BOOL",
}
_MARK = ("mark", None)


def _abstract_pickle(data):
    """Return (value, complete, notes). Value abstract tuple:
    (kind, payload) kind: const/global/storage/tensor/dict/
    list/tuple/set/unknown. Execute kichui hoy na."""
    stack, memo, notes = [], {}, []
    complete = True

    def pop():
        return stack.pop() if stack else ("unknown", "underflow")

    def pop_mark():
        items = []
        while stack and stack[-1] is not _MARK:
            items.append(stack.pop())
        if stack:
            stack.pop()
        else:
            notes.append("mark chara pop_mark")
        return list(reversed(items))

    def const(v):
        return ("const", v)

    def as_int(v):
        return v[1] if v[0] == "const" and isinstance(
            v[1], int) and not isinstance(v[1], bool) else None

    def as_seq_ints(v):
        if v[0] in ("tuple", "list"):
            vals = [as_int(x) for x in v[1]]
            return vals if all(x is not None for x in vals) else None
        return None

    def reduce_known(fn, args):
        nonlocal complete
        if fn[0] != "global":
            complete = False
            notes.append("unknown callable REDUCE")
            return ("unknown", "reduce-unknown-callable")
        name = fn[1]
        short = name.rsplit(".", 1)[-1]
        argv = args[1] if args[0] in ("tuple", "list") else []
        if name in ("collections.OrderedDict", "builtins.dict",
                    "__builtin__.dict"):
            return ("dict", [])
        if short in ("_rebuild_tensor_v2", "_rebuild_tensor") \
                and len(argv) >= 4:
            storage, offset = argv[0], as_int(argv[1])
            size, stride = as_seq_ints(argv[2]), \
                as_seq_ints(argv[3])
            if storage[0] != "storage" or offset is None \
                    or size is None:
                complete = False
                notes.append(f"{short} args proof hoy nai")
                return ("unknown", short)
            return ("tensor", {"storage": storage[1],
                               "storage_offset": offset,
                               "shape": size, "stride": stride})
        if short in ("_rebuild_parameter",
                     "_rebuild_parameter_with_state") and argv:
            return argv[0] if argv[0][0] == "tensor" \
                else ("unknown", short)
        if short == "_rebuild_meta_tensor_no_storage":
            complete = False
            notes.append("meta tensor, storage nai")
            return ("unknown", short)
        if "qtensor" in short.lower() or \
                "quantized" in short.lower():
            complete = False
            notes.append(f"quantized rebuild {short} refuse")
            return ("unknown", short)
        if short in ("OrderedDict",):
            return ("dict", [])
        complete = False
        notes.append(f"unknown/dangerous REDUCE {name} "
                     f"(execute hoy nai)")
        return ("unknown", name)

    try:
        ops = list(pickletools.genops(data))
    except Exception as e:  # noqa: BLE001
        return ("unknown", "genops-fail"), False, \
            [f"pickle opcode scan fail: {str(e)[:160]}"]
    result = ("unknown", "no-stop")
    for op, arg, _pos in ops:
        n = op.name
        if n in ("PROTO", "FRAME"):
            continue
        elif n == "STOP":
            result = pop()
            break
        elif n == "MARK":
            stack.append(_MARK)
        elif n == "POP":
            pop()
        elif n == "POP_MARK":
            pop_mark()
        elif n == "DUP":
            stack.append(stack[-1] if stack else
                         ("unknown", "dup-empty"))
        elif n == "NONE":
            stack.append(const(None))
        elif n == "NEWTRUE":
            stack.append(const(True))
        elif n == "NEWFALSE":
            stack.append(const(False))
        elif n in ("INT", "BININT", "BININT1", "BININT2",
                   "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT"):
            stack.append(const(arg))
        elif n in ("STRING", "BINSTRING", "SHORT_BINSTRING",
                   "UNICODE", "BINUNICODE", "SHORT_BINUNICODE",
                   "BINUNICODE8", "BINBYTES", "SHORT_BINBYTES",
                   "BINBYTES8", "BYTEARRAY8", "SHORT_BINBYTES"):
            stack.append(const(arg))
        elif n == "EMPTY_LIST":
            stack.append(("list", []))
        elif n == "EMPTY_TUPLE":
            stack.append(("tuple", []))
        elif n == "EMPTY_DICT":
            stack.append(("dict", []))
        elif n == "EMPTY_SET":
            stack.append(("set", []))
        elif n == "APPEND":
            v, lst = pop(), stack[-1] if stack else None
            if lst and lst[0] == "list":
                lst[1].append(v)
            else:
                complete = False
                notes.append("APPEND non-list e")
        elif n == "APPENDS":
            items = pop_mark()
            lst = stack[-1] if stack else None
            if lst and lst[0] == "list":
                lst[1].extend(items)
            else:
                complete = False
        elif n == "ADDITEMS":
            items = pop_mark()
            s = stack[-1] if stack else None
            if s and s[0] == "set":
                s[1].extend(items)
            else:
                complete = False
        elif n == "LIST":
            stack.append(("list", pop_mark()))
        elif n == "TUPLE":
            stack.append(("tuple", pop_mark()))
        elif n in ("TUPLE1", "TUPLE2", "TUPLE3"):
            k = int(n[-1])
            items = [pop() for _ in range(k)][::-1]
            stack.append(("tuple", items))
        elif n == "DICT":
            items = pop_mark()
            pairs = [(items[i], items[i + 1])
                     for i in range(0, len(items) - 1, 2)]
            stack.append(("dict", pairs))
        elif n == "SETITEM":
            v, k = pop(), pop()
            d = stack[-1] if stack else None
            if d and d[0] == "dict":
                d[1].append((k, v))
            else:
                complete = False
                notes.append("SETITEM non-dict e")
        elif n == "SETITEMS":
            items = pop_mark()
            d = stack[-1] if stack else None
            if d and d[0] == "dict":
                d[1].extend((items[i], items[i + 1])
                            for i in range(0, len(items) - 1, 2))
            else:
                complete = False
        elif n == "GLOBAL":
            stack.append(("global",
                          str(arg).replace(" ", ".", 1)))
        elif n == "STACK_GLOBAL":
            gname, module = pop(), pop()
            if gname[0] == "const" and module[0] == "const":
                stack.append(("global",
                              f"{module[1]}.{gname[1]}"))
            else:
                complete = False
                stack.append(("unknown", "stack-global"))
        elif n in ("EXT1", "EXT2", "EXT4"):
            complete = False
            notes.append("extension registry global unknown")
            stack.append(("unknown", n))
        elif n == "REDUCE":
            args, fn = pop(), pop()
            stack.append(reduce_known(fn, args))
        elif n == "BUILD":
            state, obj = pop(), pop()
            if obj[0] in ("dict", "tensor", "list"):
                stack.append(obj)
            else:
                complete = False
                notes.append("BUILD unknown object e")
                stack.append(("unknown", "build"))
        elif n in ("OBJ", "INST", "NEWOBJ", "NEWOBJ_EX"):
            complete = False
            notes.append(f"{n} object construction unknown "
                         f"(execute hoy nai)")
            if n == "OBJ":
                pop_mark()
            elif n == "NEWOBJ":
                pop(); pop()
            elif n == "NEWOBJ_EX":
                pop(); pop(); pop()
            stack.append(("unknown", n))
        elif n in ("PERSID", "BINPERSID"):
            pid = const(arg) if n == "PERSID" else pop()
            stack.append(_storage_from_pid(pid, notes))
            if stack[-1][0] != "storage":
                complete = False
        elif n in ("GET", "BINGET", "LONG_BINGET"):
            key = int(arg)
            if key in memo:
                stack.append(memo[key])
            else:
                complete = False
                notes.append(f"memo {key} nai")
                stack.append(("unknown", "memo-miss"))
        elif n in ("PUT", "BINPUT", "LONG_BINPUT"):
            if stack:
                memo[int(arg)] = stack[-1]
        elif n == "MEMOIZE":
            if stack:
                memo[len(memo)] = stack[-1]
        else:
            complete = False
            notes.append(f"unsupported opcode {n}")
            stack.append(("unknown", n))
    else:
        complete = False
        notes.append("STOP opcode nai, pickle truncated")
    return result, complete, notes


def _storage_from_pid(pid, notes):
    """persistent_id tuple: ('storage', StorageType, key,
    location, numel) -- type global ba string hote pare."""
    if pid[0] not in ("tuple", "list") or len(pid[1]) < 3:
        notes.append("persistent_id storage tuple na")
        return ("unknown", "persid")
    items = pid[1]
    tag = items[0][1] if items[0][0] == "const" else None
    if tag != "storage":
        notes.append(f"persistent_id tag {tag!r} storage na")
        return ("unknown", "persid-tag")
    stype = items[1]
    type_name = stype[1] if stype[0] in ("global", "const") \
        else None
    short = str(type_name).rsplit(".", 1)[-1] if type_name else ""
    dtype = _TORCH_STORAGE_DTYPES.get(short)
    key = items[2][1] if items[2][0] == "const" else None
    location = items[3][1] if len(items) > 3 \
        and items[3][0] == "const" else None
    if isinstance(location, tuple):
        location = str(location)
    numel = items[4][1] if len(items) > 4 \
        and items[4][0] == "const" \
        and isinstance(items[4][1], int) else None
    # kichu version e dtype alada element hishebe ashe
    if dtype is None:
        for it in items[2:]:
            cand = it[1] if it[0] in ("global", "const") else None
            cand_short = str(cand).rsplit(".", 1)[-1].lower() \
                if cand else ""
            if cand_short in _TORCH_DTYPE_NAMES:
                dtype = _TORCH_DTYPE_NAMES[cand_short]
                break
    if key is None:
        notes.append("storage key const na")
        return ("unknown", "storage-key")
    return ("storage", {"key": str(key), "storage_type": short,
                        "dtype": dtype, "location": location,
                        "numel": numel})


def _flatten_abstract(value, prefix, out, notes):
    if value[0] == "tensor":
        out.append((prefix or "tensor", value[1]))
    elif value[0] == "dict":
        for k, v in value[1]:
            key = k[1] if k[0] == "const" else None
            if key is None:
                notes.append("dict key const string na")
                continue
            name = f"{prefix}.{key}" if prefix else str(key)
            _flatten_abstract(v, name, out, notes)
    elif value[0] == "unknown":
        notes.append(f"unknown value {prefix or '<root>'}: "
                     f"{value[1]}")
    else:
        notes.append(f"non-tensor value {prefix or '<root>'} "
                     f"({value[0]}), tensor map e na")


def _contiguous_stride(shape):
    stride, acc = [], 1
    for d in reversed(shape):
        stride.append(acc)
        acc *= max(d, 1)
    return list(reversed(stride))


def _pytorch_zip_tensors(path, infos, names, meta):
    """Static map proof hole tensor list, na hole None +
    meta te candidate/note. Edit proof criteria strict."""
    pkl_names = [n for n in names
                 if os.path.basename(n) == "data.pkl"]
    if not pkl_names:
        meta["static_map"] = "data.pkl nai"
        return None
    with zipfile.ZipFile(path) as z:
        pkl_info = z.getinfo(pkl_names[0])
        if pkl_info.file_size > (64 << 20):
            meta["static_map"] = "data.pkl 64MB er boro, scan na"
            return None
        pkl_data = z.read(pkl_names[0])
    value, complete, notes = _abstract_pickle(pkl_data)
    flat, flat_notes = [], []
    _flatten_abstract(value, "", flat, flat_notes)
    notes = notes + flat_notes
    meta["pickle_static_complete"] = complete
    meta["pickle_static_notes"] = list(dict.fromkeys(notes))[:24]
    meta["tensor_candidates"] = [
        {"name": n, "shape": t["shape"],
         "storage_key": t["storage"]["key"],
         "storage_type": t["storage"]["storage_type"],
         "dtype": t["storage"]["dtype"],
         "storage_offset": t["storage_offset"],
         "stride": t["stride"]} for n, t in flat[:64]]
    if not complete or not flat:
        return None
    # non-tensor/unknown value thakle o tensor proof hote pare,
    # kintu unknown value tensor lukiye thakte pare bole strict:
    if any("unknown value" in x for x in notes):
        return None
    byte_order = str(meta.get("byteorder", "")).lower()
    if byte_order not in ("little", "big"):
        meta["static_map"] = ("byteorder entry nai/unknown, "
                              "dtype byte proof exact na")
        return None
    entry_by_key = {}
    for i in infos:
        m = re.search(r"(?:^|/)data/([^/]+)$", i.filename)
        if m and os.path.basename(i.filename) != "data.pkl":
            entry_by_key.setdefault(m.group(1), []).append(i)
    tensors, spans = [], {}
    seen_names = set()
    for name, t in flat:
        if name in seen_names:
            meta["static_map"] = f"duplicate tensor name {name}"
            return None
        seen_names.add(name)
        st = t["storage"]
        dtype = st["dtype"]
        if dtype is None or dtype not in ST_DTYPES:
            meta["static_map"] = (
                f"{name} storage type {st['storage_type']!r} "
                f"dtype proof hoy nai (untyped/quantized/"
                f"complex hote pare)")
            return None
        entries = entry_by_key.get(st["key"], [])
        if len(entries) != 1:
            meta["static_map"] = (
                f"{name} storage key {st['key']!r} zip entry "
                f"{len(entries)} ta, exact 1 ta lagbe")
            return None
        entry = entries[0]
        elem = ST_DTYPES[dtype][1]
        if entry.file_size % elem:
            meta["static_map"] = (
                f"{name} storage bytes {entry.file_size} dtype "
                f"elem {elem} diye bhag jay na")
            return None
        storage_numel = entry.file_size // elem
        if st["numel"] is not None and st["numel"] != storage_numel:
            meta["static_map"] = (
                f"{name} persistent numel {st['numel']} != "
                f"entry numel {storage_numel}")
            return None
        shape = t["shape"]
        if any(d < 0 for d in shape):
            meta["static_map"] = f"{name} shape negative {shape}"
            return None
        params = _prod(shape) if shape else 1
        offset = t["storage_offset"]
        stride = t["stride"]
        contiguous = stride is None or \
            list(stride) == _contiguous_stride(shape) or \
            params <= 1
        reasons = []
        if offset < 0 or offset + params > storage_numel:
            meta["static_map"] = (
                f"{name} offset {offset}+params {params} "
                f"storage numel {storage_numel} er baire")
            return None
        if not contiguous:
            reasons.append(
                f"stride {stride} contiguous na, scattered "
                f"storage patch ei round e refuse "
                f"(inspect/shape known)")
        span = (offset, offset + params)
        for (s0, s1, other) in spans.get(entry.filename, []):
            if span[0] < s1 and s0 < span[1]:
                reasons.append(
                    f"storage span {other} er sathe overlap "
                    f"(tied/shared view), ekta edit korle "
                    f"onno tao bodlabe -- refuse")
        spans.setdefault(entry.filename, []).append(
            (span[0], span[1], name))
        g, role = infer_group_role(name)
        tensors.append({
            "name": name, "shape": shape, "dtype": dtype,
            "params": params, "bytes": params * elem,
            "file_offset": entry.header_offset,
            "quantized": False, "editable": not reasons,
            "group": g, "role": role,
            "entry": entry.filename,
            "_entry": entry.filename,
            "_storage_offset_elems": offset,
            "_storage_numel": storage_numel,
            "_byte_order": byte_order,
            "_stats_ok": contiguous,
            **({"edit_refuse_reason": "; ".join(reasons)}
               if reasons else {}),
        })
    # overlap dutu tensor kei refuse (prothom ta jeno escape
    # na kore): span map diye post-pass
    by_entry = {}
    for t in tensors:
        by_entry.setdefault(t["_entry"], []).append(t)
    for group in by_entry.values():
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                a0 = a["_storage_offset_elems"]
                b0 = b["_storage_offset_elems"]
                if a0 < b0 + b["params"] and b0 < a0 + a["params"]:
                    for t, other in ((a, b), (b, a)):
                        if "overlap" not in t.get(
                                "edit_refuse_reason", ""):
                            t["edit_refuse_reason"] = (
                                t.get("edit_refuse_reason", "")
                                + f"; storage span "
                                f"{other['name']} er sathe "
                                f"overlap (tied/shared view) "
                                f"-- refuse").lstrip("; ")
                        t["editable"] = False
    meta["params_known"] = True
    meta["tensor_shapes_known"] = True
    meta["static_map"] = ("proof exact: data.pkl static parse "
                          "complete, storage key/dtype/numel/"
                          "offset/stride sob milse, pickle "
                          "execute hoy nai")
    return tensors


def _pytorch_decode(path, t):
    if not t.get("_entry") or not t.get("_stats_ok", True):
        return None
    with zipfile.ZipFile(path) as z:
        raw_all = z.read(t["_entry"])
    elem = ST_DTYPES[t["dtype"]][1]
    start = t["_storage_offset_elems"] * elem
    raw = raw_all[start:start + t["bytes"]]
    if len(raw) != t["bytes"]:
        return None
    arr = _raw_decode(raw, t["dtype"], t["shape"],
                      t.get("_byte_order", "little"))
    return arr.astype(np.float32) \
        if arr.dtype != np.float32 else arr


def _pytorch_rebuild(path, info, edited, by_name):
    """Zip rebuild: unedited entry content byte-identical
    (compress_type/date/attr preserve), edited tensor er
    storage entry te shudhu oi span patch. data.pkl oporibortito,
    tai pickle mapping output eo same proof."""
    patches = {}  # entry -> {byte_offset: raw}
    for name, arr in edited.items():
        t = by_name[name]
        raw = _raw_encode(arr, t["dtype"],
                          t.get("_byte_order", "little"))
        assert len(raw) == t["bytes"]
        elem = ST_DTYPES[t["dtype"]][1]
        patches.setdefault(t["_entry"], {})[
            t["_storage_offset_elems"] * elem] = raw
    import io
    buf = io.BytesIO()
    with zipfile.ZipFile(path) as zin, \
            zipfile.ZipFile(buf, "w") as zout:
        for item in zin.infolist():
            content = zin.read(item.filename)
            if item.filename in patches:
                content = bytearray(content)
                for off, raw in patches[item.filename].items():
                    content[off:off + len(raw)] = raw
                content = bytes(content)
            new_info = zipfile.ZipInfo(item.filename,
                                       date_time=item.date_time)
            new_info.compress_type = item.compress_type
            new_info.external_attr = item.external_attr
            new_info.internal_attr = item.internal_attr
            new_info.create_system = item.create_system
            zout.writestr(new_info, content)
    return buf.getvalue()


# ---------------- universal inspect / load / edit ----------------

def detect_format(path, manifest=None):
    if manifest:
        return "raw-bin"
    if _is_shard_index(path):
        return "safetensors-sharded"
    if os.path.isdir(path):
        raise ValueError(
            f"directory te model.safetensors.index.json nai: {path}")
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:4] == b"GGUF":
        return "gguf"
    if head[:4] == b"CCAI":
        return "ccai"
    if head[4:8] == b"TFL3":
        return "tflite"
    if head[:2] == b"PK":
        names = _npz_entry_names(path) \
            if zipfile.is_zipfile(path) else []
        is_torch = any(os.path.basename(n) == "data.pkl"
                       or re.search(r"(?:^|/)data/[^/]+$", n)
                       for n in names)
        if not is_torch and any(n.lower().endswith(".npy")
                                for n in names):
            return "npz"
        info = parse_pytorch_bin(path)
        return info["format"]  # pytorch-bin-zip / zip-archive
    if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
        return "pytorch-bin-pickle"
    # safetensors: u64 header len, tarpor JSON '{'
    if len(head) >= 9:
        hlen = struct.unpack("<Q", head[:8])[0]
        if 1 < hlen < (1 << 28) and head[8:9] == b"{":
            return "safetensors"
    # ONNX: magic nai, protobuf structure diye chinte hoy.
    # Strict parse pass korlei onnx (ir_version+graph+node/
    # initializer/input), random raw bytes e false positive na.
    try:
        parse_onnx(path)
        return "onnx"
    except Exception:
        pass
    if find_manifest(path):
        return "raw-bin"
    if path.lower().endswith(".bin"):
        raise ValueError(
            f"raw .bin ambiguous: header nai, sidecar manifest "
            f"lagbe ({path}.json ba "
            f"{os.path.splitext(path)[0]}.json) -- manifest "
            f"chara shape/dtype guess kore edit hobe na")
    raise ValueError(f"format bujha gelo na: {path} head={head[:8]!r}")


def parse(path, manifest=None):
    fmt = detect_format(path, manifest=manifest)
    if fmt == "raw-bin":
        return parse_raw_bin(path, manifest=manifest)
    return {"gguf": parse_gguf, "ccai": parse_ccai,
            "safetensors": parse_safetensors,
            "safetensors-sharded": parse_sharded_safetensors,
            "npz": parse_npz,
            "onnx": parse_onnx, "tflite": parse_tflite,
            "pytorch-bin-zip": parse_pytorch_bin,
            "pytorch-bin-pickle": parse_pytorch_bin,
            "zip-archive": parse_pytorch_bin}[fmt](path)


def read_tensor(path, info, t):
    """Float32 numpy array, ba None (quantized/unsupported/
    recognised-only format)."""
    if info["format"] == "onnx":
        return _onnx_decode(path, t)
    if info["format"] == "npz":
        return _npz_decode(path, t)
    if info["format"] == "tflite":
        return _tflite_decode(path, t)
    if info["format"] == "pytorch-bin-zip":
        return _pytorch_decode(path, t)
    if info["format"] in ("pytorch-bin-pickle", "zip-archive"):
        return None
    src_path = t.get("_shard_path") or path
    if info["format"] == "safetensors-sharded" \
            and not t.get("_shard_path"):
        return None
    with open(src_path, "rb") as f:
        f.seek(t["file_offset"])
        raw = f.read(t["bytes"])
    if info["format"] == "raw-bin":
        arr = _raw_decode(raw, t["dtype"], t["shape"],
                          info.get("_byte_order", "little"))
        return arr.astype(np.float32) \
            if arr.dtype != np.float32 else arr
    if info["format"] in ("safetensors", "safetensors-sharded"):
        arr = decode_st(raw, t["dtype"], t["shape"])
        return arr.astype(np.float32) if arr.dtype != np.float32 \
            else arr
    if info["format"] == "gguf":
        return gguf_decode(raw, t["dtype"], t["shape"])
    return np.frombuffer(raw, dtype="<f4").reshape(t["shape"]).copy()


def inspect_universal(path, stats_cap_bytes=64 << 20,
                      manifest=None):
    info = parse(path, manifest=manifest)
    tensors = []
    for t in info["tensors"]:
        row = {k: t[k] for k in ("name", "shape", "dtype", "params",
                                 "bytes", "group", "role",
                                 "quantized", "editable")}
        if t.get("edit_refuse_reason"):
            row["edit_refuse_reason"] = t["edit_refuse_reason"]
        for k in ("shard", "entry", "external", "subgraph",
                  "buffer_index", "quantization",
                  "is_variable", "shape_params",
                  "decode_supported", "edit_lossy"):
            if t.get(k) not in (None, "", False):
                row[k] = t[k]
        if (t["editable"] or t.get("_stats_ok")
                or t.get("decode_supported")) \
                and t["bytes"] <= stats_cap_bytes:
            arr = read_tensor(path, info, t)
            if arr is not None and arr.size:
                a = arr.astype(np.float64)
                nonfinite = int((~np.isfinite(a)).sum())

                def _fin(x, nd):
                    x = float(x)
                    return round(x, nd) if math.isfinite(x) else None
                row.update({
                    "mean": _fin(a.mean(), 6),
                    "std": _fin(a.std(), 6),
                    "min": _fin(a.min(), 4),
                    "max": _fin(a.max(), 4),
                    "norm": _fin(np.linalg.norm(a), 3),
                })
                if nonfinite:
                    # NaN/Inf weight ache: stats None, count
                    # shoho -- json e NaN literal (invalid
                    # strict JSON) jabe na, lukano o hobe na
                    row["nonfinite_count"] = nonfinite
        tensors.append(row)
    groups = {}
    for t in tensors:
        g = groups.setdefault(t["group"], {"params": 0, "tensors": []})
        g["params"] += t["params"]
        g["tensors"].append(t["name"])
    meta = info.get("metadata", {})
    # tokenizer vocab moto lomba list report e na
    meta_small = {}
    for k, v in meta.items():
        if isinstance(v, dict) and "array_len" in v:
            continue
        if isinstance(v, list) and len(v) > 16:
            continue
        if isinstance(v, dict) and len(v) > 64:
            v = {"count": len(v),
                 "head": dict(list(v.items())[:8])}
        meta_small[k] = v
    suspect = [t["name"] for t in info["tensors"]
               if t.get("_params_suspect")]
    warnings = list(info.get("warnings", []))
    if suspect:
        warnings.append(
            f"corrupt tensor {suspect}: shape/bytes mile na, "
            f"params_known=false (params jogfol bishwasjoggo na)")
    hash_path = info.get("_index_path", path)
    total_bytes = (meta.get("shard_bytes_present", 0)
                   + os.path.getsize(hash_path)) \
        if info["format"] == "safetensors-sharded" \
        else os.path.getsize(path)
    return {
        "schema": "chromamind.weight-editor/3-universal",
        "checkpoint": path, "format": info["format"],
        "params_known": meta.get("params_known", True)
        and not suspect,
        "warnings": warnings,
        "sha256": sha256(hash_path), "md5": md5(hash_path),
        "bytes": total_bytes,
        "metadata": json_safe(meta_small),
        "params": sum(t["params"] for t in tensors),
        "tensor_count": len(tensors),
        "dtype_counts": {d: sum(1 for t in tensors
                                if t["dtype"] == d)
                         for d in sorted({t["dtype"]
                                          for t in tensors})},
        "groups": groups, "tensors": tensors,
    }


def edit_universal(path, recipe, out_path, manifest=None):
    """Recipe ops on a copy. Original + source hash unchanged.
    Raw-bin hole output er pashe manifest copy o lekha hoy
    (out.json), nahole output nijei pora jeto na. Sharded
    safetensors hole out_path = output DIRECTORY (ba output
    index.json path): puro shard set + index copy hoye edited
    tensor copied shard e patch hoy. ONNX external thakle
    output self-contained embedded, resolve na hole refuse."""
    if same_path(out_path, path):
        raise ValueError(
            "out == input (symlink/hardlink shoho), original "
            "overwrite refuse")
    info = parse(path, manifest=manifest)
    if info["format"] != "safetensors-sharded":
        # backup-copy semantics: existing file chupchap
        # clobber hobe na (sharded/manifest e age thekei chilo)
        if os.path.lexists(out_path):
            raise ValueError(
                f"output age thekei ache {out_path}, overwrite "
                f"refuse -- notun naam dao ba age soriye nao")
        for t in info["tensors"]:
            ext = t.get("_external_path")
            if ext and same_path(out_path, ext):
                raise ValueError(
                    "out == onnx external data file, overwrite refuse")
        if manifest and same_path(out_path, manifest):
            raise ValueError("out == manifest, overwrite refuse")
    if info.get("edit_refuse_reason"):
        raise ValueError(info["edit_refuse_reason"])
    shard_out_dir = shard_index_out = None
    if info["format"] == "safetensors-sharded":
        meta = info["metadata"]
        if meta["missing_shards"] or meta["refused_shards"]:
            raise ValueError(
                f"sharded edit refuse: missing={meta['missing_shards']} "
                f"refused={meta['refused_shards']} -- incomplete "
                f"set copy kore fake complete output hobe na")
        if out_path.lower().endswith(".json"):
            shard_out_dir = os.path.dirname(
                os.path.abspath(out_path))
            shard_index_out = os.path.abspath(out_path)
        else:
            shard_out_dir = os.path.abspath(out_path)
            shard_index_out = os.path.join(
                shard_out_dir,
                os.path.basename(info["_index_path"]))
        if os.path.isfile(shard_out_dir):
            raise ValueError(
                f"sharded output dir {shard_out_dir} age thekei "
                f"ekta file, overwrite refuse")
        assert os.path.realpath(shard_out_dir) != \
            os.path.realpath(info["_base_dir"]), \
            "output dir == input dir, original shard overwrite refuse"
        for shard in meta["shards"]:
            target = os.path.join(shard_out_dir, shard)
            assert not any(same_path(target, p) for p in
                           info["_shard_paths"].values()), \
                "output shard == original shard, overwrite refuse"
            assert not os.path.exists(target), \
                f"output shard age thekei ache {target}, " \
                f"overwrite refuse"
        assert not os.path.exists(shard_index_out), \
            f"output index age thekei ache {shard_index_out}, " \
            f"overwrite refuse"
    if info["format"] == "onnx":
        bad_ext = [t for t in info["tensors"]
                   if t.get("external")
                   and not t.get("_external_path")]
        if bad_ext:
            raise ValueError(
                "onnx edit refuse: self-contained copy banano "
                "jay nai, unresolved external tensor: " +
                "; ".join(f"{t['name']} ({t['external']['status']})"
                          for t in bad_ext))
    manifest_out = None
    if info["format"] == "raw-bin":
        manifest_out = out_path + ".json"
        assert not same_path(manifest_out,
                             info["_manifest_path"]), \
            "output manifest == input manifest, overwrite refuse"
        assert not os.path.exists(manifest_out), \
            f"output manifest age thekei ache {manifest_out}, " \
            f"overwrite refuse"
    by_name = {t["name"]: t for t in info["tensors"]}
    if len(by_name) != len(info["tensors"]):
        raise ValueError(
            "tensor name duplicate, edit ambiguous refuse")
    # edited arrays (float32), shuru te khali = raw preserve
    edited = {}
    sources = {}
    if not isinstance(recipe, dict):
        raise ValueError(
            f"recipe JSON object lagbe, {type(recipe).__name__} "
            f"na")
    ops = recipe.get("ops")
    if not isinstance(ops, list) or not ops:
        raise ValueError("recipe ops khali/list na: edit korar "
                         "kichu nai, copy banano refuse")
    for op in ops:
        if not isinstance(op, dict):
            raise ValueError(f"recipe op object na: {op!r}")
        unknown_keys = set(op) - {"op", "select", "alpha",
                                  "source", "source_manifest"}
        if unknown_keys:
            # mask er moto key chupchap ignore hole user bhabbe
            # masked edit hoyeche, asole full tensor bodleche
            raise ValueError(
                f"recipe op e unknown key {sorted(unknown_keys)}: "
                f"ignore kore fake edit hobe na, refuse")
        kind, sel = op.get("op"), op.get("select", "*")
        if kind not in ("scale", "zero", "blend_toward",
                        "amplify", "replace"):
            raise ValueError(f"unknown op {kind}")
        if not isinstance(sel, str) or not sel:
            raise ValueError(f"recipe select {sel!r} glob string na")
        raw_alpha = op.get("alpha", 0.0)
        if isinstance(raw_alpha, bool) or \
                not isinstance(raw_alpha, (int, float)):
            raise ValueError(
                f"alpha {raw_alpha!r} number na (string/bool/"
                f"null alpha refuse)")
        alpha = float(raw_alpha)
        if not math.isfinite(alpha):
            raise ValueError(
                f"alpha {alpha} finite na: inf/nan weight "
                f"banano refuse")
        src_info = src_by_name = None
        if kind in ("blend_toward", "amplify", "replace"):
            sp = op.get("source")
            if not isinstance(sp, str) or not sp:
                raise ValueError(
                    f"{kind} op e source path lagbe")
            if same_path(sp, path):
                raise ValueError(
                    "source == model (symlink/hardlink shoho), "
                    "refuse")
            if same_path(sp, out_path):
                raise ValueError("source == out, refuse")
            if sp not in sources:
                si = parse(sp, manifest=op.get("source_manifest"))
                sources[sp] = (si, {t["name"]: t
                                    for t in si["tensors"]})
            src_info, src_by_name = sources[sp]
        hit = 0
        for name, t in by_name.items():
            if not fnmatch.fnmatch(name, sel):
                continue
            if not t["editable"]:
                raise ValueError(
                    f"{name} dtype {t['dtype']}: " +
                    (t.get("edit_refuse_reason") or
                     "quantized, direct edit refuse "
                     "(dequant/requant lagbe)"))
            cur = edited.get(name)
            if cur is None:
                cur = read_tensor(path, info, t)
                assert cur is not None, \
                    f"{name} decode hoy na, edit refuse"
            if kind == "scale":
                edited[name] = cur * alpha
            elif kind == "zero":
                edited[name] = np.zeros_like(cur)
            elif kind in ("blend_toward", "amplify", "replace"):
                st = src_by_name.get(name)
                assert st is not None, f"source e {name} nai"
                assert st["shape"] == t["shape"], \
                    f"{name} shape mile na {st['shape']} vs {t['shape']}"
                src_arr = read_tensor(op["source"], src_info, st)
                assert src_arr is not None, \
                    f"source {name} decode hoy na (quantized/" \
                    f"external/recognised-only), blend refuse"
                if kind == "blend_toward":
                    edited[name] = cur + alpha * (src_arr - cur)
                elif kind == "amplify":
                    edited[name] = cur - alpha * (src_arr - cur)
                else:
                    edited[name] = src_arr.copy()
            else:
                raise ValueError(f"unknown op {kind}")
            if edited[name].size and \
                    not np.isfinite(edited[name]).all():
                # alpha finite holeo result inf hote pare
                # (scale 1e308), source e NaN thakleo tai:
                # chupchap inf/nan weight lekha hobe na
                raise ValueError(
                    f"{name} edit result e inf/nan ashe "
                    f"(alpha/source overflow), refuse -- "
                    f"alpha komao, ba zero op diye age "
                    f"porishkar koro")
            hit += 1
        assert hit > 0, f"select {sel} kono tensor e lage nai"
        print(f"op {kind} select={sel} alpha={alpha} tensors={hit}")
    # original hash: index + sob shard / external file shoho
    orig_files = [info.get("_index_path", path)]
    orig_files += list(info.get("_shard_paths", {}).values())
    orig_files += [t["_external_path"] for t in info["tensors"]
                   if t.get("_external_path")]
    before_hashes = {p: sha256(p) for p in dict.fromkeys(orig_files)}
    manifest_hash = sha256(info["_manifest_path"]) \
        if info["format"] == "raw-bin" else None
    src_hashes = {}
    for sp, (si, _sb) in sources.items():
        src_hashes[si.get("_index_path", sp)] = \
            sha256(si.get("_index_path", sp))
        for p in si.get("_shard_paths", {}).values():
            src_hashes[p] = sha256(p)
        for t in si["tensors"]:
            if t.get("_external_path"):
                src_hashes[t["_external_path"]] = \
                    sha256(t["_external_path"])
    # write: byte copy + patch edited regions (safetensors o same:
    # header/data layout oporibortito, shudhu tensor bytes patch).
    # Exception: ONNX protobuf rebuild (external shoho embedded,
    # self-contained), npz zip rebuild (unedited entry byte-
    # identical), sharded copied shard set e patch.
    data = None
    if info["format"] not in ("onnx", "npz",
                              "safetensors-sharded",
                              "pytorch-bin-zip"):
        with open(path, "rb") as f:
            data = bytearray(f.read())
    diff = []
    shard_patches = {}  # shard name -> {offset: raw}
    for name, arr in edited.items():
        t = by_name[name]
        if not t.get("edit_lossy"):
            # exact dtype encode e overflow wrap/inf hobe na:
            # I8 100*100=10000 chupchap 16 hoye jeto
            st_dt = t.get("_st_dtype") or \
                (t["dtype"] if t["dtype"] in ST_DTYPES else None)
            if st_dt and arr.size:
                lo = hi = None
                if st_dt == "BOOL":
                    lo, hi = 0, 1
                elif st_dt[0] in "IU":
                    bits = ST_DTYPES[st_dt][1] * 8
                    lo, hi = (0, 2 ** bits - 1) if st_dt[0] == "U" \
                        else (-(2 ** (bits - 1)),
                              2 ** (bits - 1) - 1)
                elif st_dt == "F16":
                    lo, hi = -65504, 65504
                elif st_dt == "F32":
                    # float64 result finite holeo F32 encode
                    # e inf hoye jeto (scale 1e308)
                    lo, hi = -3.4028235e38, 3.4028235e38
                if lo is not None and (float(arr.min()) < lo
                                       or float(arr.max()) > hi):
                    raise ValueError(
                        f"{name} edit result {st_dt} range "
                        f"[{lo},{hi}] er baire "
                        f"[{float(arr.min())},{float(arr.max())}], "
                        f"wrap/inf kore lekha refuse")
        if info["format"] in ("onnx", "npz",
                              "pytorch-bin-zip"):
            raw = None  # rebuild e boshe, patch na
        elif info["format"] in ("safetensors",
                                "safetensors-sharded"):
            raw = encode_st(arr, t["dtype"])
        elif info["format"] == "gguf":
            raw = gguf_encode(arr, t["dtype"])
        elif info["format"] == "raw-bin":
            raw = _raw_encode(arr, t["dtype"],
                              info.get("_byte_order", "little"))
        elif info["format"] == "tflite":
            raw = _tflite_quant_encode(arr, t) \
                if t.get("edit_lossy") else encode_st(
                    arr, t["dtype"])
        else:
            raw = arr.astype("<f4").tobytes()
        if raw is not None:
            assert len(raw) == t["bytes"], \
                (name, len(raw), t["bytes"])
        old = read_tensor(path, info, t)
        d = (arr - old).astype(np.float64)
        requant = None
        if t.get("edit_lossy") and raw is not None and \
                info["format"] in ("gguf", "tflite"):
            back = gguf_decode(raw, t["dtype"], t["shape"]) \
                if info["format"] == "gguf" else \
                _tflite_dequant_raw(raw, t)
            err = (back - arr).astype(np.float64)
            requant = {
                "lossy_requant": True,
                "requant_max_abs_error": round(
                    float(np.abs(err).max()), 6) if err.size else 0.0,
                "requant_mean_abs_error": round(
                    float(np.abs(err).mean()), 6) if err.size else 0.0,
                "requant_rmse": round(
                    float(np.sqrt((err ** 2).mean())), 6)
                if err.size else 0.0,
            }
        diff.append({
            "name": name, "group": t["group"],
            "changed": int((d != 0).sum()),
            "max_abs_delta": round(float(np.abs(d).max()), 6)
            if d.size else 0.0,
            "delta_norm": round(float(np.linalg.norm(d)), 4),
            "rel_delta_pct": round(
                100.0 * float(np.linalg.norm(d)) /
                max(float(np.linalg.norm(old.astype(np.float64))),
                    1e-9), 3),
            **(requant or {}),
        })
        if raw is not None and data is not None:
            data[t["file_offset"]:
                 t["file_offset"] + t["bytes"]] = raw
        elif raw is not None:  # sharded: copied shard e patch
            shard_patches.setdefault(t["shard"], {})[
                t["file_offset"]] = raw
    effective_out = out_path
    if info["format"] == "safetensors-sharded":
        os.makedirs(shard_out_dir, exist_ok=True)
        for shard, spath in info["_shard_paths"].items():
            target = os.path.join(shard_out_dir, shard)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if shard in shard_patches:
                with open(spath, "rb") as f:
                    sdata = bytearray(f.read())
                for off, raw in shard_patches[shard].items():
                    sdata[off:off + len(raw)] = raw
                with open(target, "wb") as f:
                    f.write(sdata)
            else:
                shutil.copyfile(spath, target)
        shutil.copyfile(info["_index_path"], shard_index_out)
        effective_out = shard_index_out
    else:
        if info["format"] == "onnx":
            data = _onnx_rebuild(path, info, edited, by_name)
        elif info["format"] == "npz":
            data = _npz_rebuild(path, info, edited, by_name)
        elif info["format"] == "pytorch-bin-zip":
            data = _pytorch_rebuild(path, info, edited, by_name)
        with open(out_path, "wb") as f:
            f.write(data)
    if manifest_out:
        with open(manifest_out, "w", encoding="utf-8") as f:
            json.dump(info["_manifest"], f, indent=1)
            f.write("\n")
    for p, h in before_hashes.items():
        assert sha256(p) == h, f"ORIGINAL BODLE GECHE {p}"
    if manifest_hash:
        assert sha256(info["_manifest_path"]) == manifest_hash, \
            "INPUT MANIFEST BODLE GECHE"
    for sp, h in src_hashes.items():
        assert sha256(sp) == h, f"source bodle geche {sp}"
    # reload verify
    info2 = parse(effective_out, manifest=manifest_out)
    assert len(info2["tensors"]) == len(info["tensors"])
    assert [t["name"] for t in info2["tensors"]] == \
        [t["name"] for t in info["tensors"]]
    if info["format"] == "onnx":
        assert not any(t.get("external")
                       for t in info2["tensors"]), \
            "onnx output self-contained hoy nai"
    result = {"format": info["format"], "out": effective_out,
              "out_md5": md5(effective_out),
              "diff": json_safe(diff),
              "original_unchanged": True}
    if manifest_out:
        result["manifest_out"] = manifest_out
    if shard_out_dir:
        result["out_dir"] = shard_out_dir
        result["shards_copied"] = sorted(info["_shard_paths"])
        result["shards_patched"] = sorted(shard_patches)
    if info["format"] == "onnx" and any(
            t.get("external") for t in info["tensors"]):
        result["self_contained"] = True
    if info["format"] == "pytorch-bin-zip":
        result["patched_entries"] = sorted(
            {by_name[n]["_entry"] for n in edited})
    return result
