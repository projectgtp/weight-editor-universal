#!/usr/bin/env python3
"""ONNX graph runtime adapter (pure numpy).

2026-12-30 L2 upgrade: age ONNX runtime chilo na.
Ekhon common op diye forward chole: MatMul/Gemm/Add/Sub/
Mul/Div/Pow, Relu/Sigmoid/Tanh/Gelu/Elu/LeakyRelu/Mish/
PRelu, Softmax/LogSoftmax, LayerNormalization/
RMSNormalization/GroupNormalization/BatchNormalization/
InstanceNormalization, Transpose/Reshape/Flatten/Squeeze/
Unsqueeze/Concat/Split/Slice/Gather/GatherElements/Pad/
Expand/Tile/Shape/Size/Constant/ConstantOfShape/Range/
OneHot/CumSum/DepthToSpace/SpaceToDepth, ReduceMean/Sum/
Max/Min/Prod, ArgMax/ArgMin/TopK, Cast/Identity/Where/
comparison/logic, Conv (NCHW, group shoho)/MaxPool/
AveragePool/Global*Pool, Einsum, QuantizeLinear/
DequantizeLinear, Dropout (inference identity).

Niyom:
- Protobuf haate parse (onnx package lage na), sothik
  ONNX field number diye (ModelProto opset_import=8,
  GraphProto input=11/output=12). Package er purono
  synthetic fixture er bhul field mapping (opset=2,
  input=13/output=14) o fallback hishebe chena hoy,
  summary te note thake -- real file e sothik tai chole.
- Initializer embedded + external-data (model dir er
  bhitorei resolve, traversal refuse), lazy decode.
- Unsupported op/domain/subgraph (LSTM/Loop/If/Attention/
  ZipMap ityadi) naam + node index shoho honest refuse,
  run shurur agei check hoy -- ordhek forward na.
- Intermediate tensor reference-count diye free hoy,
  ekta tensor max_elems er beshi hole refuse (RAM guard).
- Float16/BF16 weight float32 te decode kore compute
  (exact value, kintu fp16 rounding semantics na).
  Int initializer int-i thake (shape/index exact).
"""
import argparse
import json
import math
import mmap
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_formats as WF  # noqa: E402
import weight_runtime_hf as RH  # noqa: E402

Refuse = RH.Refuse

_NP_DTYPE = {1: np.float32, 2: np.uint8, 3: np.int8,
             4: np.uint16, 5: np.int16, 6: np.int32,
             7: np.int64, 9: bool, 10: np.float16,
             11: np.float64, 12: np.uint32, 13: np.uint64}


def _fields(data, f):
    return WF._pb_parse(data, f["vstart"], f["vend"])


def _str(data, f):
    return WF._pb_str(data, f)


def _signed_varint(v):
    return WF._signed(v, 64)


class _TensorInfo:
    __slots__ = ("name", "shape", "dtype_id",
                 "storage", "chunks", "external")

    def __init__(self):
        self.name, self.shape, self.dtype_id = "", (), 0
        self.storage, self.chunks, self.external = None, [], None

    @property
    def params(self):
        n = 1
        for d in self.shape:
            n *= d
        return n


def _parse_tensor_proto(data, f, base_dir):
    t = _TensorInfo()
    dims = []
    for tf in _fields(data, f):
        n, w = tf["num"], tf["wire"]
        if n == 1:      # dims packed/unpacked
            if w == 2:
                dims += [_signed_varint(v) for v in
                         WF._pb_packed_varints(data, tf)]
            else:
                dims.append(_signed_varint(tf["value"]))
        elif n == 2:
            t.dtype_id = tf["value"]
        elif n == 8:
            t.name = _str(data, tf)
        elif n in (4, 5, 6, 7, 9, 10, 11):
            t.storage = n
            t.chunks.append((tf["vstart"], tf["vend"]))
        elif n == 13:   # external_data entry
            kv = {}
            for e in _fields(data, tf):
                if e["num"] == 1:
                    kv["key"] = _str(data, e)
                elif e["num"] == 2:
                    kv["value"] = _str(data, e)
            if t.external is None:
                t.external = {}
            if "key" in kv:
                t.external[kv["key"]] = kv.get("value", "")
        elif n == 14:
            if tf["value"] == 1 and t.external is None:
                t.external = {}
    t.shape = tuple(dims)
    if t.external is not None:
        loc = t.external.get("location", "")
        path, err = WF._resolve_beside(base_dir, loc)
        t.external["_path"] = path
        t.external["_err"] = err
        t.external["_offset"] = int(t.external.get("offset", 0))
        t.external["_length"] = int(t.external.get("length", 0))
    return t


def _decode_tensor(data, t):
    """TensorInfo -> numpy. Float16/BF16 -> float32 exact,
    int/bool nijer dtype ei thake."""
    onnx_name, st = WF.ONNX_DTYPES.get(t.dtype_id,
                                       ("?", None))
    if st is None:
        raise Refuse(f"tensor {t.name!r} dtype {onnx_name} "
                     f"decode supported na")
    if t.external is not None:
        if t.external.get("_err") or \
                not t.external.get("_path") or \
                not os.path.isfile(t.external["_path"]):
            raise Refuse(
                f"tensor {t.name!r} external data pawa gelo "
                f"na ({t.external.get('location')!r}: "
                f"{t.external.get('_err') or 'file nai'})")
        with open(t.external["_path"], "rb") as fh:
            fh.seek(t.external["_offset"])
            raw = fh.read(t.external["_length"])
        arr = WF.decode_st(raw, st, t.shape)
        return arr.astype(np.float32) \
            if arr.dtype in (np.float16,) else arr
    raw = b"".join(bytes(data[s:e]) for s, e in t.chunks)
    if t.storage == 9:                      # raw_data
        arr = WF.decode_st(raw, st, t.shape)
        return arr.astype(np.float32) \
            if arr.dtype == np.float16 else arr
    if t.storage == 4:                      # float_data
        return np.frombuffer(raw, "<f4").reshape(t.shape).copy()
    if t.storage == 10:                     # double_data
        return np.frombuffer(raw, "<f8").reshape(t.shape).copy()
    if t.storage in (5, 7, 11):             # int32/64/uint64
        vals, pos = [], 0
        while pos < len(raw):
            v, pos = WF._pb_varint(raw, pos, len(raw))
            vals.append(v)
        if t.storage == 5 and st in ("F16", "BF16"):
            bits = np.array([v & 0xFFFF for v in vals],
                            dtype="<u2")
            arr = bits.view("<f2").astype(np.float32) \
                if st == "F16" else WF.bf16_to_f32(bits)
            return arr.reshape(t.shape)
        dt = _NP_DTYPE[t.dtype_id]
        if np.issubdtype(dt, np.signedinteger):
            arr = np.array([_signed_varint(v) for v in vals],
                           dtype=np.int64).astype(dt)
        else:
            arr = np.array(vals, dtype=np.uint64).astype(dt)
        return arr.reshape(t.shape)
    if t.params == 0:
        dt = np.float32 if t.dtype_id in (10, 16) \
            else _NP_DTYPE.get(t.dtype_id, np.float32)
        return np.zeros(t.shape, dtype=dt)
    raise Refuse(f"tensor {t.name!r} storage field "
                 f"{t.storage} decode supported na")


def _parse_attribute(data, f, base_dir):
    # AttributeProto: name1 f2 i3 s4 t5 g6 floats7 ints8
    # strings9 tensors10 graphs11 type20 ref_attr_name21
    name, out = "", {}
    for e in _fields(data, f):
        n, w = e["num"], e["wire"]
        if n == 1:
            name = _str(data, e)
        elif n == 2:    # f float32
            out["f"] = struct.unpack_from(
                "<f", data, e["vstart"])[0]
        elif n == 3:    # i int64
            out["i"] = _signed_varint(e["value"])
        elif n == 4:    # s bytes
            out["s"] = bytes(data[e["vstart"]:e["vend"]])
        elif n == 5:    # t tensor
            out["t"] = _parse_tensor_proto(data, e, base_dir)
        elif n == 6:    # g graph (subgraph)
            out["g"] = True
        elif n == 7:    # floats packed
            raw = bytes(data[e["vstart"]:e["vend"]])
            out["floats"] = list(np.frombuffer(raw, "<f4"))
        elif n == 8:    # ints packed/unpacked
            if w == 2:
                out["ints"] = [_signed_varint(v) for v in
                               WF._pb_packed_varints(data, e)]
            else:
                out.setdefault("ints", []).append(
                    _signed_varint(e["value"]))
        elif n == 9:    # strings
            out.setdefault("strings", []).append(
                bytes(data[e["vstart"]:e["vend"]]))
        elif n == 10:   # tensors
            out.setdefault("tensors", []).append(
                _parse_tensor_proto(data, e, base_dir))
        elif n == 11:   # graphs
            out["g"] = True
    return name, out


def _parse_value_info(data, f):
    name, dtype_id, shape, kind = "", 0, None, "tensor"
    for e in _fields(data, f):
        if e["num"] == 1:
            name = _str(data, e)
        elif e["num"] == 2:
            for te in _fields(data, e):
                if te["num"] == 1:      # tensor_type
                    for x in _fields(data, te):
                        if x["num"] == 1:
                            dtype_id = x["value"]
                        elif x["num"] == 2:
                            shape = []
                            for d in _fields(data, x):
                                if d["num"] != 1:
                                    continue
                                dim = None
                                for dd in _fields(data, d):
                                    if dd["num"] == 1:
                                        dim = dd["value"]
                                    elif dd["num"] == 2:
                                        dim = _str(data, dd)
                                shape.append(dim)
                elif te["num"] in (4, 5, 6, 7, 8, 9):
                    kind = {4: "sequence", 5: "map"}.get(
                        te["num"], "other")
    return {"name": name, "dtype_id": dtype_id,
            "shape": shape, "kind": kind}


class ONNXRuntime:
    def __init__(self, path, max_elems=1 << 28):
        self.path = path
        self.max_elems = int(max_elems)
        self._file = open(path, "rb")
        try:
            self.data = mmap.mmap(self._file.fileno(), 0,
                                  access=mmap.ACCESS_READ)
            self._parse()
        except Exception:
            self._file.close()
            raise
        self._init_cache = {}
        self.last_warnings = []

    def close(self):
        if getattr(self, "data", None) is not None:
            self.data.close()
            self.data = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _parse(self):
        data = self.data
        base_dir = os.path.dirname(os.path.abspath(self.path))
        try:
            top = WF._pb_parse(data, 0, len(data))
        except Exception as e:
            raise Refuse(f"ONNX protobuf parse fail: {e}")
        self.ir_version = None
        self.producer = None
        opsets, legacy_opsets = [], []
        graph_f = None
        for f in top:
            if f["num"] == 1 and f["wire"] == 0:
                self.ir_version = f["value"]
            elif f["num"] == 2 and f["wire"] == 2:
                # real: producer_name; legacy synthetic: opset
                try:
                    self.producer = _str(data, f)
                except Exception:
                    self.producer = None
                legacy_opsets.append(f)
            elif f["num"] == 7 and f["wire"] == 2:
                graph_f = f
            elif f["num"] == 8 and f["wire"] == 2:
                opsets.append(f)
        if graph_f is None or self.ir_version is None:
            raise Refuse("ONNX ModelProto te ir_version/graph "
                         "nai -- ONNX file na hote pare")
        self.legacy_mapping = False
        chosen = opsets
        if not opsets and legacy_opsets:
            # field2 sotti producer string hole opset parse
            # fail korbe; tokhon opset ajana (default)
            probe = []
            ok = True
            for f in legacy_opsets:
                try:
                    ent = _fields(data, f)
                    if not ent or any(e["num"] not in (1, 2)
                                      for e in ent):
                        ok = False
                        break
                    probe.append(f)
                except Exception:
                    ok = False
                    break
            if ok and probe:
                chosen = probe
                self.legacy_mapping = True
                self.producer = None
        self.opsets = {}
        for f in chosen:
            dom, ver = "", None
            for e in _fields(data, f):
                if e["num"] == 1:
                    dom = _str(data, e)
                elif e["num"] == 2:
                    ver = e["value"]
            self.opsets[dom or "ai.onnx"] = ver
        self.opset = self.opsets.get("ai.onnx") or 0

        nodes, inits = [], {}
        inputs, outputs = [], []
        legacy_in, legacy_out = [], []
        for f in _fields(data, graph_f):
            if f["num"] == 1:
                node = {"inputs": [], "outputs": [],
                        "name": "", "op": "", "domain": "",
                        "attrs": {}}
                for e in _fields(data, f):
                    if e["num"] == 1:
                        node["inputs"].append(_str(data, e))
                    elif e["num"] == 2:
                        node["outputs"].append(_str(data, e))
                    elif e["num"] == 3:
                        node["name"] = _str(data, e)
                    elif e["num"] == 4:
                        node["op"] = _str(data, e)
                    elif e["num"] == 5:
                        an, av = _parse_attribute(
                            data, e, base_dir)
                        node["attrs"][an] = av
                    elif e["num"] == 7:
                        node["domain"] = _str(data, e)
                nodes.append(node)
            elif f["num"] == 5:
                t = _parse_tensor_proto(data, f, base_dir)
                if t.name in inits:
                    raise Refuse(f"initializer duplicate: "
                                 f"{t.name}")
                inits[t.name] = t
            elif f["num"] == 11:
                inputs.append(_parse_value_info(data, f))
            elif f["num"] == 12:
                outputs.append(_parse_value_info(data, f))
            elif f["num"] == 13:
                legacy_in.append(_parse_value_info(data, f))
            elif f["num"] == 14:
                legacy_out.append(_parse_value_info(data, f))
        if not inputs and legacy_in:
            inputs, outputs = legacy_in, legacy_out
            self.legacy_mapping = True
        if not nodes:
            raise Refuse("ONNX graph e node nai")
        self.nodes = nodes
        self.initializers = inits
        self.graph_inputs = inputs
        self.graph_outputs = outputs
        self.params = sum(t.params for t in inits.values())
        self.required_inputs = [
            v for v in inputs if v["name"] not in inits]

    # ---- support check ----
    def unsupported(self):
        bad = []
        for i, node in enumerate(self.nodes):
            if node["domain"] not in ("", "ai.onnx"):
                bad.append((i, node["op"],
                            f"domain {node['domain']}"))
            elif node["op"] not in _OPS:
                bad.append((i, node["op"], "op wired na"))
            elif any("g" in a for a in node["attrs"].values()):
                bad.append((i, node["op"], "subgraph attr"))
        return bad

    def _initializer(self, name):
        if name not in self._init_cache:
            self._init_cache[name] = _decode_tensor(
                self.data, self.initializers[name])
        return self._init_cache[name]

    def run(self, feeds):
        bad = self.unsupported()
        if bad:
            i, op, why = bad[0]
            raise Refuse(
                f"ONNX op {op!r} (node {i}) supported na: "
                f"{why}; unsupported mot {len(bad)} node "
                f"{sorted({b[1] for b in bad})[:8]} -- "
                f"fake/ordhek forward na")
        feeds = dict(feeds or {})
        self.last_warnings = []
        env = {}
        for v in self.required_inputs:
            name = v["name"]
            if name not in feeds:
                raise Refuse(f"input feed nai: {name} "
                             f"(shape {v['shape']})")
            arr = np.asarray(feeds[name])
            if v["kind"] != "tensor":
                raise Refuse(f"input {name} kind {v['kind']} "
                             f"supported na")
            if v["shape"] is not None:
                if len(v["shape"]) != arr.ndim or any(
                        isinstance(d, int) and d != s
                        for d, s in zip(v["shape"], arr.shape)):
                    raise Refuse(
                        f"input {name} shape {arr.shape} != "
                        f"graph {v['shape']}")
            env[name] = arr
        extra = [k for k in feeds if k not in env]
        if extra:
            self.last_warnings.append(
                f"extra feed ignore: {extra[:4]}")
        # reference count: intermediate free kore RAM bachai
        uses = {}
        for node in self.nodes:
            for n in node["inputs"]:
                if n:
                    uses[n] = uses.get(n, 0) + 1
        out_names = [v["name"] for v in self.graph_outputs]
        for n in out_names:
            uses[n] = uses.get(n, 0) + 1

        def fetch(name, node_i, op):
            if name in env:
                return env[name]
            if name in self.initializers:
                return self._initializer(name)
            raise Refuse(f"node {node_i} {op}: tensor "
                         f"{name!r} pawa gelo na (graph "
                         f"bhul/baire theke asha)")

        for i, node in enumerate(self.nodes):
            args = [fetch(n, i, node["op"]) if n else None
                    for n in node["inputs"]]
            try:
                outs = _OPS[node["op"]](self, node, args)
            except Refuse:
                raise
            except Exception as e:
                raise Refuse(f"node {i} {node['op']} "
                             f"({node['name']}): {e}")
            if not isinstance(outs, (list, tuple)):
                outs = [outs]
            if len(outs) != len(node["outputs"]):
                raise Refuse(
                    f"node {i} {node['op']}: output "
                    f"{len(outs)} != graph "
                    f"{len(node['outputs'])}")
            for name, arr in zip(node["outputs"], outs):
                arr = np.asarray(arr)
                if arr.size > self.max_elems:
                    raise Refuse(
                        f"node {i} {node['op']} output "
                        f"{name} {arr.size:,} elem > cap "
                        f"{self.max_elems:,} (RAM guard)")
                env[name] = arr
            for n in node["inputs"]:
                if n and n in uses:
                    uses[n] -= 1
                    if uses[n] <= 0 and n in env and \
                            n not in out_names:
                        del env[n]
        result = {}
        for name in out_names:
            if name in env:
                result[name] = env[name]
            elif name in self.initializers:
                result[name] = self._initializer(name)
            else:
                raise Refuse(f"graph output {name!r} toiri "
                             f"holo na")
        return result

    forward = run

    def runtime_summary(self, feeds=None):
        bad = self.unsupported()
        base = {
            "adapter": "onnx-numpy (weight_runtime_onnx.py)",
            "params": self.params,
            "ir_version": self.ir_version,
            "opsets": self.opsets,
            "legacy_field_mapping": self.legacy_mapping,
            "nodes": len(self.nodes),
            "op_counts": {op: sum(1 for n in self.nodes
                                  if n["op"] == op)
                          for op in sorted(
                              {n["op"] for n in self.nodes})},
            "inputs": [{"name": v["name"],
                        "shape": v["shape"],
                        "dtype": WF.ONNX_DTYPES.get(
                            v["dtype_id"], ("?",))[0]}
                       for v in self.required_inputs],
            "outputs": [{"name": v["name"],
                         "shape": v["shape"]}
                        for v in self.graph_outputs],
            "initializers": len(self.initializers),
        }
        if bad:
            return {"skipped": True,
                    "reason": (f"unsupported op "
                               f"{sorted({b[1] for b in bad})}"
                               f" ({len(bad)} node); fake "
                               f"forward na"),
                    "onnx": base}
        if feeds is None:
            feeds = {}
            for v in self.required_inputs:
                if v["kind"] != "tensor" or \
                        v["shape"] is None:
                    return {"skipped": True,
                            "reason": f"input {v['name']} "
                                      f"shape/kind ajana, "
                                      f"probe feed banano "
                                      f"jay na",
                            "onnx": base}
                shape = tuple(d if isinstance(d, int) else 1
                              for d in v["shape"])
                dt = _NP_DTYPE.get(v["dtype_id"], np.float32)
                if dt == np.float16:
                    dt = np.float32
                feeds[v["name"]] = np.zeros(shape, dtype=dt)
            probe_note = ("zero probe feed (dynamic dim=1); "
                          "output shape/stats matro, "
                          "semantic claim na")
        else:
            probe_note = "caller feed diye forward"
        outs = self.run(feeds)
        base["probe_outputs"] = {}
        for name, arr in outs.items():
            a = np.asarray(arr)
            entry = {"shape": list(a.shape),
                     "dtype": str(a.dtype)}
            if a.size and np.issubdtype(a.dtype, np.number):
                af = a.astype(np.float64)
                entry.update({
                    "mean": round(float(af.mean()), 6),
                    "std": round(float(af.std()), 6),
                    "min": round(float(af.min()), 6),
                    "max": round(float(af.max()), 6)})
            base["probe_outputs"][name] = entry
        return {"skipped": False, "adapter": base["adapter"],
                "params": self.params,
                "parity_max_logit_diff": 0.0,
                "layers": [], "logit_lens": [],
                "attention_top_prev_token_head": None,
                "attention_top_first_token_head": None,
                "probe_positions": 0,
                "config": None, "onnx": base,
                "note": ("ONNX graph forward (numpy); parity "
                         "diff 0 mane ek-i numpy forward, "
                         "onnxruntime parity claim na; " +
                         probe_note)}


def runtime_summary(path, feeds=None, max_elems=1 << 28):
    rt = None
    try:
        rt = ONNXRuntime(path, max_elems=max_elems)
        return rt.runtime_summary(feeds)
    except Refuse as e:
        return {"skipped": True, "reason": str(e)}
    finally:
        if rt is not None:
            rt.close()


# ---------------- op helpers ----------------

def _attr(node, name, default=None):
    a = node["attrs"].get(name)
    if a is None:
        return default
    for k in ("i", "f", "ints", "floats", "s"):
        if k in a:
            return a[k]
    return default


def _f32(x):
    x = np.asarray(x)
    return x.astype(np.float32) if x.dtype in (
        np.float16, np.float64) else x


def _binary(fn):
    return lambda rt, node, a: fn(a[0], a[1])


def _unary(fn):
    return lambda rt, node, a: fn(_f32(a[0]))


def _div(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if np.issubdtype(a.dtype, np.integer) and \
            np.issubdtype(b.dtype, np.integer):
        return (np.abs(a) // np.abs(b)) * np.sign(a) * \
            np.sign(b)
    return a / b


def _mod(rt, node, a):
    x, y = np.asarray(a[0]), np.asarray(a[1])
    if _attr(node, "fmod", 0):
        return np.fmod(x, y)
    return np.mod(x, y)


def _gemm(rt, node, a):
    x, w = _f32(a[0]), _f32(a[1])
    if _attr(node, "transA", 0):
        x = x.T
    if _attr(node, "transB", 0):
        w = w.T
    y = _attr(node, "alpha", 1.0) * (x @ w)
    if len(a) > 2 and a[2] is not None:
        y = y + _attr(node, "beta", 1.0) * _f32(a[2])
    return y


def _softmax(rt, node, a, log=False):
    x = _f32(a[0]).astype(np.float64)
    axis = _attr(node, "axis", 1 if rt.opset < 13 else -1)
    if rt.opset and rt.opset < 13:
        # purono semantics: axis theke sesh porjonto flatten
        shape = x.shape
        ax = axis if axis >= 0 else len(shape) + axis
        x2 = x.reshape(int(np.prod(shape[:ax])) if ax else 1,
                       -1)
        y = RH.softmax(x2, -1)
        if log:
            y = np.log(np.maximum(y, 1e-300))
        return y.reshape(shape).astype(np.float32)
    y = RH.softmax(x, axis)
    if log:
        y = np.log(np.maximum(y, 1e-300))
    return y.astype(np.float32)


def _layernorm(rt, node, a):
    x = _f32(a[0]).astype(np.float64)
    axis = _attr(node, "axis", -1)
    eps = _attr(node, "epsilon", 1e-5)
    ax = axis if axis >= 0 else x.ndim + axis
    dims = tuple(range(ax, x.ndim))
    mu = x.mean(dims, keepdims=True)
    var = x.var(dims, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps)
    if len(a) > 1 and a[1] is not None:
        y = y * _f32(a[1]).astype(np.float64)
    if len(a) > 2 and a[2] is not None:
        y = y + _f32(a[2]).astype(np.float64)
    return y.astype(np.float32)


def _rmsnorm(rt, node, a):
    x = _f32(a[0]).astype(np.float64)
    axis = _attr(node, "axis", -1)
    eps = _attr(node, "epsilon", 1e-5)
    ax = axis if axis >= 0 else x.ndim + axis
    dims = tuple(range(ax, x.ndim))
    y = x / np.sqrt((x * x).mean(dims, keepdims=True) + eps)
    if len(a) > 1 and a[1] is not None:
        y = y * _f32(a[1]).astype(np.float64)
    return y.astype(np.float32)


def _groupnorm(rt, node, a):
    x = _f32(a[0]).astype(np.float64)
    g = _attr(node, "num_groups")
    if not g or x.ndim < 2 or x.shape[1] % g:
        raise Refuse("GroupNormalization num_groups/shape "
                     "mile na")
    eps = _attr(node, "epsilon", 1e-5)
    n, c = x.shape[0], x.shape[1]
    y = x.reshape(n, g, -1)
    mu = y.mean(-1, keepdims=True)
    var = y.var(-1, keepdims=True)
    y = ((y - mu) / np.sqrt(var + eps)).reshape(x.shape)
    if len(a) > 1 and a[1] is not None:
        shape = [1, c] + [1] * (x.ndim - 2)
        y = y * _f32(a[1]).reshape(shape)
        if len(a) > 2 and a[2] is not None:
            y = y + _f32(a[2]).reshape(shape)
    return y.astype(np.float32)


def _batchnorm(rt, node, a):
    if _attr(node, "training_mode", 0):
        raise Refuse("BatchNormalization training_mode "
                     "supported na (inference matro)")
    x = _f32(a[0]).astype(np.float64)
    scale, bias, mean, var = (_f32(v).astype(np.float64)
                              for v in a[1:5])
    eps = _attr(node, "epsilon", 1e-5)
    shape = [1, x.shape[1]] + [1] * (x.ndim - 2)
    y = (x - mean.reshape(shape)) / \
        np.sqrt(var.reshape(shape) + eps) * \
        scale.reshape(shape) + bias.reshape(shape)
    return y.astype(np.float32)


def _instancenorm(rt, node, a):
    x = _f32(a[0]).astype(np.float64)
    eps = _attr(node, "epsilon", 1e-5)
    dims = tuple(range(2, x.ndim))
    mu = x.mean(dims, keepdims=True)
    var = x.var(dims, keepdims=True)
    y = (x - mu) / np.sqrt(var + eps)
    if len(a) > 1 and a[1] is not None:
        shape = [1, x.shape[1]] + [1] * (x.ndim - 2)
        y = y * _f32(a[1]).reshape(shape)
        if len(a) > 2 and a[2] is not None:
            y = y + _f32(a[2]).reshape(shape)
    return y.astype(np.float32)


def _reshape(rt, node, a):
    x = a[0]
    if len(a) > 1 and a[1] is not None:
        shape = [int(v) for v in np.asarray(a[1]).reshape(-1)]
    else:
        shape = list(_attr(node, "shape", []))
    allowzero = _attr(node, "allowzero", 0)
    out = []
    for i, d in enumerate(shape):
        if d == 0 and not allowzero:
            out.append(x.shape[i])
        else:
            out.append(d)
    return np.reshape(x, out)


def _squeeze(rt, node, a):
    x = a[0]
    if len(a) > 1 and a[1] is not None:
        axes = tuple(int(v) for v in
                     np.asarray(a[1]).reshape(-1))
        return np.squeeze(x, axes)
    axes = _attr(node, "axes")
    return np.squeeze(x, tuple(axes) if axes else None)


def _unsqueeze(rt, node, a):
    x = a[0]
    if len(a) > 1 and a[1] is not None:
        axes = [int(v) for v in np.asarray(a[1]).reshape(-1)]
    else:
        axes = list(_attr(node, "axes", []))
    nd = x.ndim + len(axes)
    axes = sorted(ax if ax >= 0 else ax + nd for ax in axes)
    shape = list(x.shape)
    for ax in axes:
        shape.insert(ax, 1)
    return np.reshape(x, shape)


def _slice(rt, node, a):
    x = a[0]
    if len(a) > 1 and a[1] is not None:
        starts = [int(v) for v in np.asarray(a[1]).reshape(-1)]
        ends = [int(v) for v in np.asarray(a[2]).reshape(-1)]
        axes = [int(v) for v in np.asarray(a[3]).reshape(-1)] \
            if len(a) > 3 and a[3] is not None else \
            list(range(len(starts)))
        steps = [int(v) for v in np.asarray(a[4]).reshape(-1)] \
            if len(a) > 4 and a[4] is not None else \
            [1] * len(starts)
    else:
        starts = list(_attr(node, "starts", []))
        ends = list(_attr(node, "ends", []))
        axes = list(_attr(node, "axes",
                          list(range(len(starts)))))
        steps = [1] * len(starts)
    sl = [slice(None)] * x.ndim
    for s, e, ax, st in zip(starts, ends, axes, steps):
        ax = ax if ax >= 0 else ax + x.ndim
        e = min(e, x.shape[ax]) if e > 0 else e
        sl[ax] = slice(s, e, st)
    return x[tuple(sl)]


def _split(rt, node, a):
    x = a[0]
    axis = _attr(node, "axis", 0)
    if len(a) > 1 and a[1] is not None:
        sizes = [int(v) for v in np.asarray(a[1]).reshape(-1)]
    elif _attr(node, "split"):
        sizes = list(_attr(node, "split"))
    else:
        num = _attr(node, "num_outputs") or \
            len(node["outputs"])
        n = x.shape[axis]
        base, rem = divmod(n, num)
        sizes = [base + (1 if i < rem else 0)
                 for i in range(num)]
    cuts = np.cumsum(sizes)[:-1]
    return list(np.split(x, cuts, axis=axis))


def _gather(rt, node, a):
    axis = _attr(node, "axis", 0)
    return np.take(a[0], np.asarray(a[1]).astype(np.int64),
                   axis=axis)


def _gather_elements(rt, node, a):
    axis = _attr(node, "axis", 0)
    return np.take_along_axis(
        a[0], np.asarray(a[1]).astype(np.int64), axis=axis)


def _pad(rt, node, a):
    x = a[0]
    if len(a) > 1 and a[1] is not None:
        pads = [int(v) for v in np.asarray(a[1]).reshape(-1)]
    else:
        pads = list(_attr(node, "pads", []))
    if len(a) > 3 and a[3] is not None:
        axes = [int(v) for v in np.asarray(a[3]).reshape(-1)]
    else:
        axes = list(range(len(pads) // 2))
    width = [(0, 0)] * x.ndim
    half = len(pads) // 2
    for i, ax in enumerate(axes):
        ax = ax if ax >= 0 else ax + x.ndim
        width[ax] = (pads[i], pads[i + half])
    mode = (_attr(node, "mode", b"constant") or b"constant")
    if isinstance(mode, bytes):
        mode = mode.decode()
    value = 0
    if len(a) > 2 and a[2] is not None:
        value = np.asarray(a[2]).reshape(-1)[0]
    if mode == "constant":
        return np.pad(x, width, mode="constant",
                      constant_values=value)
    if mode in ("reflect", "edge"):
        return np.pad(x, width, mode=mode)
    raise Refuse(f"Pad mode {mode!r} supported na")


def _cast(rt, node, a):
    to = _attr(node, "to")
    x = np.asarray(a[0])
    if to == 16:    # BF16: float32 te bf16-rounded value
        return WF.bf16_to_f32(WF.f32_to_bf16(
            x.astype(np.float32))).reshape(x.shape)
    dt = _NP_DTYPE.get(to)
    if dt is None:
        raise Refuse(f"Cast to dtype id {to} supported na "
                     f"(STRING/COMPLEX/F8/INT4 refuse)")
    if dt == bool:
        return x != 0
    return x.astype(dt)


def _constant(rt, node, a):
    at = node["attrs"]
    if "value" in at and "t" in at["value"]:
        return _decode_tensor(rt.data, at["value"]["t"])
    if "value_float" in at:
        return np.array(at["value_float"]["f"],
                        dtype=np.float32)
    if "value_int" in at:
        return np.array(at["value_int"]["i"], dtype=np.int64)
    if "value_floats" in at:
        return np.array(at["value_floats"]["floats"],
                        dtype=np.float32)
    if "value_ints" in at:
        return np.array(at["value_ints"]["ints"],
                        dtype=np.int64)
    raise Refuse("Constant value attr chena na")


def _shape_op(rt, node, a):
    shape = list(np.asarray(a[0]).shape)
    start = _attr(node, "start", 0)
    end = _attr(node, "end", len(shape))
    return np.array(shape[start:end], dtype=np.int64)


def _reduce(fn):
    def op(rt, node, a):
        x = a[0]
        if len(a) > 1 and a[1] is not None:
            axes = tuple(int(v) for v in
                         np.asarray(a[1]).reshape(-1))
        else:
            axes_attr = _attr(node, "axes")
            if axes_attr is None:
                if _attr(node, "noop_with_empty_axes", 0):
                    return x
                axes = None
            else:
                axes = tuple(axes_attr)
        keep = bool(_attr(node, "keepdims", 1))
        return fn(_f32(x), axis=axes, keepdims=keep)
    return op


def _arg_extreme(fn):
    def op(rt, node, a):
        axis = _attr(node, "axis", 0)
        keep = bool(_attr(node, "keepdims", 1))
        x = a[0]
        if _attr(node, "select_last_index", 0):
            xf = np.flip(x, axis=axis)
            idx = fn(xf, axis=axis)
            idx = x.shape[axis] - 1 - idx
        else:
            idx = fn(x, axis=axis)
        if keep:
            idx = np.expand_dims(idx, axis)
        return idx.astype(np.int64)
    return op


def _topk(rt, node, a):
    x = _f32(a[0])
    if len(a) > 1 and a[1] is not None:
        k = int(np.asarray(a[1]).reshape(-1)[0])
    else:
        k = _attr(node, "k")
    axis = _attr(node, "axis", -1)
    largest = _attr(node, "largest", 1)
    sorted_ = _attr(node, "sorted", 1)
    ax = axis if axis >= 0 else x.ndim + axis
    order = np.argsort(-x if largest else x, axis=ax,
                       kind="stable")
    sl = [slice(None)] * x.ndim
    sl[ax] = slice(0, k)
    idx = order[tuple(sl)]
    vals = np.take_along_axis(x, idx, axis=ax)
    if not sorted_:
        pass    # sorted order-i valid (sorted=0 mane jekono)
    return [vals, idx.astype(np.int64)]


def _clip(rt, node, a):
    x = _f32(a[0])
    lo = hi = None
    if len(a) > 1 and a[1] is not None:
        lo = float(np.asarray(a[1]).reshape(-1)[0])
    elif _attr(node, "min") is not None:
        lo = _attr(node, "min")
    if len(a) > 2 and a[2] is not None:
        hi = float(np.asarray(a[2]).reshape(-1)[0])
    elif _attr(node, "max") is not None:
        hi = _attr(node, "max")
    return np.clip(x, lo, hi)


def _auto_pad_pads(node, in_hw, kernel, strides, dilations):
    auto = _attr(node, "auto_pad", b"NOTSET") or b"NOTSET"
    if isinstance(auto, bytes):
        auto = auto.decode()
    if auto == "NOTSET":
        return list(_attr(node, "pads", [0, 0, 0, 0]))
    if auto == "VALID":
        return [0, 0, 0, 0]
    pads = []
    for i in range(2):
        out = math.ceil(in_hw[i] / strides[i])
        total = max(0, (out - 1) * strides[i] +
                    (kernel[i] - 1) * dilations[i] + 1 -
                    in_hw[i])
        if auto == "SAME_UPPER":
            pads.append((total // 2, total - total // 2))
        elif auto == "SAME_LOWER":
            pads.append((total - total // 2, total // 2))
        else:
            raise Refuse(f"auto_pad {auto!r} chena na")
    return [pads[0][0], pads[1][0], pads[0][1], pads[1][1]]


def _conv(rt, node, a):
    x, w = _f32(a[0]), _f32(a[1])
    if x.ndim != 4 or w.ndim != 4:
        raise Refuse(f"Conv sudhu NCHW 4D wired, pelam "
                     f"x{x.shape} w{w.shape}")
    strides = list(_attr(node, "strides", [1, 1]))
    dilations = list(_attr(node, "dilations", [1, 1]))
    group = _attr(node, "group", 1)
    kernel = list(_attr(node, "kernel_shape",
                        list(w.shape[2:])))
    pads = _auto_pad_pads(node, x.shape[2:], kernel,
                          strides, dilations)
    n, cin, h, wd = x.shape
    cout = w.shape[0]
    if cin % group or cout % group or \
            w.shape[1] != cin // group:
        raise Refuse(f"Conv group {group} shape mile na "
                     f"x{x.shape} w{w.shape}")
    hout = (h + pads[0] + pads[2] -
            dilations[0] * (kernel[0] - 1) - 1) // strides[0] + 1
    wout = (wd + pads[1] + pads[3] -
            dilations[1] * (kernel[1] - 1) - 1) // strides[1] + 1
    if hout <= 0 or wout <= 0:
        raise Refuse("Conv output size <= 0")
    xp = np.pad(x, [(0, 0), (0, 0), (pads[0], pads[2]),
                    (pads[1], pads[3])]) \
        if any(pads) else x
    out = np.zeros((n, cout, hout, wout), dtype=np.float32)
    cin_g, cout_g = cin // group, cout // group
    for g in range(group):
        xg = xp[:, g * cin_g:(g + 1) * cin_g]
        wg = w[g * cout_g:(g + 1) * cout_g]
        acc = np.zeros((n, cout_g, hout, wout),
                       dtype=np.float32)
        for kh in range(kernel[0]):
            hs = kh * dilations[0]
            xh = xg[:, :, hs:hs + strides[0] * hout:strides[0]]
            for kw in range(kernel[1]):
                ws = kw * dilations[1]
                patch = xh[:, :, :, ws:ws + strides[1] * wout:
                           strides[1]]
                # (n,cin,hout,wout) x (cout,cin) -> acc
                acc += np.einsum("nchw,oc->nohw", patch,
                                 wg[:, :, kh, kw])
        out[:, g * cout_g:(g + 1) * cout_g] = acc
    if len(a) > 2 and a[2] is not None:
        out += _f32(a[2]).reshape(1, cout, 1, 1)
    return out


def _pool(rt, node, a, kind):
    x = _f32(a[0])
    if x.ndim != 4:
        raise Refuse(f"{kind}Pool sudhu NCHW 4D wired, "
                     f"pelam {x.shape}")
    kernel = list(_attr(node, "kernel_shape", []))
    strides = list(_attr(node, "strides", kernel))
    dilations = list(_attr(node, "dilations", [1, 1]))
    pads = _auto_pad_pads(node, x.shape[2:], kernel,
                          strides, dilations)
    ceil_mode = _attr(node, "ceil_mode", 0)
    n, c, h, wd = x.shape

    def out_size(size, pad_a, pad_b, k, s, d):
        num = size + pad_a + pad_b - d * (k - 1) - 1
        return (math.ceil(num / s) if ceil_mode
                else num // s) + 1

    hout = out_size(h, pads[0], pads[2], kernel[0],
                    strides[0], dilations[0])
    wout = out_size(wd, pads[1], pads[3], kernel[1],
                    strides[1], dilations[1])
    fill = -np.inf if kind == "Max" else 0.0
    xp = np.pad(x, [(0, 0), (0, 0), (pads[0], pads[2]),
                    (pads[1], pads[3])],
                constant_values=fill) if any(pads) else x
    # ceil_mode e sesh window baire jete pare: aro pad
    need_h = (hout - 1) * strides[0] + \
        dilations[0] * (kernel[0] - 1) + 1
    need_w = (wout - 1) * strides[1] + \
        dilations[1] * (kernel[1] - 1) + 1
    if xp.shape[2] < need_h or xp.shape[3] < need_w:
        xp = np.pad(xp, [(0, 0), (0, 0),
                         (0, max(0, need_h - xp.shape[2])),
                         (0, max(0, need_w - xp.shape[3]))],
                    constant_values=fill)
    from numpy.lib.stride_tricks import sliding_window_view
    # dilation shoho window: age dilated sub-sample grid
    acc = None
    count = None
    for kh in range(kernel[0]):
        hs = kh * dilations[0]
        xh = xp[:, :, hs:hs + strides[0] * hout:strides[0],
                :need_w]
        for kw in range(kernel[1]):
            ws = kw * dilations[1]
            patch = xh[:, :, :, ws:ws + strides[1] * wout:
                       strides[1]]
            if kind == "Max":
                acc = patch.copy() if acc is None else \
                    np.maximum(acc, patch)
            else:
                acc = patch.copy() if acc is None else \
                    acc + patch
    if kind == "Average":
        if _attr(node, "count_include_pad", 0):
            denom = kernel[0] * kernel[1]
        else:
            # valid (non-pad) count per window
            ones = np.pad(np.ones((1, 1, h, wd),
                                  dtype=np.float32),
                          [(0, 0), (0, 0), (pads[0], pads[2]),
                           (pads[1], pads[3])])
            if ones.shape[2] < need_h or \
                    ones.shape[3] < need_w:
                ones = np.pad(
                    ones, [(0, 0), (0, 0),
                           (0, max(0, need_h - ones.shape[2])),
                           (0, max(0, need_w - ones.shape[3]))])
            count = np.zeros((1, 1, hout, wout),
                             dtype=np.float32)
            for kh in range(kernel[0]):
                hs = kh * dilations[0]
                oh = ones[:, :, hs:hs + strides[0] * hout:
                          strides[0], :need_w]
                for kw in range(kernel[1]):
                    ws = kw * dilations[1]
                    count += oh[:, :, :,
                                ws:ws + strides[1] * wout:
                                strides[1]]
            denom = np.maximum(count, 1)
        acc = acc / denom
    outs = [acc]
    if len(node["outputs"]) > 1:
        raise Refuse(f"{kind}Pool indices output wired na")
    return outs[0]


def _depth_to_space(rt, node, a):
    x = a[0]
    b = _attr(node, "blocksize")
    mode = _attr(node, "mode", b"DCR") or b"DCR"
    if isinstance(mode, bytes):
        mode = mode.decode()
    n, c, h, w = x.shape
    if c % (b * b):
        raise Refuse("DepthToSpace channel blocksize^2 diye "
                     "bhag jay na")
    oc = c // (b * b)
    if mode == "DCR":
        y = x.reshape(n, b, b, oc, h, w)
        y = y.transpose(0, 3, 4, 1, 5, 2)
    elif mode == "CRD":
        y = x.reshape(n, oc, b, b, h, w)
        y = y.transpose(0, 1, 4, 2, 5, 3)
    else:
        raise Refuse(f"DepthToSpace mode {mode!r} chena na")
    return np.ascontiguousarray(y).reshape(n, oc, h * b, w * b)


def _space_to_depth(rt, node, a):
    x = a[0]
    b = _attr(node, "blocksize")
    n, c, h, w = x.shape
    if h % b or w % b:
        raise Refuse("SpaceToDepth H/W blocksize diye bhag "
                     "jay na")
    y = x.reshape(n, c, h // b, b, w // b, b)
    y = y.transpose(0, 3, 5, 1, 2, 4)
    return np.ascontiguousarray(y).reshape(
        n, c * b * b, h // b, w // b)


def _resize(rt, node, a):
    """Resize nearest/linear, coordinate mode shoho.
    Cubic/antialias refuse."""
    x = _f32(a[0])
    mode = _attr(node, "mode", b"nearest") or b"nearest"
    if isinstance(mode, bytes):
        mode = mode.decode()
    if mode not in ("nearest", "linear"):
        raise Refuse(f"Resize mode {mode!r} wired na "
                     f"(nearest/linear matro)")
    if _attr(node, "antialias", 0):
        raise Refuse("Resize antialias=1 wired na")
    roi = np.asarray(a[1], dtype=np.float64).reshape(-1) \
        if len(a) > 1 and a[1] is not None and \
        np.asarray(a[1]).size else None
    scales = np.asarray(a[2], dtype=np.float64).reshape(-1) \
        if len(a) > 2 and a[2] is not None and \
        np.asarray(a[2]).size else None
    sizes = np.asarray(a[3]).reshape(-1) \
        if len(a) > 3 and a[3] is not None and \
        np.asarray(a[3]).size else None
    axes_attr = _attr(node, "axes")
    if axes_attr is not None:
        axes = [int(v) for v in axes_attr]
    elif sizes is not None and len(sizes) == x.ndim:
        axes = list(range(x.ndim))
    elif scales is not None and len(scales) == x.ndim:
        axes = list(range(x.ndim))
    elif roi is not None and len(roi) == 2 * x.ndim:
        axes = list(range(x.ndim))
    else:
        axes = list(range(x.ndim))
    axes = [ax if ax >= 0 else ax + x.ndim for ax in axes]
    out_shape = list(x.shape)
    scale_of = {}
    for i, ax in enumerate(axes):
        if sizes is not None:
            out_shape[ax] = int(sizes[i])
            scale_of[ax] = out_shape[ax] / x.shape[ax]
        elif scales is not None:
            scale_of[ax] = float(scales[i])
            out_shape[ax] = int(math.floor(
                x.shape[ax] * scales[i]))
        else:
            raise Refuse("Resize scales/sizes konotai nai")
    coord_mode = _attr(node, "coordinate_transformation_mode",
                       b"half_pixel") or b"half_pixel"
    if isinstance(coord_mode, bytes):
        coord_mode = coord_mode.decode()
    nearest_mode = _attr(node, "nearest_mode",
                         b"round_prefer_floor") or \
        b"round_prefer_floor"
    if isinstance(nearest_mode, bytes):
        nearest_mode = nearest_mode.decode()
    exclude = _attr(node, "exclude_outside", 0)
    y = x
    for ax in axes:
        in_n, out_n = x.shape[ax], out_shape[ax]
        if in_n == out_n and roi is None:
            continue
        scale = out_n / in_n
        pos = np.arange(out_n, dtype=np.float64)
        roi_start, roi_end = 0.0, float(in_n)
        if roi is not None and len(roi) == 2 * len(axes):
            i = axes.index(ax)
            roi_start, roi_end = roi[i], roi[i + len(axes)]
        elif roi is not None and len(roi) == 2 * x.ndim:
            roi_start, roi_end = roi[ax], roi[ax + x.ndim]
        span = roi_end - roi_start
        if coord_mode == "half_pixel":
            src = roi_start + (pos + 0.5) / scale - 0.5 \
                if roi is None else \
                roi_start + (pos + 0.5) * span / out_n - 0.5
        elif coord_mode == "pytorch_half_pixel":
            src = (pos + 0.5) / scale - 0.5 if out_n > 1 \
                else np.zeros(out_n)
            src = roi_start + src * (span / in_n)
        elif coord_mode == "align_corners":
            src = roi_start + pos * (span - 1) / \
                max(out_n - 1, 1) if out_n > 1 else \
                np.full(out_n, roi_start)
        elif coord_mode == "asymmetric":
            src = roi_start + pos / scale if roi is None \
                else roi_start + pos * span / out_n
        elif coord_mode == "tf_half_pixel_for_nn":
            src = roi_start + (pos + 0.5) / scale
        else:
            raise Refuse(f"Resize coordinate mode "
                         f"{coord_mode!r} chena na")
        if mode == "nearest":
            if nearest_mode == "floor":
                idx = np.floor(src)
            elif nearest_mode == "ceil":
                idx = np.ceil(src)
            elif nearest_mode == "round_prefer_floor":
                idx = np.floor(src + 0.5)
                idx = np.where(src - np.floor(src) == 0.5,
                               np.floor(src), idx)
            elif nearest_mode == "round_prefer_ceil":
                idx = np.floor(src + 0.5)
            else:
                raise Refuse(f"Resize nearest_mode "
                             f"{nearest_mode!r} chena na")
            idx = np.clip(idx.astype(np.int64), 0, in_n - 1)
            y = np.take(y, idx, axis=ax)
        else:
            lo = np.floor(src).astype(np.int64)
            frac = (src - lo).astype(np.float32)
            hi = lo + 1
            if exclude:
                w_lo = np.where((lo < 0) | (lo >= in_n),
                                0.0, 1 - frac)
                w_hi = np.where((hi < 0) | (hi >= in_n),
                                0.0, frac)
                tot = w_lo + w_hi
                w_lo = np.where(tot > 0, w_lo /
                                np.maximum(tot, 1e-12), 0)
                w_hi = np.where(tot > 0, w_hi /
                                np.maximum(tot, 1e-12), 0)
            else:
                w_lo, w_hi = 1 - frac, frac
            lo_c = np.clip(lo, 0, in_n - 1)
            hi_c = np.clip(hi, 0, in_n - 1)
            shape = [1] * y.ndim
            shape[ax] = out_n
            y = np.take(y, lo_c, axis=ax) * \
                w_lo.reshape(shape) + \
                np.take(y, hi_c, axis=ax) * \
                w_hi.reshape(shape)
    return np.ascontiguousarray(y, dtype=np.float32)


def _quantize(rt, node, a, dequant=False):
    x = _f32(a[0]).astype(np.float64)
    scale = _f32(a[1]).astype(np.float64)
    zp = a[2] if len(a) > 2 else None
    axis = _attr(node, "axis", 1)
    if scale.ndim:
        shape = [1] * x.ndim
        shape[axis if axis >= 0 else axis + x.ndim] = \
            scale.size
        scale = scale.reshape(shape)
        if zp is not None:
            zp = np.asarray(zp).reshape(shape)
    if dequant:
        y = (x - (zp if zp is not None else 0)) * scale
        return y.astype(np.float32)
    dt = np.asarray(zp).dtype if zp is not None else np.uint8
    info = np.iinfo(dt)
    y = np.round(x / scale) + (zp if zp is not None else 0)
    return np.clip(y, info.min, info.max).astype(dt)


def _gelu(rt, node, a):
    approx = _attr(node, "approximate", b"none") or b"none"
    if isinstance(approx, bytes):
        approx = approx.decode()
    kind = "gelu_pytorch_tanh" if approx == "tanh" else "gelu"
    return RH.gelu(_f32(a[0]), kind)


def _erf(x):
    if x.size > 4_000_000:
        raise Refuse("Erf boro tensor e slow (vectorize); "
                     "cap 4M elem")
    return np.vectorize(math.erf)(x.astype(np.float64)) \
        .astype(np.float32)


_OPS = {
    "Identity": lambda rt, n, a: a[0],
    "Dropout": lambda rt, n, a: [a[0]] + (
        [np.ones_like(a[0], dtype=bool)]
        if len(n["outputs"]) > 1 else []),
    "MatMul": lambda rt, n, a: _f32(a[0]) @ _f32(a[1]),
    "Gemm": _gemm,
    "Add": _binary(lambda x, y: np.asarray(x) + np.asarray(y)),
    "Sub": _binary(lambda x, y: np.asarray(x) - np.asarray(y)),
    "Mul": _binary(lambda x, y: np.asarray(x) * np.asarray(y)),
    "Div": _binary(_div),
    "Mod": _mod,
    "Pow": _binary(lambda x, y: np.power(_f32(x), _f32(y))),
    "Neg": _unary(lambda x: -x),
    "Abs": _unary(np.abs),
    "Sqrt": _unary(np.sqrt),
    "Exp": _unary(np.exp),
    "Log": _unary(np.log),
    "Reciprocal": _unary(lambda x: 1.0 / x),
    "Sign": _unary(np.sign),
    "Floor": _unary(np.floor),
    "Ceil": _unary(np.ceil),
    "Round": _unary(np.rint),
    "Erf": lambda rt, n, a: _erf(_f32(a[0])),
    "Sin": _unary(np.sin), "Cos": _unary(np.cos),
    "Tan": _unary(np.tan),
    "Relu": _unary(lambda x: np.maximum(x, 0)),
    "Sigmoid": _unary(lambda x: 1 / (1 + np.exp(-x))),
    "Tanh": _unary(np.tanh),
    "Gelu": _gelu,
    "Silu": _unary(RH.silu),
    "Mish": _unary(lambda x: x * np.tanh(np.log1p(np.exp(x)))),
    "Softplus": lambda rt, n, a: (
        np.log1p(np.exp(_attr(n, "beta", 1.0) * _f32(a[0])))
        / _attr(n, "beta", 1.0)),
    "Softsign": _unary(lambda x: x / (1 + np.abs(x))),
    "LeakyRelu": lambda rt, n, a: np.where(
        _f32(a[0]) >= 0, _f32(a[0]),
        _attr(n, "alpha", 0.01) * _f32(a[0])),
    "Elu": lambda rt, n, a: np.where(
        _f32(a[0]) >= 0, _f32(a[0]),
        _attr(n, "alpha", 1.0) * (np.exp(_f32(a[0])) - 1)),
    "Selu": lambda rt, n, a: _attr(n, "gamma", 1.0507) *
        np.where(_f32(a[0]) >= 0, _f32(a[0]),
                 _attr(n, "alpha", 1.67326) *
                 (np.exp(_f32(a[0])) - 1)),
    "PRelu": lambda rt, n, a: np.where(
        _f32(a[0]) >= 0, _f32(a[0]), _f32(a[1]) * _f32(a[0])),
    "HardSigmoid": lambda rt, n, a: np.clip(
        _attr(n, "alpha", 0.2) * _f32(a[0]) +
        _attr(n, "beta", 0.5), 0, 1),
    "HardSwish": _unary(lambda x: x * np.clip(
        x / 6 + 0.5, 0, 1)),
    "ThresholdedRelu": lambda rt, n, a: np.where(
        _f32(a[0]) > _attr(n, "alpha", 1.0), _f32(a[0]), 0),
    "Clip": _clip,
    "Softmax": lambda rt, n, a: _softmax(rt, n, a),
    "LogSoftmax": lambda rt, n, a: _softmax(rt, n, a, True),
    "LayerNormalization": _layernorm,
    "RMSNormalization": _rmsnorm,
    "GroupNormalization": _groupnorm,
    "BatchNormalization": _batchnorm,
    "InstanceNormalization": _instancenorm,
    "Transpose": lambda rt, n, a: np.transpose(
        a[0], _attr(n, "perm") or None),
    "Reshape": _reshape,
    "Flatten": lambda rt, n, a: np.reshape(
        a[0], (int(np.prod(a[0].shape[:_attr(n, "axis", 1)]))
               if _attr(n, "axis", 1) else 1, -1)),
    "Squeeze": _squeeze,
    "Unsqueeze": _unsqueeze,
    "Concat": lambda rt, n, a: np.concatenate(
        [np.asarray(x) for x in a], axis=_attr(n, "axis", 0)),
    "Split": _split,
    "Slice": _slice,
    "Gather": _gather,
    "GatherElements": _gather_elements,
    "Pad": _pad,
    "Expand": lambda rt, n, a: np.broadcast_to(
        a[0], tuple(int(v) for v in
                    np.asarray(a[1]).reshape(-1))).copy(),
    "Tile": lambda rt, n, a: np.tile(
        a[0], tuple(int(v) for v in
                    np.asarray(a[1]).reshape(-1))),
    "Shape": _shape_op,
    "Size": lambda rt, n, a: np.array(
        np.asarray(a[0]).size, dtype=np.int64),
    "Constant": _constant,
    "ConstantOfShape": lambda rt, n, a: np.full(
        tuple(int(v) for v in np.asarray(a[0]).reshape(-1)),
        float(_decode_tensor(rt.data, n["attrs"]["value"]["t"])
              .reshape(-1)[0])
        if "value" in n["attrs"] else 0.0, dtype=np.float32),
    "Range": lambda rt, n, a: np.arange(
        a[0], a[1], a[2] if len(a) > 2 else 1,
        dtype=np.asarray(a[0]).dtype),
    "OneHot": lambda rt, n, a: (
        np.eye(int(np.asarray(a[1]).reshape(-1)[0]),
               dtype=_f32(a[2]).dtype)[
            np.asarray(a[0]).astype(np.int64)] *
        (_f32(a[2]).reshape(-1)[1] -
         _f32(a[2]).reshape(-1)[0]) +
        _f32(a[2]).reshape(-1)[0]
        if _attr(n, "axis", -1) in (-1, np.asarray(a[0]).ndim)
        else (_ for _ in ()).throw(Refuse(
            "OneHot axis -1 chara wired na"))),
    "CumSum": lambda rt, n, a: np.cumsum(
        a[0], axis=int(np.asarray(a[1]).reshape(-1)[0])
        if len(a) > 1 and a[1] is not None
        else _attr(n, "axis", 0)),
    "DepthToSpace": _depth_to_space,
    "SpaceToDepth": _space_to_depth,
    "Cast": _cast,
    "Where": lambda rt, n, a: np.where(a[0], a[1], a[2]),
    "Equal": _binary(lambda x, y: np.asarray(x) == y),
    "NotEqual": _binary(lambda x, y: np.asarray(x) != y),
    "Less": _binary(lambda x, y: np.asarray(x) < y),
    "Greater": _binary(lambda x, y: np.asarray(x) > y),
    "LessOrEqual": _binary(lambda x, y: np.asarray(x) <= y),
    "GreaterOrEqual": _binary(lambda x, y: np.asarray(x) >= y),
    "And": _binary(lambda x, y: np.asarray(x) & np.asarray(y)),
    "Or": _binary(lambda x, y: np.asarray(x) | np.asarray(y)),
    "Xor": _binary(lambda x, y: np.asarray(x) ^ np.asarray(y)),
    "Not": lambda rt, n, a: ~np.asarray(a[0]),
    "IsNaN": lambda rt, n, a: np.isnan(_f32(a[0])),
    "IsInf": lambda rt, n, a: np.isinf(_f32(a[0])),
    "ReduceMean": _reduce(np.mean),
    "ReduceSum": _reduce(np.sum),
    "ReduceMax": _reduce(np.max),
    "ReduceMin": _reduce(np.min),
    "ReduceProd": _reduce(np.prod),
    "ArgMax": _arg_extreme(np.argmax),
    "ArgMin": _arg_extreme(np.argmin),
    "TopK": _topk,
    "Mean": lambda rt, n, a: np.mean(
        [_f32(x) for x in a], axis=0),
    "Sum": lambda rt, n, a: np.sum([_f32(x) for x in a],
                                   axis=0),
    "Min": lambda rt, n, a: np.minimum.reduce(
        [np.asarray(x) for x in a]),
    "Max": lambda rt, n, a: np.maximum.reduce(
        [np.asarray(x) for x in a]),
    "Conv": _conv,
    "Resize": _resize,
    "MaxPool": lambda rt, n, a: _pool(rt, n, a, "Max"),
    "AveragePool": lambda rt, n, a: _pool(rt, n, a,
                                          "Average"),
    "GlobalAveragePool": lambda rt, n, a: np.mean(
        _f32(a[0]), axis=tuple(range(2, a[0].ndim)),
        keepdims=True),
    "GlobalMaxPool": lambda rt, n, a: np.max(
        _f32(a[0]), axis=tuple(range(2, a[0].ndim)),
        keepdims=True),
    "Einsum": lambda rt, n, a: np.einsum(
        (_attr(n, "equation") or b"").decode(),
        *[_f32(x) for x in a]),
    "QuantizeLinear": lambda rt, n, a: _quantize(rt, n, a),
    "DequantizeLinear": lambda rt, n, a: _quantize(
        rt, n, a, dequant=True),
    "NonZero": lambda rt, n, a: np.stack(
        np.nonzero(a[0])).astype(np.int64),
    "Trilu": lambda rt, n, a: (
        np.triu(a[0], int(np.asarray(a[1]).reshape(-1)[0])
                if len(a) > 1 and a[1] is not None else 0)
        if _attr(n, "upper", 1) else
        np.tril(a[0], int(np.asarray(a[1]).reshape(-1)[0])
                if len(a) > 1 and a[1] is not None else 0)),
}


def supported_ops():
    return sorted(_OPS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--json")
    ap.add_argument("--max-elems", type=int, default=1 << 28)
    a = ap.parse_args()
    WF.guard_report_paths([a.json], [a.ckpt])
    rep = runtime_summary(a.ckpt, max_elems=a.max_elems)
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:4000])
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False)
    return 0 if not rep.get("skipped") else 2


if __name__ == "__main__":
    raise SystemExit(main())
