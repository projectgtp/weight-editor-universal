#!/usr/bin/env python3
"""GGUF + ONNX runtime tests (2026-12-30 L2 upgrade).

Synthetic fixture: llama GGUF (Q/K permuted, F32) vs ek-i
weight er safetensors HF runtime parity exact; qwen2 GGUF
(bias shoho, permute nai) parity; Q8_0 GGUF vs dequantized
safetensors parity; logit lens; arch/MoE/rope_freqs refuse;
ONNX correct protobuf field diye MatMul/Add/LayerNorm/
Relu/Softmax + Conv/MaxPool/Resize manual numpy parity,
external-data initializer, legacy field mapping, unsupported
op/domain refuse naam shoho; master + CLI runtime wiring;
original hash unchanged.
Run: python3 test_weight_runtime_gguf_onnx.py
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_formats as WF  # noqa: E402
import weight_runtime_gguf as RG  # noqa: E402
import weight_runtime_hf as RH  # noqa: E402
import weight_runtime_onnx as RO  # noqa: E402

_base = os.environ.get("WEIGHT_EDITOR_TEST_TMP") or None
TMP = tempfile.mkdtemp(prefix="weight-runtime-gguf-onnx-",
                       dir=_base)
rng = np.random.RandomState(7)
PASS = 0


def check(cond, msg):
    global PASS
    assert cond, msg
    PASS += 1
    print("PASS", msg)


# ---------- synthetic llama/qwen weights ----------
D, HD, NH, NKV, L, VOCAB, MLP = 32, 16, 2, 1, 2, 48, 64


def make_weights(bias=False):
    def r(*shape, s=0.08):
        return (rng.randn(*shape) * s).astype(np.float32)
    w = {"embed_tokens.weight": r(VOCAB, D),
         "norm.weight": np.ones(D, dtype=np.float32)}
    for i in range(L):
        p = f"layers.{i}."
        w[p + "input_layernorm.weight"] = np.ones(
            D, dtype=np.float32)
        w[p + "post_attention_layernorm.weight"] = np.ones(
            D, dtype=np.float32)
        w[p + "self_attn.q_proj.weight"] = r(NH * HD, D)
        w[p + "self_attn.k_proj.weight"] = r(NKV * HD, D)
        w[p + "self_attn.v_proj.weight"] = r(NKV * HD, D)
        w[p + "self_attn.o_proj.weight"] = r(D, NH * HD)
        w[p + "mlp.gate_proj.weight"] = r(MLP, D)
        w[p + "mlp.up_proj.weight"] = r(MLP, D)
        w[p + "mlp.down_proj.weight"] = r(D, MLP)
        if bias:
            for proj, n in (("q_proj", NH * HD),
                            ("k_proj", NKV * HD),
                            ("v_proj", NKV * HD)):
                w[p + f"self_attn.{proj}.bias"] = r(n, s=0.01)
    return w


def write_safetensors(dirpath, weights, model_type):
    os.makedirs(dirpath, exist_ok=True)
    header, blobs, off = {}, [], 0
    for name, arr in weights.items():
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32",
                        "shape": list(arr.shape),
                        "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hj = json.dumps(header).encode()
    path = os.path.join(dirpath, "model.safetensors")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj + b"".join(blobs))
    cfg = {"model_type": model_type, "hidden_size": D,
           "num_hidden_layers": L, "num_attention_heads": NH,
           "num_key_value_heads": NKV, "head_dim": HD,
           "intermediate_size": MLP, "vocab_size": VOCAB,
           "max_position_embeddings": 128,
           "rope_theta": 10000.0, "rms_norm_eps": 1e-6,
           "hidden_act": "silu"}
    with open(os.path.join(dirpath, "config.json"), "w") as f:
        json.dump(cfg, f)
    return path


def permute(arr, n_head):
    """convert_hf_to_gguf permute (llama Q/K)."""
    rows = arr.shape[0]
    hd = rows // n_head
    rest = arr.shape[1:]
    a = arr.reshape(n_head, 2, hd // 2, *rest).swapaxes(1, 2)
    return np.ascontiguousarray(a.reshape(arr.shape))


def gguf_string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors, meta):
    """tensors: {name: (dtype_name, array)}; meta:
    {key: (vtype, value)} vtype 8 str, 4 u32, 6 f32,
    9 array-of-str."""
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
        elif vtype == 9:
            out += struct.pack("<IQ", 8, len(v))
            for s in v:
                out += gguf_string(s)
    infos, blobs, off = bytearray(), [], 0
    for name, (tname, arr) in tensors.items():
        raw = WF.gguf_encode(arr, tname)
        infos += gguf_string(name)
        infos += struct.pack("<I", arr.ndim)
        for d in reversed(arr.shape):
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


def gguf_meta(arch):
    return {
        "general.architecture": (8, arch),
        "general.alignment": (4, 32),
        f"{arch}.block_count": (4, L),
        f"{arch}.context_length": (4, 128),
        f"{arch}.embedding_length": (4, D),
        f"{arch}.feed_forward_length": (4, MLP),
        f"{arch}.attention.head_count": (4, NH),
        f"{arch}.attention.head_count_kv": (4, NKV),
        f"{arch}.attention.key_length": (4, HD),
        f"{arch}.attention.value_length": (4, HD),
        f"{arch}.rope.freq_base": (6, 10000.0),
        f"{arch}.attention.layer_norm_rms_epsilon": (6, 1e-6),
        "tokenizer.ggml.tokens": (9, ["<unk>", "<s>", "</s>",
                                      "Ġhello"] +
                                  [f"tok{i}" for i in
                                   range(4, VOCAB)]),
        "tokenizer.ggml.eos_token_id": (4, 2),
    }


_LAYER_REV = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.q_proj.bias": "attn_q.bias",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.k_proj.bias": "attn_k.bias",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.v_proj.bias": "attn_v.bias",
    "self_attn.o_proj.weight": "attn_output.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}


def to_gguf_tensors(weights, arch, quant=None):
    out = {}
    for name, arr in weights.items():
        if name == "embed_tokens.weight":
            gg = "token_embd.weight"
        elif name == "norm.weight":
            gg = "output_norm.weight"
        else:
            _, idx, rest = name.split(".", 2)
            gg = f"blk.{idx}.{_LAYER_REV[rest]}"
        a = arr
        if arch == "llama" and gg.endswith(
                ("attn_q.weight", "attn_k.weight")):
            heads = NH if "attn_q" in gg else NKV
            a = permute(arr, heads)
        dtype = "F32"
        if quant and arr.ndim == 2:
            dtype = quant
        out[gg] = (dtype, a)
    return out


IDS = [1, 3, 10, 20]

# --- llama F32 parity (permute inverse proof) ---
w = make_weights()
st_path = write_safetensors(os.path.join(TMP, "llama-st"),
                            w, "llama")
gg_path = os.path.join(TMP, "llama.gguf")
write_gguf(gg_path, to_gguf_tensors(w, "llama"),
           gguf_meta("llama"))
h0 = WF.sha256(gg_path)
with RH.HFRuntime(st_path) as rt:
    ref = rt.forward(IDS)
with RG.GGUFRuntime(gg_path) as rt:
    got = rt.forward(IDS)
    lens = rt.logit_lens(IDS, topk=3)
    check(rt.cfg["n_head"] == NH and rt.cfg["n_kv_head"] == NKV
          and rt.cfg["vocab"] == VOCAB,
          "gguf llama metadata config")
    check(rt.labels.token_label(3) == " hello",
          "gguf tokenizer label Ġ->space")
diff = float(np.max(np.abs(ref - got)))
check(diff < 1e-5,
      f"gguf llama F32 parity vs safetensors diff={diff:.2e}")
check(len(lens["stages"]) == L + 1 and
      lens["greedy_next_id"] == int(np.argmax(got[-1])),
      "gguf logit lens stages+greedy")
check(WF.sha256(gg_path) == h0, "gguf original hash unchanged")

# --- qwen2 bias, permute nai ---
w2 = make_weights(bias=True)
st2 = write_safetensors(os.path.join(TMP, "qwen-st"), w2,
                        "qwen2")
gg2 = os.path.join(TMP, "qwen2.gguf")
write_gguf(gg2, to_gguf_tensors(w2, "qwen2"),
           gguf_meta("qwen2"))
with RH.HFRuntime(st2) as rt:
    ref2 = rt.forward(IDS)
with RG.GGUFRuntime(gg2) as rt:
    got2 = rt.forward(IDS)
diff2 = float(np.max(np.abs(ref2 - got2)))
check(diff2 < 1e-5,
      f"gguf qwen2+bias parity diff={diff2:.2e}")

# --- Q8_0 quantized: dequantized safetensors er sathe parity ---
gg3 = os.path.join(TMP, "qwen2-q8.gguf")
tensors_q = to_gguf_tensors(w2, "qwen2", quant="Q8_0")
write_gguf(gg3, tensors_q, gguf_meta("qwen2"))
# dequantized weight diye safetensors banai (HF naam e)
info = WF.parse_gguf(gg3)
rev = {v: k for k, v in _LAYER_REV.items()}
deq = {}
for t in info["tensors"]:
    arr = WF.read_tensor(gg3, info, t)
    if t["name"] == "token_embd.weight":
        deq["embed_tokens.weight"] = arr
    elif t["name"] == "output_norm.weight":
        deq["norm.weight"] = arr
    else:
        _, idx, rest = t["name"].split(".", 2)
        deq[f"layers.{idx}.{rev[rest]}"] = arr
st3 = write_safetensors(os.path.join(TMP, "qwen-deq"), deq,
                        "qwen2")
with RH.HFRuntime(st3) as rt:
    ref3 = rt.forward(IDS)
with RG.GGUFRuntime(gg3) as rt:
    got3 = rt.forward(IDS)
    gen = rt.generate([1, 3], 4)
diff3 = float(np.max(np.abs(ref3 - got3)))
check(diff3 < 1e-5,
      f"gguf Q8_0 dequant parity diff={diff3:.2e}")
check(len(gen) >= 1 and all(0 <= g < VOCAB for g in gen),
      "gguf greedy generate ids valid")

# --- refuse gula ---
bad = os.path.join(TMP, "gemma.gguf")
write_gguf(bad, to_gguf_tensors(w, "llama"),
           gguf_meta("gemma"))
rep = RG.runtime_summary(bad)
check(rep["skipped"] and "gemma" in rep["reason"],
      "gguf arch gemma refuse naam shoho")
moe_tensors = to_gguf_tensors(w, "llama")
moe_tensors["blk.0.ffn_gate_exps.weight"] = (
    "F32", np.zeros((2, MLP, D), dtype=np.float32))
moe_path = os.path.join(TMP, "moe.gguf")
write_gguf(moe_path, moe_tensors, gguf_meta("llama"))
rep = RG.runtime_summary(moe_path)
check(rep["skipped"] and "ffn_gate_exps" in rep["reason"],
      "gguf MoE expert refuse")
freq_tensors = to_gguf_tensors(w, "llama")
freq_tensors["rope_freqs.weight"] = (
    "F32", np.full(HD // 2, 2.0, dtype=np.float32))
freq_path = os.path.join(TMP, "freq.gguf")
write_gguf(freq_path, freq_tensors, gguf_meta("llama"))
rep = RG.runtime_summary(freq_path)
check(rep["skipped"] and "rope_freqs" in rep["reason"],
      "gguf rope_freqs!=1 refuse")

# ---------- ONNX fixture (sothik field number) ----------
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
    return varint(num << 3) + varint(v)


def f_len(num, payload):
    if isinstance(payload, str):
        payload = payload.encode()
    return varint((num << 3) | 2) + varint(len(payload)) + payload


def f_packed(num, vals):
    return f_len(num, b"".join(varint(v) for v in vals))


def onnx_tensor(name, arr, external=None):
    arr = np.asarray(arr)
    dt = {np.dtype("float32"): 1, np.dtype("int64"): 7,
          np.dtype("int32"): 6}[arr.dtype]
    out = f_packed(1, list(arr.shape)) + f_var(2, dt)
    out += f_len(8, name)
    if external:
        for k, v in external.items():
            out += f_len(13, f_len(1, k) + f_len(2, str(v)))
        out += f_var(14, 1)
    else:
        out += f_len(9, arr.astype(
            "<f4" if dt == 1 else "<i8" if dt == 7 else "<i4"
        ).tobytes())
    return out


def attr_i(name, v):
    return f_len(1, name) + f_var(3, v) + f_var(20, 2)


def attr_f(name, v):
    return f_len(1, name) + varint((2 << 3) | 5) + \
        struct.pack("<f", v) + f_var(20, 1)


def attr_s(name, v):
    return f_len(1, name) + f_len(4, v) + f_var(20, 3)


def attr_ints(name, vals):
    return f_len(1, name) + f_packed(8, vals) + f_var(20, 7)


def onnx_node(op, ins, outs, attrs=(), domain=""):
    out = b"".join(f_len(1, i) for i in ins)
    out += b"".join(f_len(2, o) for o in outs)
    out += f_len(4, op)
    for a in attrs:
        out += f_len(5, a)
    if domain:
        out += f_len(7, domain)
    return out


def value_info(name, shape, dt=1):
    dims = b""
    for d in shape:
        if isinstance(d, str):
            dims += f_len(1, f_len(2, d))
        else:
            dims += f_len(1, f_var(1, d))
    tt = f_var(1, dt) + f_len(2, dims)
    return f_len(1, name) + f_len(2, f_len(1, tt))


def write_onnx(path, nodes, inits, inputs, outputs,
               legacy=False):
    graph = b"".join(f_len(1, n) for n in nodes)
    graph += f_len(2, "g")
    graph += b"".join(f_len(5, t) for t in inits)
    in_f, out_f = (13, 14) if legacy else (11, 12)
    graph += b"".join(f_len(in_f, v) for v in inputs)
    graph += b"".join(f_len(out_f, v) for v in outputs)
    opset = f_len(1, "") + f_var(2, 13)
    model = f_var(1, 7)
    if legacy:
        model += f_len(2, opset)
    else:
        model += f_len(2, "test-producer")
        model += f_len(8, opset)
    model += f_len(7, graph)
    with open(path, "wb") as f:
        f.write(model)


# MatMul -> Add -> LayerNorm -> Relu -> Softmax ; Gather branch
x = rng.randn(2, 4).astype(np.float32)
Wm = (rng.randn(4, 6) * 0.3).astype(np.float32)
bias = (rng.randn(6) * 0.1).astype(np.float32)
ln_w = np.ones(6, dtype=np.float32)
ln_b = np.zeros(6, dtype=np.float32)
nodes = [
    onnx_node("MatMul", ["x", "W"], ["mm"]),
    onnx_node("Add", ["mm", "bias"], ["ab"]),
    onnx_node("LayerNormalization", ["ab", "ln_w", "ln_b"],
              ["ln"], [attr_i("axis", -1),
                       attr_f("epsilon", 1e-5)]),
    onnx_node("Relu", ["ln"], ["r"]),
    onnx_node("Softmax", ["r"], ["y"], [attr_i("axis", -1)]),
    onnx_node("Gather", ["y", "idx"], ["g"],
              [attr_i("axis", 1)]),
    onnx_node("ReduceMean", ["y"], ["ym"],
              [attr_ints("axes", [1]), attr_i("keepdims", 0)]),
]
inits = [onnx_tensor("W", Wm), onnx_tensor("bias", bias),
         onnx_tensor("ln_w", ln_w), onnx_tensor("ln_b", ln_b),
         onnx_tensor("idx", np.array([0, 2], dtype=np.int64))]
onnx_path = os.path.join(TMP, "tiny.onnx")
write_onnx(onnx_path, nodes, inits,
           [value_info("x", [2, 4])],
           [value_info("y", [2, 6]), value_info("g", [2, 2]),
            value_info("ym", [2])])
h_onnx = WF.sha256(onnx_path)
with RO.ONNXRuntime(onnx_path) as rt:
    outs = rt.run({"x": x})
    check(rt.opset == 13 and not rt.legacy_mapping,
          "onnx sothik field mapping parse")
ab = x @ Wm + bias
ln = (ab - ab.mean(-1, keepdims=True)) / np.sqrt(
    ab.var(-1, keepdims=True) + 1e-5)
r = np.maximum(ln, 0)
e = np.exp(r - r.max(-1, keepdims=True))
y_ref = e / e.sum(-1, keepdims=True)
check(np.allclose(outs["y"], y_ref, atol=1e-6),
      "onnx MatMul/Add/LN/Relu/Softmax parity")
check(np.allclose(outs["g"], y_ref[:, [0, 2]], atol=1e-6)
      and np.allclose(outs["ym"], y_ref.mean(1), atol=1e-6),
      "onnx Gather/ReduceMean parity")
check(WF.sha256(onnx_path) == h_onnx,
      "onnx original hash unchanged")

# Conv + MaxPool + Resize nearest manual parity
xc = rng.randn(1, 2, 4, 4).astype(np.float32)
wc = (rng.randn(3, 2, 3, 3) * 0.2).astype(np.float32)
bc = (rng.randn(3) * 0.1).astype(np.float32)
nodes2 = [
    onnx_node("Conv", ["x", "W", "b"], ["c"],
              [attr_ints("pads", [1, 1, 1, 1]),
               attr_ints("strides", [1, 1])]),
    onnx_node("MaxPool", ["c"], ["p"],
              [attr_ints("kernel_shape", [2, 2]),
               attr_ints("strides", [2, 2])]),
    onnx_node("Resize", ["p", "roi", "scales"], ["y"],
              [attr_s("mode", "nearest"),
               attr_s("coordinate_transformation_mode",
                      "asymmetric"),
               attr_s("nearest_mode", "floor")]),
]
inits2 = [onnx_tensor("W", wc), onnx_tensor("b", bc),
          onnx_tensor("roi", np.zeros(0, dtype=np.float32)),
          onnx_tensor("scales",
                      np.array([1, 1, 2, 2], dtype=np.float32))]
conv_path = os.path.join(TMP, "conv.onnx")
write_onnx(conv_path, nodes2, inits2,
           [value_info("x", [1, 2, 4, 4])],
           [value_info("y", [1, 3, 4, 4])])
with RO.ONNXRuntime(conv_path) as rt:
    out_c = rt.run({"x": xc})["y"]
xp = np.pad(xc, [(0, 0), (0, 0), (1, 1), (1, 1)])
conv_ref = np.zeros((1, 3, 4, 4), dtype=np.float32)
for i in range(4):
    for j in range(4):
        patch = xp[:, :, i:i + 3, j:j + 3]
        conv_ref[0, :, i, j] = np.einsum(
            "cij,ocij->o", patch[0], wc) + bc
pool_ref = conv_ref.reshape(1, 3, 2, 2, 2, 2).max(axis=(3, 5))
resize_ref = np.repeat(np.repeat(pool_ref, 2, axis=2), 2,
                       axis=3)
check(np.allclose(out_c, resize_ref, atol=1e-5),
      "onnx Conv/MaxPool/Resize parity")

# external-data initializer
ext_arr = (rng.randn(4, 4) * 0.2).astype(np.float32)
with open(os.path.join(TMP, "ext.bin"), "wb") as f:
    f.write(ext_arr.astype("<f4").tobytes())
ext_nodes = [onnx_node("MatMul", ["x", "W"], ["y"])]
ext_inits = [onnx_tensor("W", ext_arr, external={
    "location": "ext.bin", "offset": 0,
    "length": ext_arr.nbytes})]
ext_path = os.path.join(TMP, "ext.onnx")
write_onnx(ext_path, ext_nodes, ext_inits,
           [value_info("x", [2, 4])], [value_info("y", [2, 4])])
with RO.ONNXRuntime(ext_path) as rt:
    out_e = rt.run({"x": x})["y"]
check(np.allclose(out_e, x @ ext_arr, atol=1e-6),
      "onnx external-data initializer forward")

# legacy field mapping (package er purono synthetic style)
legacy_path = os.path.join(TMP, "legacy.onnx")
write_onnx(legacy_path, nodes, inits,
           [value_info("x", [2, 4])],
           [value_info("y", [2, 6]), value_info("g", [2, 2]),
            value_info("ym", [2])], legacy=True)
with RO.ONNXRuntime(legacy_path) as rt:
    out_l = rt.run({"x": x})
    check(rt.legacy_mapping, "onnx legacy mapping chena")
check(np.allclose(out_l["y"], y_ref, atol=1e-6),
      "onnx legacy mapping forward parity")

# unsupported op / domain refuse naam shoho
bad_nodes = [onnx_node("LSTM", ["x"], ["y"])]
bad_path = os.path.join(TMP, "lstm.onnx")
write_onnx(bad_path, bad_nodes, [],
           [value_info("x", [2, 4])], [value_info("y", [2, 4])])
rep = RO.runtime_summary(bad_path)
check(rep["skipped"] and "LSTM" in rep["reason"],
      "onnx LSTM refuse naam shoho")
zip_nodes = [onnx_node("ZipMap", ["x"], ["y"],
                       domain="ai.onnx.ml")]
zip_path = os.path.join(TMP, "zip.onnx")
write_onnx(zip_path, zip_nodes, [],
           [value_info("x", [2, 4])], [value_info("y", [2, 4])])
rep = RO.runtime_summary(zip_path)
check(rep["skipped"] and "ZipMap" in rep["reason"],
      "onnx ZipMap domain refuse")

# master + CLI wiring
import weight_master as WM  # noqa: E402
rep = WM.runtime_summary(gg_path, "gguf")
check(not rep.get("skipped") and
      rep["adapter"].startswith("gguf-llama") and
      rep["logit_lens"],
      "master gguf runtime summary")
rep = WM.runtime_summary(onnx_path, "onnx")
check(not rep.get("skipped") and
      rep["onnx"]["probe_outputs"]["y"]["shape"] == [2, 6],
      "master onnx runtime summary")
cli = subprocess.run(
    [sys.executable,
     os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  "weight_editor_cli.py"),
     "runtime", gg_path, "--ids", "1,3,10"],
    capture_output=True, text=True)
check(cli.returncode == 0 and "gguf-llama" in cli.stdout,
      "CLI runtime gguf")
cli = subprocess.run(
    [sys.executable,
     os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  "weight_editor_cli.py"),
     "runtime", onnx_path],
    capture_output=True, text=True)
check(cli.returncode == 0 and "onnx-numpy" in cli.stdout,
      "CLI runtime onnx")

print(f"\n{PASS} check PASS")
