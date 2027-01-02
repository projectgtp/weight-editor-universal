#!/usr/bin/env python3
"""GGUF transformer runtime adapter (numpy, dequant on demand).

2026-12-30 L2 upgrade: age GGUF runtime chilo na (inspect/
meaning/edit matro). Ekhon:
- general.architecture llama / qwen2 / qwen3 (dense) GGUF
  forward + logit lens chole. Tensor naam GGUF (blk.N.*)
  theke HF naam e map kore weight_runtime_hf er-i math
  (rms_norm/rope/attention/MLP/logit-lens) reuse hoy --
  alada forward copy na, tai HF path er sathe parity
  synthetic test e exact check kora jay.
- Quantized tensor (Q4_K_M ityadi) mmap theke chunk/row
  onujayi dequant hoy (weight_formats.gguf_decode), LRU
  cache RAM budget er moddhe. Puro model float32 te
  RAM e othe na.
- llama arch e convert_hf_to_gguf Q/K weight permute kore
  (llama.cpp interleaved RoPE er jonno); ekhane row
  un-permute kore HF rotate_half RoPE chalano hoy.
  qwen2/qwen3 GGUF e permute hoy na (NeoX RoPE), tai
  un-permute o na.
- Metadata theke config: block_count / embedding_length /
  head_count(_kv) / key_length / feed_forward_length /
  rope.freq_base / dimension_count / rms epsilon /
  sliding_window / context_length. Na thakle shape theke
  infer (HF adapter er niyom), mismatch hole refuse.
- Tokenizer label: tokenizer.ggml.tokens metadata theke
  top-token text label (encode nai -- input token id).
  Label na thakle <id:N>, guess na.

Honest refuse: onno architecture (gemma/phi3/mistral3/
deepseek...), MoE expert tensor (ffn_*_exps), per-layer
head/ffn array ja soman na, key_length != value_length,
rope_freqs.weight 1 na hole (llama3 freq-factor table
wired na), yarn/llama3 rope scaling, sliding_window
pattern, decode-unsupported quant type. Fake forward na.
KV-cache nai: generate() prottek step e puro forward
(slow, kintu exact); boro model e seta mathay rekho.
"""
import argparse
import json
import mmap
import os
import re
import struct
import sys
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_formats as WF  # noqa: E402
import weight_runtime_hf as RH  # noqa: E402

Refuse = RH.Refuse
SUPPORTED_ARCH = ("llama", "qwen2", "qwen3")

_GGUF_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I",
                5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q",
                12: "<d"}


def _parse_header(mm):
    """GGUF header: full metadata (tokenizer tokens shoho,
    WF.parse_gguf lomba array truncate kore bole ekhane
    alada) + tensor table. Return (meta, tensors, data_start).
    tensors: list of dict name/shape/dtype/file_offset/bytes."""
    if bytes(mm[:4]) != b"GGUF":
        raise Refuse("GGUF magic nai")
    off = 4

    def take(fmt):
        nonlocal off
        size = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, mm, off)
        off += size
        return vals[0] if len(vals) == 1 else vals

    def string():
        nonlocal off
        n = take("<Q")
        s = bytes(mm[off:off + n]).decode("utf-8", "replace")
        off += n
        return s

    def value(vtype):
        if vtype == 8:
            return string()
        if vtype == 9:
            etype = take("<I")
            count = take("<Q")
            return [value(etype) for _ in range(count)]
        fmt = _GGUF_SCALAR.get(vtype)
        if fmt is None:
            raise Refuse(f"GGUF metadata value type {vtype} "
                         f"chena na")
        return take(fmt)

    version = take("<I")
    if version not in (2, 3):
        raise Refuse(f"GGUF version {version} supported na "
                     f"(2/3 lage; v1 layout alada)")
    tensor_count = take("<Q")
    kv_count = take("<Q")
    meta = {}
    for _ in range(kv_count):
        key = string()
        meta[key] = value(take("<I"))
    tensors = []
    for _ in range(tensor_count):
        name = string()
        n_dims = take("<I")
        dims = [take("<Q") for _ in range(n_dims)]
        ttype = take("<I")
        offset = take("<Q")
        tname, be, bb = WF.GGUF_TYPES.get(
            ttype, (f"TYPE{ttype}", 1, 1))
        elems = int(np.prod(dims)) if dims else 1
        tensors.append({
            "name": name, "shape": tuple(reversed(dims)),
            "dtype": tname, "type_id": ttype, "params": elems,
            "offset": offset, "bytes": elems // be * bb,
            "block_elems": be, "block_bytes": bb})
    alignment = int(meta.get("general.alignment", 32))
    data_start = (off + alignment - 1) // alignment * alignment
    for t in tensors:
        t["file_offset"] = data_start + t["offset"]
    return meta, tensors, data_start


def _unpermute_rows(arr, n_head):
    """convert_hf_to_gguf permute() er inverse (llama Q/K).
    arr (rows, ...) ba 1D bias (rows,)."""
    rows = arr.shape[0]
    if rows % n_head or (rows // n_head) % 2:
        raise Refuse(f"un-permute hobe na: rows {rows} "
                     f"n_head {n_head}")
    hd = rows // n_head
    rest = arr.shape[1:]
    a = arr.reshape(n_head, hd // 2, 2, *rest)
    a = a.swapaxes(1, 2)
    return np.ascontiguousarray(a.reshape(arr.shape))


class GGUFTensor:
    """HF LazyTensor er moto handle: shape ache, data
    chaile mmap theke dequant hoy. Row slice e sudhu oi
    row gulor byte dequant hoy (row block-aligned hole)."""
    __slots__ = ("store", "name", "shape", "dtype", "offset",
                 "nbytes", "params", "block_elems",
                 "block_bytes", "unpermute_heads")

    def __init__(self, store, meta):
        self.store = store
        self.name = meta["name"]
        self.shape = tuple(meta["shape"])
        self.dtype = meta["dtype"]
        self.offset = int(meta["file_offset"])
        self.nbytes = int(meta["bytes"])
        self.params = int(meta["params"])
        self.block_elems = int(meta["block_elems"])
        self.block_bytes = int(meta["block_bytes"])
        self.unpermute_heads = None   # llama Q/K hole set hoy

    @property
    def float32_bytes(self):
        return max(1, self.params) * 4

    def _decode(self, raw, shape):
        arr = WF.gguf_decode(raw, self.dtype, shape)
        if arr is None:
            raise Refuse(f"tensor {self.name} dtype "
                         f"{self.dtype} dequant supported na")
        return np.asarray(arr, dtype=np.float32)

    def materialize(self):
        raw = bytes(self.store.mm[self.offset:
                                  self.offset + self.nbytes])
        arr = self._decode(raw, self.shape)
        if self.unpermute_heads:
            arr = _unpermute_rows(arr, self.unpermute_heads)
        return arr

    def _row_bytes(self):
        """Per-row byte, row block-aligned hole; na hole None."""
        if len(self.shape) != 2:
            return None
        row_elems = self.shape[1]
        if row_elems % self.block_elems:
            return None
        return row_elems // self.block_elems * self.block_bytes

    def rows(self, idx):
        idx = np.asarray(idx)
        if self.unpermute_heads or self._row_bytes() is None:
            return self.materialize()[idx]
        rb = self._row_bytes()
        out = np.empty((len(idx), self.shape[1]),
                       dtype=np.float32)
        for j, r in enumerate(idx):
            a = self.offset + int(r) * rb
            out[j] = self._decode(
                bytes(self.store.mm[a:a + rb]),
                (self.shape[1],))
        self.store.stats["streamed_bytes"] += rb * len(idx)
        return out

    def row_slice(self, a, b):
        if self.unpermute_heads or self._row_bytes() is None:
            return self.materialize()[a:b]
        rb = self._row_bytes()
        raw = bytes(self.store.mm[self.offset + a * rb:
                                  self.offset + b * rb])
        self.store.stats["streamed_bytes"] += len(raw)
        return self._decode(raw, (b - a, self.shape[1]))

    def col_slice(self, a, b):
        return self.materialize()[:, a:b]

    def __array__(self, dtype=None):
        arr = self.materialize()
        return arr.astype(dtype) if dtype else arr


class GGUFStore:
    """mmap + dequant LRU cache, HF LazyStore er interface."""
    fmt = "gguf"

    def __init__(self, path, ram_budget_bytes=None):
        self.path = path
        self.budget = int(ram_budget_bytes) \
            if ram_budget_bytes else RH.default_ram_budget()
        self._file = open(path, "rb")
        try:
            self.mm = mmap.mmap(self._file.fileno(), 0,
                                access=mmap.ACCESS_READ)
            self.meta, infos, _ = _parse_header(self.mm)
        except Exception:
            self._file.close()
            raise
        self.tensors = {}
        self.params = 0
        for t in infos:
            if t["name"] in self.tensors:
                raise Refuse(f"duplicate tensor {t['name']}")
            self.tensors[t["name"]] = GGUFTensor(self, t)
            self.params += t["params"]
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self.stats = {"cache_hits": 0, "cache_misses": 0,
                      "evictions": 0, "oversize_bypass": 0,
                      "streamed_bytes": 0,
                      "peak_cache_bytes": 0,
                      "materialized_tensors": 0,
                      "dequantized_tensors": 0}

    def get(self, name):
        if name in self._cache:
            self.stats["cache_hits"] += 1
            self._cache.move_to_end(name)
            return self._cache[name]
        self.stats["cache_misses"] += 1
        arr = self.tensors[name].materialize()
        self.stats["materialized_tensors"] += 1
        self.stats["dequantized_tensors"] += 1
        nb = arr.nbytes
        if nb > self.budget:
            self.stats["oversize_bypass"] += 1
            return arr
        while self._cache_bytes + nb > self.budget \
                and self._cache:
            _k, old = self._cache.popitem(last=False)
            self._cache_bytes -= old.nbytes
            self.stats["evictions"] += 1
        self._cache[name] = arr
        self._cache_bytes += nb
        self.stats["peak_cache_bytes"] = max(
            self.stats["peak_cache_bytes"], self._cache_bytes)
        return arr

    def memory_report(self):
        return {"ram_budget_bytes": self.budget,
                "cache_bytes_now": self._cache_bytes,
                "cached_tensors": len(self._cache),
                "mmap_files_open": 1, **self.stats}

    def close(self):
        if getattr(self, "mm", None) is not None:
            self.mm.close()
            self.mm = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None
        self._cache.clear()
        self._cache_bytes = 0


# GGUF naam -> HF canonical naam (dense llama/qwen2/qwen3)
_GLOBAL_MAP = {
    "token_embd.weight": "embed_tokens.weight",
    "output_norm.weight": "norm.weight",
    "output.weight": "lm_head.weight",
    "output.bias": "lm_head.bias",
}
_LAYER_MAP = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn_norm.bias": "input_layernorm.bias",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_q.bias": "self_attn.q_proj.bias",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_k.bias": "self_attn.k_proj.bias",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_v.bias": "self_attn.v_proj.bias",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_output.bias": "self_attn.o_proj.bias",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_norm.bias": "post_attention_layernorm.bias",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_gate.bias": "mlp.gate_proj.bias",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_up.bias": "mlp.up_proj.bias",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_down.bias": "mlp.down_proj.bias",
}


class _GGUFLabels:
    """tokenizer.ggml.tokens theke label matro (encode nai)."""

    def __init__(self, tokens, source):
        self.tokens = tokens
        self.source = source

    def label_token(self, tid):
        known = 0 <= int(tid) < len(self.tokens)
        return {"known": known,
                "text": self.token_label(tid) if known
                else f"<id:{tid}>"}

    def token_label(self, tid):
        tid = int(tid)
        if not 0 <= tid < len(self.tokens):
            return f"<id:{tid}>"
        s = self.tokens[tid]
        # byte-level BPE marker: Ġ=space, Ċ=newline
        return s.replace("Ġ", " ").replace("Ċ", "\n")

    def summary(self):
        return {"kind": "gguf-metadata-labels",
                "vocab_size": len(self.tokens),
                "source": self.source,
                "warnings": ["label matro, encode nai: "
                             "input token id lagbe"]}


class GGUFRuntime(RH.HFRuntime):
    """HFRuntime er math, GGUF store + naam map diye."""

    def __init__(self, path, max_params=None, max_seq=None,
                 ram_budget_bytes=None):
        self.path = path
        self.max_seq = max_seq
        self.config_path = None
        self.store = GGUFStore(path, ram_budget_bytes)
        try:
            self._setup(max_params)
        except Exception:
            self.store.close()
            raise

    def _meta_scalar(self, arch, suffix):
        v = self.store.meta.get(f"{arch}.{suffix}")
        if isinstance(v, list):
            if v and all(x == v[0] for x in v):
                return v[0]
            raise Refuse(f"metadata {arch}.{suffix} per-layer "
                         f"array soman na ({v[:6]}...): "
                         f"runtime wired na")
        return v

    def _setup(self, max_params):
        meta = self.store.meta
        self.fmt = "gguf"
        self.params = self.store.params
        self.budget = self.store.budget
        if max_params is not None and self.params > max_params:
            raise Refuse(f"params {self.params:,} > caller "
                         f"cap {max_params:,}")
        arch = meta.get("general.architecture")
        if arch not in SUPPORTED_ARCH:
            raise Refuse(
                f"GGUF architecture {arch!r} runtime supported "
                f"na (llama/qwen2/qwen3 dense matro); "
                f"inspect/meaning/edit cholbe")
        self.gguf_arch = arch
        notes = [f"GGUF arch {arch}: dequant-on-demand, "
                 f"HF llama math reuse"]
        if arch == "llama":
            notes.append("llama Q/K row un-permute "
                         "(convert permute inverse) + "
                         "rotate_half RoPE")
        # ---- naam map ----
        canon = {}          # HF naam -> GGUF naam
        unmapped = []
        for name in self.store.tensors:
            if name in _GLOBAL_MAP:
                canon[_GLOBAL_MAP[name]] = name
                continue
            m = re.match(r"blk\.(\d+)\.(.+)$", name)
            if m and m.group(2) in _LAYER_MAP:
                canon[f"layers.{m.group(1)}."
                      f"{_LAYER_MAP[m.group(2)]}"] = name
            else:
                unmapped.append(name)
        blk_unmapped = [n for n in unmapped
                        if n.startswith("blk.")]
        if blk_unmapped:
            raise Refuse(
                f"layer tensor chena/wired na: "
                f"{blk_unmapped[:4]}"
                f"{'...' if len(blk_unmapped) > 4 else ''} "
                f"(MoE expert/rel-bias ityadi runtime e nai, "
                f"guess kore forward na)")
        if "rope_freqs.weight" in unmapped:
            freqs = self.store.get("rope_freqs.weight")
            if not np.allclose(freqs, 1.0, atol=1e-6):
                raise Refuse(
                    "rope_freqs.weight 1 na (llama3 freq-"
                    "factor): exact RoPE wired na, refuse")
            notes.append("rope_freqs.weight sob 1: ignore")
            unmapped.remove("rope_freqs.weight")
        if unmapped:
            notes.append(f"unmapped non-layer tensor ignore: "
                         f"{unmapped[:4]}")
        # decode-unsupported mapped tensor agei refuse
        for hf, gg in canon.items():
            dt = self.store.tensors[gg].dtype
            if dt not in WF.GGUF_DECODE:
                raise Refuse(f"tensor {gg} dtype {dt} dequant "
                             f"supported na")
        # ---- metadata -> HF config ----
        def ms(suffix):
            return self._meta_scalar(arch, suffix)

        key_len = ms("attention.key_length")
        val_len = ms("attention.value_length")
        if key_len is not None and val_len is not None \
                and int(key_len) != int(val_len):
            raise Refuse(f"key_length {key_len} != "
                         f"value_length {val_len}: HF runtime "
                         f"head_dim ekta dhore, refuse")
        sw_pattern = meta.get(
            f"{arch}.attention.sliding_window_pattern")
        if sw_pattern not in (None, 1, True):
            raise Refuse(f"sliding_window_pattern "
                         f"{sw_pattern} wired na (prottek "
                         f"layer e soman sliding dhora jay na)")
        raw_cfg = {"model_type": arch}
        for cfg_key, suffix in (
                ("hidden_size", "embedding_length"),
                ("num_hidden_layers", "block_count"),
                ("num_attention_heads",
                 "attention.head_count"),
                ("num_key_value_heads",
                 "attention.head_count_kv"),
                ("intermediate_size", "feed_forward_length"),
                ("max_position_embeddings", "context_length"),
                ("rope_theta", "rope.freq_base"),
                ("rms_norm_eps",
                 "attention.layer_norm_rms_epsilon"),
                ("sliding_window", "attention.sliding_window")):
            v = ms(suffix)
            if v is not None:
                raw_cfg[cfg_key] = v
        if key_len is not None:
            raw_cfg["head_dim"] = int(key_len)
        rope_dim = ms("rope.dimension_count")
        scaling_type = meta.get(f"{arch}.rope.scaling.type")
        if scaling_type not in (None, "none", "linear"):
            # infer_config yarn/llama3 refuse korbe
            raw_cfg["rope_scaling"] = {
                "type": scaling_type,
                "factor": meta.get(
                    f"{arch}.rope.scaling.factor", 1.0)}
        elif scaling_type == "linear":
            raw_cfg["rope_scaling"] = {
                "type": "linear",
                "factor": float(meta.get(
                    f"{arch}.rope.scaling.factor", 1.0))}
        raw_cfg["hidden_act"] = "silu"
        notes.append("hidden_act metadata te nai: llama/qwen "
                     "standard silu dhora")
        hf_tensors = {hf: self.store.tensors[gg]
                      for hf, gg in canon.items()}
        arch_hf, cfg, _canon, infer_notes = RH.infer_config(
            hf_tensors, raw_cfg)
        if rope_dim is not None and \
                int(rope_dim) != cfg["head_dim"]:
            if int(rope_dim) > cfg["head_dim"] or \
                    int(rope_dim) % 2:
                raise Refuse(f"rope.dimension_count {rope_dim} "
                             f"head_dim {cfg['head_dim']} er "
                             f"sathe mile na")
            cfg["partial_rotary_factor"] = \
                int(rope_dim) / cfg["head_dim"]
            notes.append(f"partial rotary dim {rope_dim}/"
                         f"{cfg['head_dim']}")
        self.arch, self.cfg = arch_hf, cfg
        self.notes = notes + infer_notes
        self.W = RH.LazyWeights(self.store, canon)
        # llama Q/K un-permute (bias shoho)
        if arch == "llama":
            for i in range(cfg["n_layer"]):
                for proj, heads in (
                        ("q_proj", cfg["n_head"]),
                        ("k_proj", cfg["n_kv_head"])):
                    for suffix in ("weight", "bias"):
                        hf = (f"layers.{i}.self_attn.{proj}."
                              f"{suffix}")
                        if hf in canon:
                            self.store.tensors[
                                canon[hf]].unpermute_heads = heads
        self._validate_tensors()
        # tokenizer label
        tokens = meta.get("tokenizer.ggml.tokens")
        self.labels = _GGUFLabels(
            tokens, f"{os.path.basename(self.path)} "
                    f"tokenizer.ggml.tokens") \
            if isinstance(tokens, list) and tokens else None
        if self.labels and len(tokens) != cfg["vocab"]:
            self.notes.append(
                f"tokenizer tokens {len(tokens)} != vocab "
                f"{cfg['vocab']} (padded vocab hote pare)")

    def generate(self, ids, n_new=16):
        """Greedy, KV-cache chara (prottek step full forward).
        EOS metadata thakle theme jay."""
        ids = [int(i) for i in ids]
        eos = self.store.meta.get("tokenizer.ggml.eos_token_id")
        out = []
        for _ in range(int(n_new)):
            logits = self.forward(ids, last_only=True)
            nxt = int(np.argmax(logits[-1]))
            out.append(nxt)
            ids.append(nxt)
            if eos is not None and nxt == int(eos):
                break
        return out

    def runtime_summary(self, ids=(1, 2, 3), tokenizer=None,
                        prompt_text=None):
        tok = tokenizer or self.labels
        if tokenizer is not None and prompt_text is not None:
            try:
                enc = tokenizer.encode(prompt_text)
            except Exception:
                enc = []
            if enc and all(0 <= i < self.cfg["vocab"]
                           for i in enc):
                ids = enc
            else:
                prompt_text = None
        rep = super().runtime_summary(
            ids, tokenizer=tok, prompt_text=prompt_text)
        rep["adapter"] = (f"gguf-{self.gguf_arch} "
                          f"(weight_runtime_gguf.py, dequant)")
        rep["gguf"] = {
            "architecture": self.gguf_arch,
            "name": self.store.meta.get("general.name"),
            "quantization_version": self.store.meta.get(
                "general.quantization_version"),
            "file_type": self.store.meta.get(
                "general.file_type"),
            "tensor_dtypes": sorted({
                t.dtype for t in self.store.tensors.values()}),
            "kv_cache": False,
        }
        rep["note"] = (
            "GGUF dequant-on-demand + HF llama math; parity "
            "diff 0 mane ek-i numpy forward (llama.cpp parity "
            "claim na); KV-cache nai, generate step e full "
            "forward; " + rep["note"])
        return rep


def runtime_summary(path, ids=(1, 2, 3), tokenizer=None,
                    prompt_text=None, ram_budget_bytes=None):
    """Refuse hole master-shape skipped dict, fake na."""
    rt = None
    try:
        rt = GGUFRuntime(path,
                         ram_budget_bytes=ram_budget_bytes)
        return rt.runtime_summary(ids, tokenizer=tokenizer,
                                  prompt_text=prompt_text)
    except Refuse as e:
        return {"skipped": True, "reason": str(e)}
    finally:
        if rt is not None:
            rt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ids", default="1,2,3")
    ap.add_argument("--generate", type=int, default=0)
    ap.add_argument("--ram-budget-mb", type=float)
    ap.add_argument("--json")
    a = ap.parse_args()
    WF.guard_report_paths([a.json], [a.ckpt])
    ids = [int(x) for x in a.ids.split(",") if x.strip()]
    budget = int(a.ram_budget_mb * (1 << 20)) \
        if a.ram_budget_mb else None
    try:
        with GGUFRuntime(a.ckpt,
                         ram_budget_bytes=budget) as rt:
            rep = rt.runtime_summary(ids)
            if a.generate:
                gen = rt.generate(ids, a.generate)
                rep["generate_ids"] = gen
                if rt.labels:
                    rep["generate_text"] = "".join(
                        rt.labels.token_label(i) for i in gen)
    except Refuse as e:
        rep = {"skipped": True, "reason": str(e)}
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:4000])
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False)
    return 0 if not rep.get("skipped") else 2


if __name__ == "__main__":
    raise SystemExit(main())
