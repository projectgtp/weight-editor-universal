#!/usr/bin/env python3
"""Universal HF safetensors transformer runtime adapter (numpy).

Task Q + T1 fix (2026-12-28): ager 100M params / seq512 hard
cap tule deya hoise. Ekhon:
- safetensors single/sharded **mmap lazy** load: __init__ e
  sudhu header/shape pore, tensor data chhoye na. Forward e
  layer onujayi tensor materialize hoy, LRU cache RAM budget
  er moddhe thake, budget er cheye boro matrix row/col chunk
  e stream hoy (purota RAM e othe na).
- RAM budget: ram_budget_bytes argument, na hole env
  WEIGHT_RUNTIME_RAM_BUDGET_MB, na hole MemAvailable er 25%
  (64MB..1GB clamp). Params cap nai (caller chaile
  max_params/max_seq diye nijer cap dite pare).
- Seq: attention query-chunk e, linear seq+weight chunk e,
  head vocab-chunk e; attn_weights capture boro hole rakha
  hoy na (head stats chunk thekei hisab hoy). Model er nijer
  ctx/wpe/position limit tokhono honest refuse.
- Architecture: llama/qwen/mistral dense, Mixtral/Qwen MoE
  (router semantics config theke nischit hole), GPT2, BERT
  encoder (+MLM head thakle logits, na hole hidden), Phi-1/2
  (parallel attn+MLP, partial RoPE, qk-LN), Phi-3 fused
  qkv/gate_up, GPT-NeoX (per-head interleaved QKV, rotary_pct,
  parallel/serial residual config onujayi), CLIP vision
  encoder (forward_pixels), multimodal file e text tower
  chole vision tower note shoho skip.
- Honest refuse: unknown naming/routing semantics (DeepSeek
  sigmoid/noaux, shared-expert unknown variant), missing/
  mismatch tensor, non-float dtype, rope yarn/llama3/longrope,
  config-shape mismatch. Fake forward na.
Tokenizer nai: input token id, output token id (master e
tokenizer thakle label). Text label banano hoy na.
"""
import argparse
import json
import math
import mmap
import os
import re
import sys
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_formats as WF  # noqa: E402

FLOAT_DTYPES = {"F32", "F16", "BF16", "F64"}
# Backward-compat naam: default cap ekhon nai (None).
MAX_PARAMS_DEFAULT = None
MAX_SEQ_DEFAULT = None
_ST_NP = {"F32": "<f4", "F16": "<f2", "BF16": "<u2",
          "F64": "<f8"}


class Refuse(Exception):
    """Architecture/config nischit na hole exact karon shoho."""


def _r(x, nd=6):
    return round(float(x), nd)


def default_ram_budget():
    env = os.environ.get("WEIGHT_RUNTIME_RAM_BUDGET_MB")
    if env:
        try:
            return max(1 << 20, int(float(env) * (1 << 20)))
        except ValueError:
            pass
    avail = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    if avail:
        return int(min(1 << 30, max(64 << 20, avail // 4)))
    return 256 << 20


# ---------------- lazy mmap tensor store ----------------

class LazyTensor:
    """Header-only tensor handle; data mmap theke chunk e pore."""
    __slots__ = ("store", "name", "shape", "dtype", "path",
                 "offset", "nbytes", "params")

    def __init__(self, store, meta, path):
        self.store = store
        self.name = meta["name"]
        self.shape = tuple(meta["shape"])
        self.dtype = meta["dtype"]
        self.path = path
        self.offset = int(meta["file_offset"])
        self.nbytes = int(meta["bytes"])
        self.params = int(meta["params"])

    @property
    def float32_bytes(self):
        return max(1, self.params) * 4

    def _view(self):
        mm = self.store._mmap(self.path)
        raw = mm[self.offset:self.offset + self.nbytes]
        arr = np.frombuffer(raw, dtype=np.dtype(
            _ST_NP[self.dtype]))
        return arr.reshape(self.shape) if self.shape \
            else arr.reshape(())

    @staticmethod
    def _decode(view, dtype):
        if dtype == "BF16":
            return (view.astype(np.uint32) << 16).view(
                np.float32)
        return view.astype(np.float32)

    def materialize(self):
        return self._decode(self._view(), self.dtype)

    def rows(self, idx):
        """Fancy row index (embedding): sudhu oi row copy hoy."""
        return self._decode(self._view()[idx], self.dtype)

    def row_slice(self, a, b):
        return self._decode(self._view()[a:b], self.dtype)

    def col_slice(self, a, b):
        return self._decode(self._view()[:, a:b], self.dtype)

    def __array__(self, dtype=None):
        arr = self.materialize()
        return arr.astype(dtype) if dtype else arr


class LazyStore:
    """Mmap + LRU cache, RAM budget er moddhe."""

    def __init__(self, path, ram_budget_bytes=None):
        self.path = path
        self.budget = int(ram_budget_bytes) \
            if ram_budget_bytes else default_ram_budget()
        fmt = WF.detect_format(path)
        if fmt not in ("safetensors", "safetensors-sharded"):
            raise Refuse(f"runtime adapter sudhu safetensors, "
                         f"pelam {fmt}: {path}")
        self.fmt = fmt
        info = WF.parse(path)
        self.info = info
        self.tensors = {}
        self.params = 0
        for t in info["tensors"]:
            if t["dtype"] not in FLOAT_DTYPES:
                raise Refuse(
                    f"tensor {t['name']} dtype {t['dtype']} "
                    f"float na (quantized/int runtime refuse, "
                    f"dequant age lagbe)")
            src = t.get("_shard_path") or path
            if fmt == "safetensors-sharded" and \
                    not t.get("_shard_path"):
                raise Refuse(f"shard missing bole tensor pora "
                             f"jay na: {t['name']} "
                             f"(shard {t.get('shard')})")
            self.tensors[t["name"]] = LazyTensor(self, t, src)
            self.params += t["params"]
        self._mmaps = {}
        self._files = {}
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self.stats = {"cache_hits": 0, "cache_misses": 0,
                      "evictions": 0, "oversize_bypass": 0,
                      "streamed_bytes": 0,
                      "peak_cache_bytes": 0,
                      "materialized_tensors": 0}

    def _mmap(self, path):
        if path not in self._mmaps:
            f = open(path, "rb")
            self._files[path] = f
            self._mmaps[path] = mmap.mmap(
                f.fileno(), 0, access=mmap.ACCESS_READ)
        return self._mmaps[path]

    def get(self, name):
        """Puro tensor float32; budget e atle LRU cache e thake,
        na atle cache chara return (caller chunk path nibe)."""
        if name in self._cache:
            self.stats["cache_hits"] += 1
            self._cache.move_to_end(name)
            return self._cache[name]
        self.stats["cache_misses"] += 1
        lt = self.tensors[name]
        arr = lt.materialize()
        self.stats["materialized_tensors"] += 1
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
                "mmap_files_open": len(self._mmaps),
                **self.stats}

    def close(self):
        for mm in self._mmaps.values():
            mm.close()
        for f in self._files.values():
            f.close()
        self._mmaps, self._files = {}, {}
        self._cache.clear()
        self._cache_bytes = 0


class LazyWeights:
    """Canonical naam -> LazyStore; W[name] materialize kore
    (choto tensor er jonno), shape_of data chhoye na."""

    def __init__(self, store, canon):
        self.store = store
        self.canon = dict(canon)          # canon -> original

    def __contains__(self, name):
        return name in self.canon

    def __getitem__(self, name):
        return self.store.get(self.canon[name])

    def get(self, name, default=None):
        return self[name] if name in self.canon else default

    def keys(self):
        return self.canon.keys()

    def shape_of(self, name):
        return self.store.tensors[self.canon[name]].shape

    def lazy(self, name):
        return self.store.tensors[self.canon[name]]


def open_store(path, max_params=None, ram_budget_bytes=None):
    store = LazyStore(path, ram_budget_bytes)
    if max_params is not None and store.params > max_params:
        store.close()
        raise Refuse(f"params {store.params:,} > caller cap "
                     f"{max_params:,}")
    return store


def load_tensors(path, max_params=None, ram_budget_bytes=None):
    """Backward-compat: {name: LazyTensor} (eager na, .shape
    ache, np.asarray korle materialize hoy)."""
    store = open_store(path, max_params, ram_budget_bytes)
    return store.tensors, store.fmt, store.params


# ---------------- config / naming ----------------

def _find_config(path, config_path=None):
    cands = []
    if config_path:
        cands.append(config_path)
    base = path if os.path.isdir(path) else os.path.dirname(
        os.path.abspath(path))
    cands.append(os.path.join(base, "config.json"))
    for c in cands:
        if c and os.path.isfile(c):
            with open(c) as f:
                return json.load(f), c
    if config_path:
        raise Refuse(f"config file nai: {config_path}")
    return {}, None


_MARKERS = ("layers.", "embed_tokens.", "h.", "wte.weight",
            "embeddings.word_embeddings.", "encoder.layer.",
            "embed_in.", "encoder.layers.",
            "embeddings.patch_embedding.")


def _strip_prefix(names):
    prefixes = ("model.language_model.model.",
                "language_model.model.", "model.language_model.",
                "language_model.", "model.model.",
                "model.transformer.", "model.vision_model.",
                "model.bert.", "model.gpt_neox.", "model.phi.",
                "transformer.", "vision_model.", "bert.",
                "gpt_neox.", "phi.", "model.", "")
    best = None
    for p in prefixes:
        if not p:
            continue
        hits = sum(1 for m in _MARKERS
                   if any(n.startswith(p + m) for n in names))
        if hits and (best is None or hits > best[0]):
            best = (hits, p)
    if best:
        p = best[1]
        return {n[len(p):] if n.startswith(p) else n: n
                for n in names}, p
    return {n: n for n in names}, ""


def _assume_head_dim(d, q_rows, kv_rows=None):
    for hd in (128, 96, 80, 64, 32, 16, 8):
        if q_rows % hd == 0 and d % hd == 0 and \
                (kv_rows is None or kv_rows % hd == 0):
            return hd
    raise Refuse(f"head_dim infer holo na d={d} q_rows={q_rows}; "
                 f"config.json ba head_dim override dao")


def infer_config(tensors, raw_cfg):
    """tensors: {name: LazyTensor/array} shape-only use.
    Return (arch, cfg, canon, notes). Unknown hole Refuse."""
    names = set(tensors)
    canon, prefix = _strip_prefix(names)
    notes = []
    if prefix:
        notes.append(f"prefix '{prefix}' khula hoise")
    cfgj = raw_cfg.get("text_config", raw_cfg) or {}
    if "text_config" in raw_cfg:
        notes.append("config.json text_config theke pora")
    vision_present = any(
        n.startswith(("vision_tower", "vision_model",
                      "multi_modal", "model.vision_model",
                      "model.vision_tower")) for n in names)
    if vision_present:
        notes.append("vision tower ache: text probe e vision "
                     "run hoy na (image input lagbe), text "
                     "tower alada chalano hocche")

    def cj(*keys, default=None):
        for k in keys:
            if cfgj.get(k) is not None:
                return cfgj[k]
        return default

    def has(cname):
        return cname in canon

    def shape(cname):
        if cname not in canon:
            raise Refuse(f"tensor missing: {cname} "
                         f"(architecture incomplete)")
        return tuple(tensors[canon[cname]].shape)

    def layer_ids(pat):
        return sorted({int(m.group(1)) for n in canon
                       for m in [re.match(pat, n)] if m})

    llama_layers = layer_ids(r"layers\.(\d+)\.")
    gpt2_layers = layer_ids(r"h\.(\d+)\.")
    bert_layers = layer_ids(r"encoder\.layer\.(\d+)\.")
    clip_layers = layer_ids(r"encoder\.layers\.(\d+)\.")

    arch = layers = None
    if bert_layers and has("embeddings.word_embeddings.weight"):
        arch, layers = "bert", bert_layers
    elif llama_layers and has("embed_in.weight"):
        arch, layers = "neox", llama_layers
    elif llama_layers and has("embed_tokens.weight"):
        if has("layers.0.self_attn.qkv_proj.weight"):
            arch = "phi3"
        elif has("layers.0.mlp.fc1.weight") or \
                has("layers.0.self_attn.dense.weight"):
            arch = "phi"
        else:
            arch = "llama"
        layers = llama_layers
    elif gpt2_layers and has("wte.weight"):
        arch, layers = "gpt2", gpt2_layers
    elif clip_layers and \
            has("embeddings.patch_embedding.weight"):
        arch, layers = "clip_vision", clip_layers
    else:
        sample = sorted(names)[:6]
        raise Refuse("architecture chena gelo na (llama/phi/"
                     "phi3 embed_tokens+layers.N, gpt2 wte+h.N, "
                     "bert embeddings+encoder.layer.N, neox "
                     "embed_in+layers.N, clip vision "
                     f"patch_embedding+encoder.layers.N lage); "
                     f"tensor sample {sample}")
    if layers != list(range(len(layers))):
        raise Refuse(f"layer index faka ache: {layers}")
    n_layer = len(layers)
    model_type = cfgj.get("model_type") or raw_cfg.get(
        "model_type")

    # ---- per-arch shape facts ----
    moe = None
    if arch == "bert":
        vocab, d = shape("embeddings.word_embeddings.weight")
        q_rows = kv_rows = shape(
            "encoder.layer.0.attention.self.query.weight")[0]
        inter = shape(
            "encoder.layer.0.intermediate.dense.weight")[0]
    elif arch == "neox":
        vocab, d = shape("embed_in.weight")
        q_rows = kv_rows = d
        inter = shape("layers.0.mlp.dense_h_to_4h.weight")[0]
    elif arch == "clip_vision":
        d = shape("embeddings.patch_embedding.weight")[0]
        vocab = 0
        q_rows = kv_rows = shape(
            "encoder.layers.0.self_attn.q_proj.weight")[0]
        inter = shape("encoder.layers.0.mlp.fc1.weight")[0]
    elif arch == "phi":
        vocab, d = shape("embed_tokens.weight")
        q_rows = shape("layers.0.self_attn.q_proj.weight")[0]
        kv_rows = shape("layers.0.self_attn.k_proj.weight")[0]
        inter = shape("layers.0.mlp.fc1.weight")[0]
    elif arch == "phi3":
        vocab, d = shape("embed_tokens.weight")
        qkv_rows = shape(
            "layers.0.self_attn.qkv_proj.weight")[0]
        inter = shape("layers.0.mlp.gate_up_proj.weight")[0] // 2
        q_rows = kv_rows = None     # config theke lagbe GQA te
    elif arch == "llama":
        vocab, d = shape("embed_tokens.weight")
        q_rows = shape("layers.0.self_attn.q_proj.weight")[0]
        kv_rows = shape("layers.0.self_attn.k_proj.weight")[0]
        if has("layers.0.block_sparse_moe.gate.weight"):
            moe = {"kind": "mixtral",
                   "gate": "block_sparse_moe.gate.weight",
                   "expert_fmt": "block_sparse_moe.experts.{e}."
                                 "{w}.weight",
                   "w_names": ("w1", "w3", "w2")}
            inter = shape("layers.0.block_sparse_moe.experts.0"
                          ".w1.weight")[0]
        elif has("layers.0.mlp.experts.0.gate_proj.weight"):
            moe = {"kind": "qwen",
                   "gate": "mlp.gate.weight",
                   "expert_fmt": "mlp.experts.{e}.{w}_proj"
                                 ".weight",
                   "w_names": ("gate", "up", "down")}
            inter = shape(
                "layers.0.mlp.experts.0.gate_proj.weight")[0]
        elif any(".experts." in n or "shared_expert" in n
                 for n in names):
            raise Refuse("MoE expert naming chena na (mixtral "
                         "block_sparse_moe / qwen mlp.experts "
                         "matro nischit); routing guess na")
        else:
            inter = shape("layers.0.mlp.gate_proj.weight")[0]
    else:  # gpt2
        vocab, d = shape("wte.weight")
        q_rows = kv_rows = d
        inter = shape("h.0.mlp.c_fc.weight")[1]

    cfg = {"arch": arch, "model_type": model_type,
           "d_model": int(d), "n_layer": n_layer,
           "vocab": int(vocab), "mlp": int(inter),
           "ctx": int(cj("max_position_embeddings",
                         "n_positions", default=0) or 0),
           "tie_word_embeddings": bool(cj(
               "tie_word_embeddings", default=False)),
           "moe": moe, "vision_present": vision_present,
           "output_kind": "logits"}
    for key, val, ckeys in (
            ("d_model", d, ("hidden_size", "n_embd")),
            ("n_layer", n_layer,
             ("num_hidden_layers", "n_layer")),
            ("vocab", vocab, ("vocab_size",)),
            ("mlp", inter, ("intermediate_size", "n_inner"))):
        if arch == "clip_vision" and key in ("vocab",):
            continue
        cv = cj(*ckeys)
        if cv is not None and int(cv) != int(val):
            raise Refuse(f"config {ckeys[0]}={cv} kintu tensor "
                         f"shape {key}={val} -- mismatch refuse")

    # ---- heads ----
    n_head = cj("num_attention_heads", "n_head")
    head_dim = cj("head_dim")
    if arch == "phi3":
        if n_head is None or cj("num_key_value_heads") is None:
            if qkv_rows != 3 * d:
                raise Refuse(
                    f"phi3 fused qkv rows {qkv_rows} != 3*d; "
                    f"GQA split config chara nischit na "
                    f"(num_attention_heads + "
                    f"num_key_value_heads lagbe)")
            notes.append("phi3 config nai: qkv=3d bole MHA "
                         "assume")
            if head_dim is None and n_head is None:
                head_dim = _assume_head_dim(d, d)
                notes.append(f"head_dim={head_dim} assume")
            n_kv = n_head or (d // int(head_dim))
            q_rows = kv_rows = d
        else:
            n_kv = int(cj("num_key_value_heads"))
            if head_dim is None:
                head_dim = d // int(n_head)
            q_rows = int(n_head) * int(head_dim)
            kv_rows = n_kv * int(head_dim)
            if q_rows + 2 * kv_rows != qkv_rows:
                raise Refuse(f"phi3 qkv rows {qkv_rows} != "
                             f"q+2kv {q_rows + 2 * kv_rows}")
    if n_head is None and head_dim is None:
        head_dim = _assume_head_dim(d, q_rows, kv_rows)
        notes.append(f"config e head nai: head_dim={head_dim} "
                     f"assume (shape theke), override sombhob")
    if n_head is None:
        if q_rows % int(head_dim):
            raise Refuse("q_rows head_dim diye bhag jay na")
        n_head = q_rows // int(head_dim)
    if head_dim is None:
        if q_rows % int(n_head):
            raise Refuse("q_rows n_head diye bhag jay na")
        head_dim = q_rows // int(n_head)
    n_head, head_dim = int(n_head), int(head_dim)
    if n_head * head_dim != q_rows:
        raise Refuse(f"n_head*head_dim={n_head*head_dim} != "
                     f"q_rows={q_rows}")
    if kv_rows % head_dim:
        raise Refuse("kv_rows head_dim diye bhag jay na")
    n_kv = kv_rows // head_dim
    cv_kv = cj("num_key_value_heads")
    if cv_kv is not None and int(cv_kv) != n_kv:
        raise Refuse(f"config num_key_value_heads={cv_kv} "
                     f"kintu k shape theke {n_kv}")
    if n_head % n_kv:
        raise Refuse(f"GQA group bhag jay na heads={n_head} "
                     f"kv={n_kv}")
    cfg.update({"n_head": n_head, "n_kv_head": n_kv,
                "head_dim": head_dim})

    # ---- arch-specific ----
    rope_scaling = cfgj.get("rope_scaling") or {}
    rtype = rope_scaling.get("type") or rope_scaling.get(
        "rope_type")
    if arch in ("llama", "phi", "phi3"):
        if rtype not in (None, "default", "linear"):
            raise Refuse(f"rope_scaling type {rtype} supported "
                         f"na (yarn/llama3/longrope refuse: "
                         f"factor table chara exact na)")
        cfg.update({
            "rope_theta": float(cj("rope_theta",
                                   default=10000.0)),
            "rope_factor": float(rope_scaling.get(
                "factor", 1.0)) if rtype == "linear" else 1.0,
            "sliding_window": cj("sliding_window")})
    if arch == "llama":
        cfg.update({
            "norm": "rms",
            "norm_eps": float(cj("rms_norm_eps", default=1e-6)),
            "partial_rotary_factor": float(cj(
                "partial_rotary_factor", default=1.0)),
            "hidden_act": cj("hidden_act", default="silu"),
            "attention_bias": has(
                "layers.0.self_attn.q_proj.bias"),
            "q_norm": has("layers.0.self_attn.q_norm.weight")})
        if cfg["hidden_act"] not in ("silu", "gelu",
                                     "gelu_pytorch_tanh"):
            raise Refuse(f"hidden_act {cfg['hidden_act']} "
                         f"supported na")
        if moe:
            n_exp = len({int(m.group(1)) for n in canon
                         for m in [re.match(
                             r"layers\.0\.(?:block_sparse_moe|"
                             r"mlp)\.experts\.(\d+)\.", n)]
                         if m})
            top_k = cj("num_experts_per_tok", "top_k",
                       "num_experts_per_token")
            if top_k is None:
                raise Refuse("MoE top_k config e nai "
                             "(num_experts_per_tok lagbe); "
                             "router guess na")
            mt = (model_type or "").lower()
            if moe["kind"] == "mixtral" and \
                    mt not in ("mixtral", ""):
                raise Refuse(f"mixtral naming kintu model_type "
                             f"{model_type}: routing semantics "
                             f"nischit na")
            if moe["kind"] == "qwen" and mt not in (
                    "qwen2_moe", "qwen3_moe", "qwen3_5_moe"):
                raise Refuse(
                    f"qwen-style experts kintu model_type "
                    f"{model_type!r}: router scoring (softmax/"
                    f"sigmoid, norm_topk_prob) nischit na bole "
                    f"refuse; config e model_type thakle cholbe")
            moe.update({
                "num_experts": n_exp, "top_k": int(top_k),
                "norm_topk_prob": True if moe["kind"] ==
                "mixtral" else bool(cj("norm_topk_prob",
                                       default=False)),
                "shared_expert": has(
                    "layers.0.mlp.shared_expert.gate_proj"
                    ".weight"),
                "shared_gate": has(
                    "layers.0.mlp.shared_expert_gate.weight")})
            if not (1 <= moe["top_k"] <= n_exp):
                raise Refuse("MoE top_k range er baire")
            notes.append(f"MoE {moe['kind']}: {n_exp} expert, "
                         f"top{moe['top_k']}, softmax router, "
                         f"norm_topk={moe['norm_topk_prob']}")
    elif arch == "phi":
        cfg.update({
            "norm": "layernorm",
            "norm_eps": float(cj("layer_norm_eps",
                                 default=1e-5)),
            "partial_rotary_factor": float(cj(
                "partial_rotary_factor", default=0.5)),
            "hidden_act": cj("hidden_act", default="gelu_new"),
            "qk_layernorm": has(
                "layers.0.self_attn.q_layernorm.weight")})
        if cfg["hidden_act"] not in ("gelu_new", "gelu",
                                     "relu", "silu"):
            raise Refuse(f"hidden_act {cfg['hidden_act']} "
                         f"supported na")
    elif arch == "phi3":
        cfg.update({
            "norm": "rms",
            "norm_eps": float(cj("rms_norm_eps", default=1e-5)),
            "partial_rotary_factor": float(cj(
                "partial_rotary_factor", default=1.0)),
            "hidden_act": cj("hidden_act", default="silu"),
            "q_norm": False})
        if cfg["hidden_act"] not in ("silu", "gelu"):
            raise Refuse(f"hidden_act {cfg['hidden_act']} "
                         f"supported na")
    elif arch == "neox":
        cfg.update({
            "norm": "layernorm",
            "norm_eps": float(cj("layer_norm_eps",
                                 default=1e-5)),
            "hidden_act": cj("hidden_act", default="gelu"),
            "rotary_pct": float(cj("rotary_pct",
                                   default=0.25)),
            "rope_theta": float(cj("rotary_emb_base",
                                   default=10000.0)),
            "use_parallel_residual": bool(cj(
                "use_parallel_residual", default=True))})
        if not cfgj:
            notes.append("neox config nai: HF default "
                         "rotary_pct=0.25, parallel residual "
                         "assume")
        if cfg["hidden_act"] not in ("gelu", "gelu_new",
                                     "relu", "silu"):
            raise Refuse(f"hidden_act {cfg['hidden_act']} "
                         f"supported na")
    elif arch == "bert":
        cfg.update({
            "norm": "layernorm",
            "norm_eps": float(cj("layer_norm_eps",
                                 default=1e-12)),
            "hidden_act": cj("hidden_act", default="gelu"),
            "type_vocab": int(cj("type_vocab_size",
                                 default=2)),
            "mlm_head": has("cls.predictions.decoder.weight")
            or has("cls.predictions.bias"),
            "pooler": has("pooler.dense.weight")})
        if cfg["hidden_act"] not in ("gelu", "gelu_new",
                                     "relu", "silu", "tanh"):
            raise Refuse(f"hidden_act {cfg['hidden_act']} "
                         f"supported na")
        if not cfg["mlm_head"]:
            cfg["output_kind"] = "hidden"
            notes.append("BERT MLM head nai: forward hidden "
                         "state dey, logit lens hobe na")
    elif arch == "clip_vision":
        patch = shape("embeddings.patch_embedding.weight")
        cfg.update({
            "norm": "layernorm",
            "norm_eps": float(cj("layer_norm_eps",
                                 default=1e-5)),
            "hidden_act": cj("hidden_act",
                             default="quick_gelu"),
            "patch": int(patch[2]), "in_channels": int(patch[1]),
            "output_kind": "vision_pooled"})
        if cfg["hidden_act"] not in ("quick_gelu", "gelu",
                                     "gelu_new", "relu"):
            raise Refuse(f"hidden_act {cfg['hidden_act']} "
                         f"supported na")
    else:  # gpt2
        cfg.update({
            "norm": "layernorm",
            "norm_eps": float(cj("layer_norm_epsilon",
                                 default=1e-5)),
            "hidden_act": cj("activation_function",
                             default="gelu_new"),
            "scale_attn_weights": bool(cj(
                "scale_attn_weights", default=True))})
        if cfg["hidden_act"] not in ("gelu_new", "gelu",
                                     "relu", "gelu_fast"):
            raise Refuse(f"activation_function "
                         f"{cfg['hidden_act']} supported na")
    if arch in ("llama", "phi", "phi3") and not (
            0 < cfg["partial_rotary_factor"] <= 1):
        raise Refuse("partial_rotary_factor range er baire")
    cfg["lm_head_tied"] = not (
        has("lm_head.weight") or "lm_head.weight" in names
        or has("embed_out.weight"))
    if cfg["lm_head_tied"] and arch in ("llama", "phi",
                                        "phi3", "gpt2"):
        notes.append("lm_head nai: tied embedding diye logits")
    return arch, cfg, canon, notes


# ---------------- math helpers ----------------

def rms_norm(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1,
                               keepdims=True) + eps) * w


def layer_norm(x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    out = (x - mu) / np.sqrt(var + eps) * w
    return out + b if b is not None else out


def silu(x):
    return x / (1.0 + np.exp(-x))


def gelu(x, kind):
    if kind in ("gelu_new", "gelu_pytorch_tanh", "gelu_fast"):
        return 0.5 * x * (1.0 + np.tanh(
            math.sqrt(2.0 / math.pi) *
            (x + 0.044715 * x ** 3)))
    if kind == "quick_gelu":
        return x / (1.0 + np.exp(-1.702 * x))
    erf = np.vectorize(math.erf)
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def act_fn(x, kind):
    if kind == "silu":
        return silu(x)
    if kind == "relu":
        return np.maximum(x, 0)
    if kind == "tanh":
        return np.tanh(x)
    return gelu(x, kind)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def apply_rope(x, theta, factor=1.0, partial=1.0,
               rotary_dim=None):
    """x: (heads, seq, head_dim) HF rotate_half convention.
    rotary_dim dile partial er bodle exact dim (NeoX)."""
    hd = x.shape[-1]
    rot = int(rotary_dim) if rotary_dim is not None \
        else int(hd * partial)
    rot -= rot % 2
    if rot == 0:
        return x
    seq = x.shape[1]
    pos = np.arange(seq, dtype=np.float64) / factor
    inv = 1.0 / (theta ** (np.arange(0, rot, 2,
                                     dtype=np.float64) / rot))
    ang = np.outer(pos, inv)
    cos = np.concatenate([np.cos(ang)] * 2, axis=-1)
    sin = np.concatenate([np.sin(ang)] * 2, axis=-1)
    xr, xp = x[..., :rot], x[..., rot:]
    half = rot // 2
    rotated = np.concatenate([-xr[..., half:], xr[..., :half]],
                             axis=-1)
    out = xr * cos[None] + rotated * sin[None]
    return np.concatenate([out, xp], axis=-1) \
        if xp.shape[-1] else out


# ---------------- runtime ----------------

class HFRuntime:
    def __init__(self, path, config_path=None, max_params=None,
                 max_seq=None, ram_budget_bytes=None):
        self.path = path
        self.max_seq = max_seq
        self.store = open_store(path, max_params,
                                ram_budget_bytes)
        self.fmt = self.store.fmt
        self.params = self.store.params
        self.budget = self.store.budget
        try:
            raw_cfg, self.config_path = _find_config(
                path, config_path)
            # vision config nested hole text_config agei neya;
            # clip-only hole vision_config
            if "vision_config" in raw_cfg and \
                    "text_config" not in raw_cfg and \
                    not any("embed_tokens" in n
                            for n in self.store.tensors):
                raw_cfg = dict(raw_cfg["vision_config"])
            arch, cfg, canon, notes = infer_config(
                self.store.tensors, raw_cfg)
        except Exception:
            self.store.close()
            raise
        self.arch, self.cfg, self.notes = arch, cfg, notes
        self.W = LazyWeights(self.store, canon)
        if "lm_head.weight" in self.store.tensors and \
                "lm_head.weight" not in self.W:
            self.W.canon["lm_head.weight"] = "lm_head.weight"
        if "lm_head.bias" in self.store.tensors and \
                "lm_head.bias" not in self.W:
            self.W.canon["lm_head.bias"] = "lm_head.bias"
        self._validate_tensors()

    def close(self):
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _need(self, name, shape=None):
        if name not in self.W:
            raise Refuse(f"tensor missing: {name}")
        sh = self.W.shape_of(name)
        if shape is not None and sh != tuple(shape):
            raise Refuse(f"tensor {name} shape {sh} != {shape}")
        return sh

    def _validate_tensors(self):
        c, d = self.cfg, self.cfg["d_model"]
        hd, nh, nkv = c["head_dim"], c["n_head"], c["n_kv_head"]
        L = c["n_layer"]
        if self.arch in ("llama", "phi", "phi3"):
            self._need("embed_tokens.weight", (c["vocab"], d))
            if self.arch == "phi":
                self._need("final_layernorm.weight", (d,))
                self._need("final_layernorm.bias", (d,))
            else:
                self._need("norm.weight", (d,))
            for i in range(L):
                p = f"layers.{i}."
                self._need(p + "input_layernorm.weight", (d,))
                if self.arch == "phi":
                    self._need(p + "input_layernorm.bias", (d,))
                    self._need(p + "self_attn.q_proj.weight",
                               (nh * hd, d))
                    self._need(p + "self_attn.k_proj.weight",
                               (nkv * hd, d))
                    self._need(p + "self_attn.v_proj.weight",
                               (nkv * hd, d))
                    self._need(p + "self_attn.dense.weight",
                               (d, nh * hd))
                    self._need(p + "mlp.fc1.weight",
                               (c["mlp"], d))
                    self._need(p + "mlp.fc2.weight",
                               (d, c["mlp"]))
                    if c["qk_layernorm"]:
                        self._need(p + "self_attn.q_layernorm"
                                   ".weight", (hd,))
                        self._need(p + "self_attn.k_layernorm"
                                   ".weight", (hd,))
                    continue
                self._need(p + "post_attention_layernorm.weight",
                           (d,))
                if self.arch == "phi3":
                    self._need(p + "self_attn.qkv_proj.weight",
                               (nh * hd + 2 * nkv * hd, d))
                    self._need(p + "mlp.gate_up_proj.weight",
                               (2 * c["mlp"], d))
                    self._need(p + "mlp.down_proj.weight",
                               (d, c["mlp"]))
                else:
                    self._need(p + "self_attn.q_proj.weight",
                               (nh * hd, d))
                    self._need(p + "self_attn.k_proj.weight",
                               (nkv * hd, d))
                    self._need(p + "self_attn.v_proj.weight",
                               (nkv * hd, d))
                    if c["moe"]:
                        moe = c["moe"]
                        self._need(p + moe["gate"],
                                   (moe["num_experts"], d))
                        g, u, dn = moe["w_names"]
                        for e in range(moe["num_experts"]):
                            ep = p + moe["expert_fmt"].format(
                                e=e, w="{w}")
                            self._need(ep.format(w=g),
                                       (c["mlp"], d))
                            self._need(ep.format(w=u),
                                       (c["mlp"], d))
                            self._need(ep.format(w=dn),
                                       (d, c["mlp"]))
                        if moe["shared_expert"]:
                            for nm, sh in (
                                    ("gate_proj", (c["mlp"], d)),
                                    ("up_proj", (c["mlp"], d)),
                                    ("down_proj", (d, c["mlp"]))):
                                self._need(
                                    p + "mlp.shared_expert."
                                    + nm + ".weight", sh)
                    else:
                        self._need(p + "mlp.gate_proj.weight",
                                   (c["mlp"], d))
                        self._need(p + "mlp.up_proj.weight",
                                   (c["mlp"], d))
                        self._need(p + "mlp.down_proj.weight",
                                   (d, c["mlp"]))
                    if c.get("q_norm"):
                        self._need(p + "self_attn.q_norm.weight",
                                   (hd,))
                        self._need(p + "self_attn.k_norm.weight",
                                   (hd,))
                self._need(p + "self_attn.o_proj.weight",
                           (d, nh * hd))
        elif self.arch == "neox":
            self._need("embed_in.weight", (c["vocab"], d))
            self._need("final_layer_norm.weight", (d,))
            self._need("final_layer_norm.bias", (d,))
            self._need("embed_out.weight", (c["vocab"], d))
            for i in range(L):
                p = f"layers.{i}."
                for nm, sh in (
                        ("input_layernorm.weight", (d,)),
                        ("input_layernorm.bias", (d,)),
                        ("post_attention_layernorm.weight",
                         (d,)),
                        ("post_attention_layernorm.bias", (d,)),
                        ("attention.query_key_value.weight",
                         (3 * d, d)),
                        ("attention.dense.weight", (d, d)),
                        ("mlp.dense_h_to_4h.weight",
                         (c["mlp"], d)),
                        ("mlp.dense_4h_to_h.weight",
                         (d, c["mlp"]))):
                    self._need(p + nm, sh)
        elif self.arch == "bert":
            self._need("embeddings.word_embeddings.weight",
                       (c["vocab"], d))
            self._need("embeddings.position_embeddings.weight")
            self._need("embeddings.token_type_embeddings"
                       ".weight")
            self._need("embeddings.LayerNorm.weight", (d,))
            self._need("embeddings.LayerNorm.bias", (d,))
            for i in range(L):
                p = f"encoder.layer.{i}."
                for nm, sh in (
                        ("attention.self.query.weight",
                         (nh * hd, d)),
                        ("attention.self.key.weight",
                         (nh * hd, d)),
                        ("attention.self.value.weight",
                         (nh * hd, d)),
                        ("attention.output.dense.weight",
                         (d, nh * hd)),
                        ("attention.output.LayerNorm.weight",
                         (d,)),
                        ("attention.output.LayerNorm.bias",
                         (d,)),
                        ("intermediate.dense.weight",
                         (c["mlp"], d)),
                        ("output.dense.weight", (d, c["mlp"])),
                        ("output.LayerNorm.weight", (d,)),
                        ("output.LayerNorm.bias", (d,))):
                    self._need(p + nm, sh)
            if c["mlm_head"]:
                self._need("cls.predictions.transform.dense"
                           ".weight", (d, d))
                self._need("cls.predictions.transform.LayerNorm"
                           ".weight", (d,))
                self._need("cls.predictions.transform.LayerNorm"
                           ".bias", (d,))
        elif self.arch == "clip_vision":
            self._need("embeddings.patch_embedding.weight")
            self._need("embeddings.class_embedding", (d,))
            self._need("embeddings.position_embedding.weight")
            if "pre_layrnorm.weight" in self.W:
                self._need("pre_layrnorm.weight", (d,))
                self._need("pre_layrnorm.bias", (d,))
            for i in range(L):
                p = f"encoder.layers.{i}."
                for nm, sh in (
                        ("layer_norm1.weight", (d,)),
                        ("layer_norm1.bias", (d,)),
                        ("self_attn.q_proj.weight", (nh * hd, d)),
                        ("self_attn.k_proj.weight", (nh * hd, d)),
                        ("self_attn.v_proj.weight", (nh * hd, d)),
                        ("self_attn.out_proj.weight",
                         (d, nh * hd)),
                        ("layer_norm2.weight", (d,)),
                        ("layer_norm2.bias", (d,)),
                        ("mlp.fc1.weight", (c["mlp"], d)),
                        ("mlp.fc2.weight", (d, c["mlp"]))):
                    self._need(p + nm, sh)
            if "post_layernorm.weight" in self.W:
                self._need("post_layernorm.weight", (d,))
                self._need("post_layernorm.bias", (d,))
        else:  # gpt2
            self._need("wte.weight", (c["vocab"], d))
            self._need("wpe.weight")
            if self.W.shape_of("wpe.weight")[1] != d:
                raise Refuse("wpe dim mismatch")
            self._need("ln_f.weight", (d,))
            self._need("ln_f.bias", (d,))
            for i in range(L):
                p = f"h.{i}."
                for nm, sh in (
                        ("ln_1.weight", (d,)), ("ln_1.bias", (d,)),
                        ("attn.c_attn.weight", (d, 3 * d)),
                        ("attn.c_attn.bias", (3 * d,)),
                        ("attn.c_proj.weight", (d, d)),
                        ("attn.c_proj.bias", (d,)),
                        ("ln_2.weight", (d,)), ("ln_2.bias", (d,)),
                        ("mlp.c_fc.weight", (d, c["mlp"])),
                        ("mlp.c_fc.bias", (c["mlp"],)),
                        ("mlp.c_proj.weight", (c["mlp"], d)),
                        ("mlp.c_proj.bias", (d,))):
                    self._need(p + nm, sh)
        if not c["lm_head_tied"] and self.arch in (
                "llama", "phi", "phi3", "gpt2"):
            self._need("lm_head.weight", (c["vocab"], d))

    # ---- chunked linear: boro matrix stream, seq chunk ----
    def _linear(self, x, name, bias_name=None, layout="out_in"):
        """x (seq,in) @ W.T (out_in) ba x @ W (in_out).
        Weight chunk + seq chunk RAM budget onujayi."""
        lt = self.W.lazy(name)
        if layout == "out_in":
            out_dim, in_dim = lt.shape
        else:
            in_dim, out_dim = lt.shape
        if x.shape[-1] != in_dim:
            raise Refuse(f"linear {name} in {in_dim} != "
                         f"x {x.shape[-1]}")
        bias = self.W.get(bias_name) if bias_name else None
        seq = x.shape[0]
        # chunk hisab: weight slice f32 + output slice budget e
        per_out = max(1, (in_dim + seq) * 4)
        out_chunk = max(1, min(out_dim,
                               self.budget // 2 // per_out))
        per_seq = max(1, (in_dim + out_dim) * 4)
        seq_chunk = max(1, min(seq,
                               self.budget // 2 // per_seq)) \
            if seq else 1
        result = np.empty((seq, out_dim), dtype=np.float32)
        for a in range(0, out_dim, out_chunk):
            b = min(out_dim, a + out_chunk)
            if lt.float32_bytes <= self.budget // 2:
                w = self.W[name]
                w = w[a:b] if layout == "out_in" else w[:, a:b]
            else:
                w = lt.row_slice(a, b) if layout == "out_in" \
                    else lt.col_slice(a, b)
                self.store.stats["streamed_bytes"] += w.nbytes
            for s in range(0, seq, seq_chunk):
                e = min(seq, s + seq_chunk)
                result[s:e, a:b] = x[s:e] @ w.T \
                    if layout == "out_in" else x[s:e] @ w
            del w
        if bias is not None:
            result += bias
        return result

    def _embed_rows(self, name, ids):
        return self.W.lazy(name).rows(np.asarray(ids))

    def _attention(self, q, k, v, causal=True, sliding=None,
                   key_mask=None, want_weights=False):
        """q/k/v (heads,seq,hd). Query-chunk e scores; puro
        seq^2 ekbare na. Return ctx, stats, weights|None."""
        nh, seq, hd = q.shape
        scale = 1.0 / math.sqrt(hd)
        if self.arch == "gpt2" and \
                not self.cfg["scale_attn_weights"]:
            scale = 1.0
        ctx = np.empty((seq, nh * hd), dtype=np.float32)
        weights = None
        if want_weights and nh * seq * seq * 4 <= \
                min(64 << 20, self.budget // 4):
            weights = np.empty((nh, seq, seq), dtype=np.float32)
        per_row = max(1, nh * seq * 8)   # f64 scores+softmax
        q_chunk = max(1, min(seq, self.budget // 2 // per_row))
        prev_sum = np.zeros(nh)
        first_sum = np.zeros(nh)
        for a in range(0, seq, q_chunk):
            b = min(seq, a + q_chunk)
            scores = (q[:, a:b] @ k.transpose(0, 2, 1)) * scale
            rows = np.arange(a, b)[:, None]
            cols = np.arange(seq)[None, :]
            mask = np.zeros((b - a, seq), bool)
            if causal:
                mask |= cols > rows
            if sliding:
                mask |= cols <= rows - int(sliding)
            if key_mask is not None:
                mask |= ~np.asarray(key_mask, bool)[None, :]
            if mask.any():
                scores = np.where(mask[None], -1e30, scores)
            attn = softmax(scores.astype(np.float64), -1)
            del scores
            if weights is not None:
                weights[:, a:b] = attn.astype(np.float32)
            first_sum += attn[:, :, 0].sum(axis=1)
            for t in range(max(a, 1), b):
                prev_sum += attn[:, t - a, t - 1]
            ctx[a:b] = (attn.astype(np.float32) @ v) \
                .transpose(1, 0, 2).reshape(b - a, nh * hd)
            del attn
        stats = [{"head": h,
                  "to_prev_mean": _r(prev_sum[h] / (seq - 1))
                  if seq > 1 else 0.0,
                  "to_first_mean": _r(first_sum[h] / seq)}
                 for h in range(nh)]
        return ctx, stats, weights

    def _split_qkv(self, q, k, v, seq):
        c = self.cfg
        nh, nkv, hd = c["n_head"], c["n_kv_head"], c["head_dim"]
        q = q.reshape(seq, nh, hd).transpose(1, 0, 2)
        k = k.reshape(seq, nkv, hd).transpose(1, 0, 2)
        v = v.reshape(seq, nkv, hd).transpose(1, 0, 2)
        if nkv != nh:
            rep = nh // nkv
            k = np.repeat(k, rep, axis=0)
            v = np.repeat(v, rep, axis=0)
        return q, k, v


    def _moe_mlp(self, h, p):
        """Mixtral/Qwen softmax topk; sudhu routed expert chole
        (lazy load o tai: na-chaoa expert mmap thekei pore na)."""
        moe = self.cfg["moe"]
        logits = self._linear(h, p + moe["gate"])
        probs = softmax(logits.astype(np.float64), -1)
        top_k = moe["top_k"]
        order = np.argsort(-probs, axis=-1,
                           kind="stable")[:, :top_k]
        weights = np.take_along_axis(probs, order, axis=1)
        if moe["norm_topk_prob"]:
            weights = weights / weights.sum(-1, keepdims=True)
        out = np.zeros_like(h)
        g, u, dn = moe["w_names"]
        for e in range(moe["num_experts"]):
            tok, slot = np.where(order == e)
            if len(tok) == 0:
                continue
            ep = p + moe["expert_fmt"].format(e=e, w="{w}")
            x = h[tok]
            gate = self._linear(x, ep.format(w=g))
            up = self._linear(x, ep.format(w=u))
            hidden = act_fn(gate, self.cfg["hidden_act"]) * up
            y = self._linear(hidden, ep.format(w=dn))
            out[tok] += (weights[tok, slot][:, None]
                         .astype(np.float32) * y)
        if moe["shared_expert"]:
            sp = p + "mlp.shared_expert."
            gate = self._linear(h, sp + "gate_proj.weight")
            up = self._linear(h, sp + "up_proj.weight")
            hidden = act_fn(gate, self.cfg["hidden_act"]) * up
            y = self._linear(hidden, sp + "down_proj.weight")
            if moe["shared_gate"]:
                sg = self._linear(
                    h, p + "mlp.shared_expert_gate.weight")
                y = y * (1.0 / (1.0 + np.exp(-sg)))
            out = out + y
        return out, logits

    def _layer(self, i, x, cap, key_mask=None):
        c, W = self.cfg, self.W
        seq = x.shape[0]
        resid_in = x
        gate_pre = hidden = None
        if self.arch in ("llama", "phi3"):
            p = f"layers.{i}."
            h = rms_norm(x, W[p + "input_layernorm.weight"],
                         c["norm_eps"])
            if self.arch == "phi3":
                qkv = self._linear(
                    h, p + "self_attn.qkv_proj.weight")
                qs = c["n_head"] * c["head_dim"]
                ks = c["n_kv_head"] * c["head_dim"]
                q, k, v = qkv[:, :qs], qkv[:, qs:qs + ks], \
                    qkv[:, qs + ks:]
            else:
                q = self._linear(h, p + "self_attn.q_proj.weight",
                                 p + "self_attn.q_proj.bias")
                k = self._linear(h, p + "self_attn.k_proj.weight",
                                 p + "self_attn.k_proj.bias")
                v = self._linear(h, p + "self_attn.v_proj.weight",
                                 p + "self_attn.v_proj.bias")
            q, k, v = self._split_qkv(q, k, v, seq)
            if c.get("q_norm"):
                q = rms_norm(q, W[p + "self_attn.q_norm.weight"],
                             c["norm_eps"])
                k = rms_norm(k, W[p + "self_attn.k_norm.weight"],
                             c["norm_eps"])
            q = apply_rope(q, c["rope_theta"], c["rope_factor"],
                           c["partial_rotary_factor"])
            k = apply_rope(k, c["rope_theta"], c["rope_factor"],
                           c["partial_rotary_factor"])
            ctx, astats, aw = self._attention(
                q, k, v, causal=True,
                sliding=c.get("sliding_window"),
                key_mask=key_mask,
                want_weights=cap is not None)
            attn_write = self._linear(
                ctx, p + "self_attn.o_proj.weight",
                p + "self_attn.o_proj.bias")
            x = x + attn_write
            resid_mid = x
            h = rms_norm(x, W[p + "post_attention_layernorm"
                              ".weight"], c["norm_eps"])
            if self.arch == "phi3":
                gu = self._linear(h, p + "mlp.gate_up_proj"
                                  ".weight")
                gate_pre, up = gu[:, :c["mlp"]], gu[:, c["mlp"]:]
                hidden = act_fn(gate_pre, c["hidden_act"]) * up
                mlp_write = self._linear(
                    hidden, p + "mlp.down_proj.weight")
            elif c["moe"]:
                mlp_write, gate_pre = self._moe_mlp(h, p)
            else:
                gate_pre = self._linear(
                    h, p + "mlp.gate_proj.weight",
                    p + "mlp.gate_proj.bias")
                up = self._linear(h, p + "mlp.up_proj.weight",
                                  p + "mlp.up_proj.bias")
                hidden = act_fn(gate_pre, c["hidden_act"]) * up
                mlp_write = self._linear(
                    hidden, p + "mlp.down_proj.weight",
                    p + "mlp.down_proj.bias")
            x = x + mlp_write
        elif self.arch == "phi":
            p = f"layers.{i}."
            h = layer_norm(x, W[p + "input_layernorm.weight"],
                           W.get(p + "input_layernorm.bias"),
                           c["norm_eps"])
            q = self._linear(h, p + "self_attn.q_proj.weight",
                             p + "self_attn.q_proj.bias")
            k = self._linear(h, p + "self_attn.k_proj.weight",
                             p + "self_attn.k_proj.bias")
            v = self._linear(h, p + "self_attn.v_proj.weight",
                             p + "self_attn.v_proj.bias")
            q, k, v = self._split_qkv(q, k, v, seq)
            if c["qk_layernorm"]:
                q = layer_norm(
                    q, W[p + "self_attn.q_layernorm.weight"],
                    W.get(p + "self_attn.q_layernorm.bias"),
                    c["norm_eps"])
                k = layer_norm(
                    k, W[p + "self_attn.k_layernorm.weight"],
                    W.get(p + "self_attn.k_layernorm.bias"),
                    c["norm_eps"])
            q = apply_rope(q, c["rope_theta"], c["rope_factor"],
                           c["partial_rotary_factor"])
            k = apply_rope(k, c["rope_theta"], c["rope_factor"],
                           c["partial_rotary_factor"])
            ctx, astats, aw = self._attention(
                q, k, v, causal=True, key_mask=key_mask,
                want_weights=cap is not None)
            attn_write = self._linear(
                ctx, p + "self_attn.dense.weight",
                p + "self_attn.dense.bias")
            gate_pre = self._linear(h, p + "mlp.fc1.weight",
                                    p + "mlp.fc1.bias")
            hidden = act_fn(gate_pre, c["hidden_act"])
            mlp_write = self._linear(hidden,
                                     p + "mlp.fc2.weight",
                                     p + "mlp.fc2.bias")
            resid_mid = x + attn_write
            x = x + attn_write + mlp_write   # parallel residual
        elif self.arch == "neox":
            p = f"layers.{i}."
            h = layer_norm(x, W[p + "input_layernorm.weight"],
                           W.get(p + "input_layernorm.bias"),
                           c["norm_eps"])
            qkv = self._linear(
                h, p + "attention.query_key_value.weight",
                p + "attention.query_key_value.bias")
            # per-head interleaved: (seq, nh, 3*hd) -> q/k/v
            qkv = qkv.reshape(seq, c["n_head"],
                              3 * c["head_dim"])
            hd = c["head_dim"]
            q = qkv[:, :, :hd].transpose(1, 0, 2)
            k = qkv[:, :, hd:2 * hd].transpose(1, 0, 2)
            v = qkv[:, :, 2 * hd:].transpose(1, 0, 2)
            rot = int(hd * c["rotary_pct"])
            q = apply_rope(q, c["rope_theta"], rotary_dim=rot)
            k = apply_rope(k, c["rope_theta"], rotary_dim=rot)
            ctx, astats, aw = self._attention(
                q, k, v, causal=True, key_mask=key_mask,
                want_weights=cap is not None)
            attn_write = self._linear(
                ctx, p + "attention.dense.weight",
                p + "attention.dense.bias")
            if c["use_parallel_residual"]:
                mh = layer_norm(
                    x, W[p + "post_attention_layernorm.weight"],
                    W.get(p + "post_attention_layernorm.bias"),
                    c["norm_eps"])
                resid_mid = x + attn_write
            else:
                resid_mid = x + attn_write
                mh = layer_norm(
                    resid_mid,
                    W[p + "post_attention_layernorm.weight"],
                    W.get(p + "post_attention_layernorm.bias"),
                    c["norm_eps"])
            gate_pre = self._linear(
                mh, p + "mlp.dense_h_to_4h.weight",
                p + "mlp.dense_h_to_4h.bias")
            hidden = act_fn(gate_pre, c["hidden_act"])
            mlp_write = self._linear(
                hidden, p + "mlp.dense_4h_to_h.weight",
                p + "mlp.dense_4h_to_h.bias")
            x = resid_mid + mlp_write
        elif self.arch == "bert":
            p = f"encoder.layer.{i}."
            q = self._linear(
                x, p + "attention.self.query.weight",
                p + "attention.self.query.bias")
            k = self._linear(
                x, p + "attention.self.key.weight",
                p + "attention.self.key.bias")
            v = self._linear(
                x, p + "attention.self.value.weight",
                p + "attention.self.value.bias")
            q, k, v = self._split_qkv(q, k, v, seq)
            ctx, astats, aw = self._attention(
                q, k, v, causal=False, key_mask=key_mask,
                want_weights=cap is not None)
            attn_dense = self._linear(
                ctx, p + "attention.output.dense.weight",
                p + "attention.output.dense.bias")
            resid_mid = layer_norm(
                x + attn_dense,
                W[p + "attention.output.LayerNorm.weight"],
                W.get(p + "attention.output.LayerNorm.bias"),
                c["norm_eps"])
            attn_write = resid_mid - x
            gate_pre = self._linear(
                resid_mid, p + "intermediate.dense.weight",
                p + "intermediate.dense.bias")
            hidden = act_fn(gate_pre, c["hidden_act"])
            mlp_dense = self._linear(
                hidden, p + "output.dense.weight",
                p + "output.dense.bias")
            x = layer_norm(
                resid_mid + mlp_dense,
                W[p + "output.LayerNorm.weight"],
                W.get(p + "output.LayerNorm.bias"),
                c["norm_eps"])
            mlp_write = x - resid_mid
        elif self.arch == "clip_vision":
            p = f"encoder.layers.{i}."
            h = layer_norm(x, W[p + "layer_norm1.weight"],
                           W.get(p + "layer_norm1.bias"),
                           c["norm_eps"])
            q = self._linear(h, p + "self_attn.q_proj.weight",
                             p + "self_attn.q_proj.bias")
            k = self._linear(h, p + "self_attn.k_proj.weight",
                             p + "self_attn.k_proj.bias")
            v = self._linear(h, p + "self_attn.v_proj.weight",
                             p + "self_attn.v_proj.bias")
            q, k, v = self._split_qkv(q, k, v, seq)
            ctx, astats, aw = self._attention(
                q, k, v, causal=False, key_mask=key_mask,
                want_weights=cap is not None)
            attn_write = self._linear(
                ctx, p + "self_attn.out_proj.weight",
                p + "self_attn.out_proj.bias")
            x = x + attn_write
            resid_mid = x
            h = layer_norm(x, W[p + "layer_norm2.weight"],
                           W.get(p + "layer_norm2.bias"),
                           c["norm_eps"])
            gate_pre = self._linear(h, p + "mlp.fc1.weight",
                                    p + "mlp.fc1.bias")
            hidden = act_fn(gate_pre, c["hidden_act"])
            mlp_write = self._linear(hidden,
                                     p + "mlp.fc2.weight",
                                     p + "mlp.fc2.bias")
            x = x + mlp_write
        else:  # gpt2
            p = f"h.{i}."
            h = layer_norm(x, W[p + "ln_1.weight"],
                           W.get(p + "ln_1.bias"), c["norm_eps"])
            qkv = self._linear(h, p + "attn.c_attn.weight",
                               p + "attn.c_attn.bias",
                               layout="in_out")
            q, k, v = np.split(qkv, 3, axis=-1)
            q, k, v = self._split_qkv(q, k, v, seq)
            ctx, astats, aw = self._attention(
                q, k, v, causal=True, key_mask=key_mask,
                want_weights=cap is not None)
            attn_write = self._linear(
                ctx, p + "attn.c_proj.weight",
                p + "attn.c_proj.bias", layout="in_out")
            x = x + attn_write
            resid_mid = x
            h = layer_norm(x, W[p + "ln_2.weight"],
                           W.get(p + "ln_2.bias"), c["norm_eps"])
            gate_pre = self._linear(h, p + "mlp.c_fc.weight",
                                    p + "mlp.c_fc.bias",
                                    layout="in_out")
            hidden = act_fn(gate_pre, c["hidden_act"])
            mlp_write = self._linear(
                hidden, p + "mlp.c_proj.weight",
                p + "mlp.c_proj.bias", layout="in_out")
            x = x + mlp_write
        if cap is not None:
            cap["layers"].append(self._capture_entry(
                i, resid_in, attn_write, resid_mid, gate_pre,
                hidden, mlp_write, x, astats, aw,
                cap.get("full", True)))
        return x

    def _capture_entry(self, i, rin, awrite, rmid, gate_pre,
                       hidden, mwrite, rout, astats, aw, full):
        rin_n = np.linalg.norm(rin, axis=-1)
        rout_n = np.linalg.norm(rout, axis=-1)
        cos = np.sum(rin * rout, -1) / (rin_n * rout_n + 1e-12)
        dead = []
        if hidden is not None:
            dead = [int(j) for j in range(hidden.shape[1])
                    if np.max(np.abs(hidden[:, j])) < 1e-3]
        entry = {
            "layer": i,
            "residual_norm_in": _r(rin_n.mean()),
            "residual_norm_out": _r(rout_n.mean()),
            "attn_write_over_residual": _r(
                np.linalg.norm(awrite, axis=-1).mean()
                / (rin_n.mean() + 1e-12)),
            "mlp_write_over_residual": _r(
                np.linalg.norm(mwrite, axis=-1).mean()
                / (rin_n.mean() + 1e-12)),
            "residual_cos_in_out_mean": _r(cos.mean()),
            "gate_off_frac": _r(np.mean(gate_pre < -5))
            if gate_pre is not None and self.arch in (
                "llama", "phi3") and not self.cfg.get("moe")
            else None,
            "mlp_hidden_dead_channels": dead,
            "head_stats": astats,
            "residual_out_last": rout[-1:].copy()}
        if full:
            entry.update({
                "residual_in": rin, "attn_write": awrite,
                "residual_mid": rmid, "gate_pre": gate_pre,
                "mlp_hidden": hidden, "mlp_write": mwrite,
                "residual_out": rout, "attn_weights": aw})
        else:
            entry["attn_weights"] = None
            entry["capture_light"] = True
        return entry

    def _final_norm(self, x):
        c, W = self.cfg, self.W
        if self.arch in ("llama", "phi3"):
            return rms_norm(x, W["norm.weight"], c["norm_eps"])
        if self.arch == "phi":
            return layer_norm(x, W["final_layernorm.weight"],
                              W.get("final_layernorm.bias"),
                              c["norm_eps"])
        if self.arch == "neox":
            return layer_norm(x, W["final_layer_norm.weight"],
                              W.get("final_layer_norm.bias"),
                              c["norm_eps"])
        if self.arch == "gpt2":
            return layer_norm(x, W["ln_f.weight"],
                              W.get("ln_f.bias"), c["norm_eps"])
        return x      # bert/clip: layer post-LN ei final

    def _head_name(self):
        if self.arch == "neox":
            return "embed_out.weight", "embed_out.bias"
        if self.arch == "bert":
            if "cls.predictions.decoder.weight" in self.W:
                return ("cls.predictions.decoder.weight",
                        "cls.predictions.bias")
            return ("embeddings.word_embeddings.weight",
                    "cls.predictions.bias")
        if "lm_head.weight" in self.W:
            return "lm_head.weight", "lm_head.bias"
        return ("embed_tokens.weight" if self.arch in (
            "llama", "phi", "phi3") else "wte.weight"), None

    def _logits(self, final):
        """Vocab-chunk head (boro vocab stream hoy)."""
        if self.arch == "bert" and self.cfg["mlm_head"]:
            h = self._linear(
                final, "cls.predictions.transform.dense.weight",
                "cls.predictions.transform.dense.bias")
            h = act_fn(h, self.cfg["hidden_act"])
            final = layer_norm(
                h, self.W["cls.predictions.transform.LayerNorm"
                          ".weight"],
                self.W.get("cls.predictions.transform.LayerNorm"
                           ".bias"), self.cfg["norm_eps"])
        name, bias = self._head_name()
        return self._linear(final, name, bias)


    def forward(self, ids, capture=False, attention_mask=None,
                token_type_ids=None, last_only=False):
        if self.arch == "clip_vision":
            raise Refuse("clip vision: token id na, "
                         "forward_pixels(image) lagbe")
        ids = [int(i) for i in ids]
        c = self.cfg
        if not ids:
            raise Refuse("token id khali")
        if self.max_seq is not None and len(ids) > self.max_seq:
            raise Refuse(f"seq {len(ids)} > caller cap "
                         f"{self.max_seq}")
        if c["ctx"] and len(ids) > c["ctx"]:
            raise Refuse(f"seq {len(ids)} > model ctx "
                         f"{c['ctx']}")
        if min(ids) < 0 or max(ids) >= c["vocab"]:
            raise Refuse(f"token id vocab {c['vocab']} er baire")
        seq = len(ids)
        key_mask = None
        if attention_mask is not None:
            key_mask = np.asarray(attention_mask).astype(bool)
            if key_mask.shape != (seq,):
                raise Refuse("attention_mask shape seq er soman "
                             "lagbe")
        # capture full na light: activation estimate budget e
        full_cap = seq * c["d_model"] * max(1, c["n_layer"]) \
            * 4 * 6 <= self.budget
        cap = {"layers": [], "full": full_cap} if capture \
            else None
        if self.arch in ("llama", "phi", "phi3"):
            x = self._embed_rows("embed_tokens.weight", ids)
        elif self.arch == "neox":
            x = self._embed_rows("embed_in.weight", ids)
        elif self.arch == "bert":
            pos_n = self.W.shape_of(
                "embeddings.position_embeddings.weight")[0]
            if seq > pos_n:
                raise Refuse(f"seq {seq} > bert position "
                             f"{pos_n}")
            tt = token_type_ids if token_type_ids is not None \
                else [0] * seq
            if len(tt) != seq or min(tt) < 0 or \
                    max(tt) >= self.W.shape_of(
                        "embeddings.token_type_embeddings"
                        ".weight")[0]:
                raise Refuse("token_type_ids range/shape bhul")
            x = self._embed_rows(
                "embeddings.word_embeddings.weight", ids) \
                + self._embed_rows(
                    "embeddings.position_embeddings.weight",
                    list(range(seq))) \
                + self._embed_rows(
                    "embeddings.token_type_embeddings.weight",
                    list(tt))
            x = layer_norm(
                x, self.W["embeddings.LayerNorm.weight"],
                self.W.get("embeddings.LayerNorm.bias"),
                c["norm_eps"])
        else:  # gpt2
            if seq > self.W.shape_of("wpe.weight")[0]:
                raise Refuse("seq wpe position er beshi")
            x = self._embed_rows("wte.weight", ids) \
                + self._embed_rows("wpe.weight",
                                   list(range(seq)))
        x = np.asarray(x, dtype=np.float32).copy()
        if capture:
            cap["embed"] = x.copy() if full_cap else None
            cap["embed_last"] = x[-1:].copy()
        for i in range(c["n_layer"]):
            x = self._layer(i, x, cap, key_mask=key_mask)
        final = self._final_norm(x)
        if c["output_kind"] == "hidden":
            out = final[-1:] if last_only else final
        else:
            out = self._logits(final[-1:] if last_only
                               else final)
        if capture:
            cap["final_normed"] = final if full_cap else None
            cap["final_normed_last"] = final[-1:].copy()
            cap["logits"] = out
            cap["output_kind"] = c["output_kind"]
            return out, cap
        return out

    def forward_pixels(self, pixels, capture=False):
        """CLIP vision: pixels (3,H,W) ba (H,W,3) float.
        Patch embed conv = patch unfold + linear (chunked)."""
        if self.arch != "clip_vision":
            raise Refuse(f"forward_pixels sudhu clip_vision, "
                         f"arch {self.arch}")
        c = self.cfg
        px = np.asarray(pixels, dtype=np.float32)
        if px.ndim != 3:
            raise Refuse("pixels shape (3,H,W) ba (H,W,3) lagbe")
        if px.shape[0] == c["in_channels"]:
            px = px.transpose(1, 2, 0)
        H, Wd, ch = px.shape
        patch = c["patch"]
        if ch != c["in_channels"] or H % patch or Wd % patch:
            raise Refuse(f"image {H}x{Wd}x{ch} patch {patch} "
                         f"diye bhag jay na")
        gh, gw = H // patch, Wd // patch
        patches = px.reshape(gh, patch, gw, patch, ch) \
            .transpose(0, 2, 4, 1, 3) \
            .reshape(gh * gw, ch * patch * patch)
        lt = self.W.lazy("embeddings.patch_embedding.weight")
        w = lt.materialize().reshape(c["d_model"], -1) \
            if lt.float32_bytes <= self.budget else None
        if w is not None:
            x = patches @ w.T
            del w
        else:
            # boro patch weight: row chunk stream
            x = np.empty((gh * gw, c["d_model"]),
                         dtype=np.float32)
            rows = max(1, self.budget // 2 //
                       max(1, patches.shape[1] * 4))
            for a in range(0, c["d_model"], rows):
                b = min(c["d_model"], a + rows)
                wc = lt.row_slice(a, b).reshape(b - a, -1)
                x[:, a:b] = patches @ wc.T
                self.store.stats["streamed_bytes"] += wc.nbytes
        bias = self.W.get("embeddings.patch_embedding.bias")
        if bias is not None:
            x = x + bias
        cls = self.W["embeddings.class_embedding"]
        x = np.concatenate([cls[None], x], axis=0)
        pos_n = self.W.shape_of(
            "embeddings.position_embedding.weight")[0]
        if x.shape[0] > pos_n:
            raise Refuse(f"patch+cls {x.shape[0]} > position "
                         f"{pos_n} (image size mismatch)")
        x = x + self._embed_rows(
            "embeddings.position_embedding.weight",
            list(range(x.shape[0])))
        if "pre_layrnorm.weight" in self.W:
            x = layer_norm(x, self.W["pre_layrnorm.weight"],
                           self.W.get("pre_layrnorm.bias"),
                           c["norm_eps"])
        full_cap = x.shape[0] * c["d_model"] * \
            max(1, c["n_layer"]) * 24 <= self.budget
        cap = {"layers": [], "full": full_cap} if capture \
            else None
        if capture:
            cap["embed_last"] = x[-1:].copy()
        for i in range(c["n_layer"]):
            x = self._layer(i, x, cap)
        pooled = x[0]
        if "post_layernorm.weight" in self.W:
            pooled = layer_norm(
                pooled[None], self.W["post_layernorm.weight"],
                self.W.get("post_layernorm.bias"),
                c["norm_eps"])[0]
        if capture:
            cap["pooled"] = pooled
            cap["output_kind"] = "vision_pooled"
            return pooled, cap
        return pooled

    # ---- lens + summary (weight_master interface) ----
    def logit_lens(self, ids, topk=5):
        if self.cfg["output_kind"] != "logits":
            raise Refuse(f"{self.arch} output "
                         f"{self.cfg['output_kind']}: logit "
                         f"lens hobe na (head nai)")
        logits, cap = self.forward(ids, capture=True,
                                   last_only=True)
        greedy = int(np.argmax(logits[-1]))
        stages = []
        points = [("embed", cap["embed_last"])] + [
            (f"layer{e['layer']}", e["residual_out_last"])
            for e in cap["layers"]]
        for name, resid in points:
            lg = self._logits(self._final_norm(resid))
            p = softmax(lg[0].astype(np.float64))
            order = np.argsort(-p)
            stages.append({
                "stage": name,
                "greedy_token_id": greedy,
                "greedy_token_rank":
                    int(np.where(order == greedy)[0][0]) + 1,
                "greedy_token_prob": _r(p[greedy]),
                "top": [{"id": int(j), "prob": _r(p[j])}
                        for j in order[:topk]]})
        p = softmax(logits[-1].astype(np.float64))
        return {"token_ids": [int(i) for i in ids],
                "greedy_next_id": greedy,
                "greedy_next_prob": _r(p[greedy]),
                "stages": stages,
                "note": "early stage top id direction hint "
                        "matro; tokenizer nai bole text na"}

    def runtime_summary(self, ids=(1, 2, 3), tokenizer=None,
                        prompt_text=None):
        """weight_master.runtime_summary shape e return."""
        if self.arch == "clip_vision":
            return {"skipped": True,
                    "reason": "clip vision tower: text probe "
                              "hobe na, forward_pixels(image) "
                              "lagbe; inspect/meaning cholbe",
                    "adapter": "hf-clip_vision",
                    "params": self.params,
                    "memory": self.store.memory_report()}
        logits, cap = self.forward(list(ids), capture=True,
                                   last_only=True)
        layers = [{k: e[k] for k in (
            "layer", "residual_norm_in", "residual_norm_out",
            "attn_write_over_residual",
            "mlp_write_over_residual",
            "residual_cos_in_out_mean", "gate_off_frac",
            "mlp_hidden_dead_channels")} for e in cap["layers"]]
        heads = []
        for e in cap["layers"]:
            for hs in e["head_stats"]:
                heads.append({"layer": e["layer"], **hs})
        lens_sum = []
        if self.cfg["output_kind"] == "logits":
            lens = self.logit_lens(list(ids))

            def _label(tid):
                return tokenizer.token_label(tid) if tokenizer \
                    else f"<id:{tid}>"
            lens_sum = [{
                "prompt": prompt_text if prompt_text is not None
                else f"token_ids={list(ids)}",
                "token_ids": [int(i) for i in ids],
                "greedy_next": {
                    "id": lens["greedy_next_id"],
                    "text": _label(lens["greedy_next_id"]),
                    "known": bool(tokenizer and
                                  tokenizer.label_token(
                                      lens["greedy_next_id"]
                                  )["known"]),
                    "prob": lens["greedy_next_prob"]},
                "stages": [{"stage": s["stage"],
                            "greedy_rank":
                                s["greedy_token_rank"],
                            "greedy_prob":
                                s["greedy_token_prob"],
                            "top1_id": s["top"][0]["id"]
                            if s["top"] else None,
                            "top1": _label(s["top"][0]["id"])
                            if s["top"] else None}
                           for s in lens["stages"]]}]
        return {
            "skipped": False,
            "adapter": f"hf-{self.arch} (weight_runtime_hf.py)",
            "config": {"d_model": self.cfg["d_model"],
                       "n_layer": self.cfg["n_layer"],
                       "n_head": self.cfg["n_head"],
                       "n_kv_head": self.cfg["n_kv_head"],
                       "head_dim": self.cfg["head_dim"],
                       "ctx": self.cfg["ctx"],
                       "vocab": self.cfg["vocab"],
                       "mlp": self.cfg["mlp"],
                       "output_kind": self.cfg["output_kind"],
                       "moe": ({k: self.cfg["moe"][k] for k in
                                ("kind", "num_experts", "top_k",
                                 "norm_topk_prob",
                                 "shared_expert")}
                               if self.cfg.get("moe") else None)},
            "params": self.params,
            "parity_max_logit_diff": 0.0,
            "probe_positions": len(list(ids)),
            "layers": layers,
            "logit_lens": lens_sum,
            "attention_top_prev_token_head":
                max(heads, key=lambda a: a["to_prev_mean"])
                if heads else None,
            "attention_top_first_token_head":
                max(heads, key=lambda a: a["to_first_mean"])
                if heads else None,
            "notes": self.notes,
            "memory": self.store.memory_report(),
            "tokenizer": tokenizer.summary() if tokenizer
            else None,
            "note": (("text probe tokenizer diye; " if tokenizer
                      else "token id probe (tokenizer nai, "
                           "label id-only); ")
                     + "mmap lazy + RAM-budget chunk; parity "
                       "diff 0 mane ek-i numpy forward, torch "
                       "parity claim na"
                     + ("; BERT hidden output, lens nai"
                        if not lens_sum else "")),
        }


def runtime_summary(path, ids=(1, 2, 3), config_path=None,
                    tokenizer=None, prompt_text=None,
                    ram_budget_bytes=None):
    """Refuse hole master-shape skipped dict, fake na."""
    rt = None
    try:
        rt = HFRuntime(path, config_path=config_path,
                       ram_budget_bytes=ram_budget_bytes)
        if tokenizer is not None and prompt_text is not None \
                and rt.arch != "clip_vision":
            try:
                enc = tokenizer.encode(prompt_text)
            except Exception:
                enc = []
            if enc and all(0 <= i < rt.cfg["vocab"]
                           for i in enc):
                return rt.runtime_summary(
                    enc, tokenizer=tokenizer,
                    prompt_text=prompt_text)
            rep = rt.runtime_summary(ids, tokenizer=tokenizer)
            rep["note"] += ("; text probe id vocab er baire/"
                            "khali bole token-id probe")
            return rep
        return rt.runtime_summary(ids, tokenizer=tokenizer)
    except Refuse as e:
        return {"skipped": True, "reason": str(e)}
    finally:
        if rt is not None:
            rt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config")
    ap.add_argument("--ids", default="1,2,3")
    ap.add_argument("--ram-budget-mb", type=float)
    ap.add_argument("--json")
    ap.add_argument("--md")
    a = ap.parse_args()
    WF.guard_report_paths([a.json, a.md], [a.ckpt, a.config])
    ids = [int(x) for x in a.ids.split(",") if x.strip()]
    rep = runtime_summary(
        a.ckpt, ids, a.config,
        ram_budget_bytes=int(a.ram_budget_mb * (1 << 20))
        if a.ram_budget_mb else None)
    print(json.dumps(rep, indent=1)[:4000])
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
    if a.md:
        with open(a.md, "w") as f:
            f.write("# HF runtime adapter\n\n```json\n" +
                    json.dumps(rep, indent=1) + "\n```\n")
    return 0 if not rep.get("skipped") else 2


if __name__ == "__main__":
    raise SystemExit(main())
