#!/usr/bin/env python3
"""weight_runtime_hf synthetic proof: tiny llama + gpt2 haate
banano safetensors, known-value forward, causal, lens, refuse."""
import hashlib
import json
import math
import os
import sys
import tempfile

import numpy as np

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)
import weight_runtime_hf as RH  # noqa: E402

PASS = []


def check(name, cond):
    assert cond, f"FAIL {name}"
    PASS.append(name)
    print("PASS", name)


def write_st(path, tensors):
    """tensors: {name: (dtype_str, np array)}"""
    header, blobs, off = {}, [], 0
    for name, (dt, arr) in tensors.items():
        raw = arr.tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape),
                        "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hj = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(len(hj).to_bytes(8, "little"))
        f.write(hj)
        for b in blobs:
            f.write(b)


def f32(a):
    return ("F32", np.asarray(a, dtype=np.float32))


def llama_tensors(rng, d=32, L=2, nh=4, nkv=2, vocab=64,
                  inter=64, bias=True, scale=0.08):
    hd = d // nh
    t = {"model.embed_tokens.weight":
         f32(rng.normal(0, scale, (vocab, d))),
         "model.norm.weight": f32(np.ones(d)),
         "lm_head.weight": f32(rng.normal(0, scale, (vocab, d)))}
    for i in range(L):
        p = f"model.layers.{i}."
        t[p + "input_layernorm.weight"] = f32(np.ones(d))
        t[p + "post_attention_layernorm.weight"] = f32(np.ones(d))
        for nm, rows in (("q", nh * hd), ("k", nkv * hd),
                         ("v", nkv * hd)):
            t[p + f"self_attn.{nm}_proj.weight"] = f32(
                rng.normal(0, scale, (rows, d)))
            if bias:
                t[p + f"self_attn.{nm}_proj.bias"] = f32(
                    rng.normal(0, 0.01, rows))
        t[p + "self_attn.o_proj.weight"] = f32(
            rng.normal(0, scale, (d, nh * hd)))
        t[p + "mlp.gate_proj.weight"] = f32(
            rng.normal(0, scale, (inter, d)))
        t[p + "mlp.up_proj.weight"] = f32(
            rng.normal(0, scale, (inter, d)))
        t[p + "mlp.down_proj.weight"] = f32(
            rng.normal(0, scale, (d, inter)))
    return t


def gpt2_tensors(rng, d=32, L=2, vocab=64, inter=128,
                 scale=0.08):
    t = {"transformer.wte.weight":
         f32(rng.normal(0, scale, (vocab, d))),
         "transformer.wpe.weight":
         f32(rng.normal(0, 0.01, (128, d))),
         "transformer.ln_f.weight": f32(np.ones(d)),
         "transformer.ln_f.bias": f32(np.zeros(d))}
    for i in range(L):
        p = f"transformer.h.{i}."
        t[p + "ln_1.weight"] = f32(np.ones(d))
        t[p + "ln_1.bias"] = f32(np.zeros(d))
        t[p + "attn.c_attn.weight"] = f32(
            rng.normal(0, scale, (d, 3 * d)))
        t[p + "attn.c_attn.bias"] = f32(np.zeros(3 * d))
        t[p + "attn.c_proj.weight"] = f32(
            rng.normal(0, scale, (d, d)))
        t[p + "attn.c_proj.bias"] = f32(np.zeros(d))
        t[p + "ln_2.weight"] = f32(np.ones(d))
        t[p + "ln_2.bias"] = f32(np.zeros(d))
        t[p + "mlp.c_fc.weight"] = f32(
            rng.normal(0, scale, (d, inter)))
        t[p + "mlp.c_fc.bias"] = f32(np.zeros(inter))
        t[p + "mlp.c_proj.weight"] = f32(
            rng.normal(0, scale, (inter, d)))
        t[p + "mlp.c_proj.bias"] = f32(np.zeros(d))
        t[p + "attn.bias"] = f32(np.tril(np.ones((128, 128))))
    return t


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    rng = np.random.default_rng(11)
    with tempfile.TemporaryDirectory() as td:
        # ---- llama random + config ----
        d1 = os.path.join(td, "llama")
        os.makedirs(d1)
        mp = os.path.join(d1, "model.safetensors")
        write_st(mp, llama_tensors(rng))
        json.dump({"model_type": "qwen2", "hidden_size": 32,
                   "num_hidden_layers": 2,
                   "num_attention_heads": 4,
                   "num_key_value_heads": 2, "vocab_size": 64,
                   "intermediate_size": 64,
                   "max_position_embeddings": 512,
                   "rms_norm_eps": 1e-6, "rope_theta": 10000.0},
                  open(os.path.join(d1, "config.json"), "w"))
        before = sha(mp)
        rt = RH.HFRuntime(mp)
        check("llama arch/config infer",
              rt.arch == "llama" and rt.cfg["n_head"] == 4 and
              rt.cfg["n_kv_head"] == 2 and
              rt.cfg["head_dim"] == 8 and rt.cfg["d_model"] == 32)
        logits, cap = rt.forward([1, 5, 9, 3], capture=True)
        check("llama logits shape finite",
              logits.shape == (4, 64) and np.isfinite(logits).all())
        check("llama capture sites",
              len(cap["layers"]) == 2 and
              cap["layers"][0]["attn_weights"].shape == (4, 4, 4)
              and cap["layers"][0]["mlp_hidden"].shape == (4, 64))
        aw = cap["layers"][0]["attn_weights"]
        check("attn causal row-sum",
              np.allclose(aw.sum(-1), 1, atol=1e-5) and
              aw[0, 0, 1] < 1e-6 and aw[0, 0, 3] < 1e-6)
        l2 = rt.forward([1, 5, 9, 7])
        check("causal: sesh token bodlale ager logits same",
              np.allclose(logits[:3], l2[:3], atol=1e-6) and
              not np.allclose(logits[3], l2[3]))
        lens = rt.logit_lens([1, 5, 9, 3])
        p = np.exp(logits[-1] - logits[-1].max())
        p /= p.sum()
        check("lens sesh stage greedy rank1 prob mile",
              lens["stages"][-1]["greedy_token_rank"] == 1 and
              abs(lens["greedy_next_prob"] -
                  float(p.max())) < 2e-6 and
              len(lens["stages"]) == 3)
        summ = rt.runtime_summary((1, 5, 9))
        check("runtime_summary master shape",
              not summ["skipped"] and
              summ["config"]["d_model"] == 32 and
              summ["logit_lens"][0]["greedy_next"]["text"]
              .startswith("<id:") and len(summ["layers"]) == 2)
        check("original unchanged", sha(mp) == before)

        # ---- llama known-value: zero attn/mlp ----
        d, vocab, inter = 4, 8, 4
        emb = rng.normal(0, 0.5, (vocab, d)).astype(np.float32)
        head = rng.normal(0, 0.5, (vocab, d)).astype(np.float32)
        t = {"model.embed_tokens.weight": f32(emb),
             "model.norm.weight": f32(np.ones(d)),
             "lm_head.weight": f32(head)}
        p = "model.layers.0."
        t[p + "input_layernorm.weight"] = f32(np.ones(d))
        t[p + "post_attention_layernorm.weight"] = f32(np.ones(d))
        for nm, sh in (("self_attn.q_proj", (4, d)),
                       ("self_attn.k_proj", (2, d)),
                       ("self_attn.v_proj", (2, d)),
                       ("self_attn.o_proj", (d, 4)),
                       ("mlp.gate_proj", (inter, d)),
                       ("mlp.up_proj", (inter, d)),
                       ("mlp.down_proj", (d, inter))):
            t[p + nm + ".weight"] = f32(np.zeros(sh))
        kp = os.path.join(td, "known.safetensors")
        write_st(kp, t)
        json.dump({"hidden_size": d, "num_hidden_layers": 1,
                   "num_attention_heads": 2,
                   "num_key_value_heads": 1, "vocab_size": vocab,
                   "intermediate_size": inter,
                   "rms_norm_eps": 1e-6},
                  open(os.path.join(td, "config.json"), "w"))
        rt2 = RH.HFRuntime(kp)
        ids = [2, 5]
        got = rt2.forward(ids)
        x = emb[ids].astype(np.float64)
        normed = x / np.sqrt(np.mean(x * x, -1, keepdims=True)
                             + 1e-6)
        want = normed @ head.T.astype(np.float64)
        check("known-value zero-block logits exact",
              np.allclose(got, want, atol=1e-6))

        # ---- no config infer (head_dim assumption note) ----
        d3 = os.path.join(td, "noconfig")
        os.makedirs(d3)
        np_ = os.path.join(d3, "model.safetensors")
        write_st(np_, llama_tensors(rng, bias=False))
        rt3 = RH.HFRuntime(np_)
        check("no-config infer + assumption note",
              rt3.cfg["d_model"] == 32 and
              rt3.cfg["n_layer"] == 2 and
              any("assume" in n for n in rt3.notes) and
              np.isfinite(rt3.forward([1, 2])).all())

        # ---- gpt2 ----
        d4 = os.path.join(td, "gpt2")
        os.makedirs(d4)
        gp = os.path.join(d4, "model.safetensors")
        write_st(gp, gpt2_tensors(rng))
        json.dump({"model_type": "gpt2", "n_embd": 32,
                   "n_layer": 2, "n_head": 4, "vocab_size": 64,
                   "n_positions": 128, "n_inner": 128,
                   "activation_function": "gelu_new",
                   "layer_norm_epsilon": 1e-5},
                  open(os.path.join(d4, "config.json"), "w"))
        g = RH.HFRuntime(gp)
        gl, gcap = g.forward([3, 1, 4], capture=True)
        check("gpt2 arch/logits/capture",
              g.arch == "gpt2" and gl.shape == (3, 64) and
              np.isfinite(gl).all() and
              gcap["layers"][0]["mlp_hidden"].shape == (3, 128))
        gl2 = g.forward([3, 1, 7])
        check("gpt2 causal + tied head",
              np.allclose(gl[:2], gl2[:2], atol=1e-6) and
              g.cfg["lm_head_tied"])
        gs = g.runtime_summary((3, 1, 4))
        check("gpt2 summary gate_off None honest",
              gs["layers"][0]["gate_off_frac"] is None)

        # ---- T1: lazy/streaming/cap tule ----
        # choto RAM budget e boro matrix chunk stream, result same
        big = RH.HFRuntime(mp, ram_budget_bytes=1 << 20)
        want = big.forward([1, 5, 9, 3])
        big.close()
        small = RH.HFRuntime(mp, ram_budget_bytes=4096)
        got = small.forward([1, 5, 9, 3])
        mem = small.store.memory_report()
        check("tiny RAM budget stream + result exact",
              np.allclose(got, want, atol=1e-6) and
              mem["streamed_bytes"] > 0 and
              mem["peak_cache_bytes"] <= 4096)
        small.close()
        # seq 600 > purano 512 cap (ctx 512 config chara fixture)
        dseq = os.path.join(td, "seq")
        os.makedirs(dseq)
        sp = os.path.join(dseq, "model.safetensors")
        write_st(sp, llama_tensors(rng, bias=False))
        json.dump({"hidden_size": 32, "num_attention_heads": 4,
                   "num_key_value_heads": 2,
                   "max_position_embeddings": 4096},
                  open(os.path.join(dseq, "config.json"), "w"))
        srt = RH.HFRuntime(sp, ram_budget_bytes=8192)
        slog, scap = srt.forward([1] * 600, capture=True,
                                 last_only=True)
        check("seq600 chunk attention, cap nai",
              slog.shape == (1, 64) and
              np.isfinite(slog).all() and
              scap["layers"][0]["attn_weights"] is None)
        srt.close()
        # >100M params header-only init: data load hoy na proof
        # (synthetic header, forward chalano hoy na)
        os.makedirs(os.path.join(td, "huge"))
        hp = os.path.join(td, "huge", "huge.safetensors")
        ht = llama_tensors(rng, bias=False)
        del ht["lm_head.weight"]  # tied, vocab huge header
        hdr, blobs, off = {}, [], 0
        for name, (dt, arr) in ht.items():
            if name == "model.embed_tokens.weight":
                shape = [4_000_000, 32]     # 128M params
                hdr[name] = {"dtype": dt, "shape": shape,
                             "data_offsets": [off, off + 128]}
                blobs.append(b"\0" * 128)
                off += 128
            else:
                raw = arr.tobytes()
                hdr[name] = {"dtype": dt,
                             "shape": list(arr.shape),
                             "data_offsets": [off, off + len(raw)]}
                blobs.append(raw)
                off += len(raw)
        hj = json.dumps(hdr).encode()
        with open(hp, "wb") as f:
            f.write(len(hj).to_bytes(8, "little"))
            f.write(hj)
            for b in blobs:
                f.write(b)
        hrt = RH.HFRuntime(hp)
        check(">100M params init lazy, cap nai",
              hrt.params > 100_000_000 and
              hrt.store.stats["materialized_tensors"] == 0 and
              len(hrt.store._mmaps) == 0)
        hrt.close()
        # sharded lazy: 2 shard, result single er soman
        dsh = os.path.join(td, "sharded")
        os.makedirs(dsh)
        allt = llama_tensors(np.random.default_rng(7),
                             bias=False)
        names = sorted(allt)
        half = len(names) // 2
        wmap = {}
        for si, part in enumerate((names[:half], names[half:])):
            write_st(os.path.join(
                dsh, f"model-0000{si+1}-of-00002.safetensors"),
                {n: allt[n] for n in part})
            for n in part:
                wmap[n] = f"model-0000{si+1}-of-00002" \
                          ".safetensors"
        json.dump({"metadata": {"total_size": 0},
                   "weight_map": wmap},
                  open(os.path.join(
                      dsh, "model.safetensors.index.json"), "w"))
        json.dump({"hidden_size": 32, "num_attention_heads": 4,
                   "num_key_value_heads": 2},
                  open(os.path.join(dsh, "config.json"), "w"))
        shrt = RH.HFRuntime(dsh, ram_budget_bytes=8192)
        shlog = shrt.forward([2, 4, 6])
        check("sharded mmap lazy forward",
              shlog.shape == (3, 64) and
              np.isfinite(shlog).all() and
              shrt.store.memory_report()["mmap_files_open"]
              == 2)
        shrt.close()
        # multimodal: vision tensor thakleo text chole
        mm = llama_tensors(rng, bias=False)
        mm["vision_tower.embeddings.patch_embedding.weight"] = \
            f32(np.zeros((32, 3, 4, 4)))
        os.makedirs(os.path.join(td, "mm"))
        mmp = os.path.join(td, "mm", "mm.safetensors")
        write_st(mmp, mm)
        mmrt = RH.HFRuntime(mmp)
        check("multimodal text tower + vision note",
              np.isfinite(mmrt.forward([1, 2])).all() and
              any("vision" in n for n in mmrt.notes))
        mmrt.close()

        # ---- BERT known-value + mask ----
        d, vocab, inter = 4, 8, 8
        emb = rng.normal(0, .5, (vocab, d)).astype(np.float32)
        bt = {"bert.embeddings.word_embeddings.weight": f32(emb),
              "bert.embeddings.position_embeddings.weight":
              f32(np.zeros((16, d))),
              "bert.embeddings.token_type_embeddings.weight":
              f32(np.zeros((2, d))),
              "bert.embeddings.LayerNorm.weight": f32(np.ones(d)),
              "bert.embeddings.LayerNorm.bias": f32(np.zeros(d))}
        p = "bert.encoder.layer.0."
        for nm, sh in (("attention.self.query", (d, d)),
                       ("attention.self.key", (d, d)),
                       ("attention.self.value", (d, d)),
                       ("attention.output.dense", (d, d)),
                       ("intermediate.dense", (inter, d)),
                       ("output.dense", (d, inter))):
            bt[p + nm + ".weight"] = f32(np.zeros(sh))
            bt[p + nm + ".bias"] = f32(np.zeros(sh[0]))
        for nm in ("attention.output.LayerNorm",
                   "output.LayerNorm"):
            bt[p + nm + ".weight"] = f32(np.ones(d))
            bt[p + nm + ".bias"] = f32(np.zeros(d))
        bp = os.path.join(td, "bert.safetensors")
        write_st(bp, bt)
        json.dump({"model_type": "bert", "hidden_size": d,
                   "num_hidden_layers": 1,
                   "num_attention_heads": 2, "vocab_size": vocab,
                   "intermediate_size": inter,
                   "layer_norm_eps": 1e-12},
                  open(os.path.join(td, "config.json"), "w"))
        brt = RH.HFRuntime(bp)
        bout = brt.forward([2, 5])
        x0 = emb[[2, 5]].astype(np.float64)
        ln = lambda z: (z - z.mean(-1, keepdims=True)) / \
            np.sqrt(z.var(-1, keepdims=True) + 1e-12)
        check("bert known-value hidden exact",
              brt.arch == "bert" and
              brt.cfg["output_kind"] == "hidden" and
              np.allclose(bout, ln(ln(ln(x0))), atol=1e-6))
        bsumm = brt.runtime_summary((2, 5))
        check("bert summary lens khali honest",
              bsumm["logit_lens"] == [] and
              bsumm["config"]["output_kind"] == "hidden")
        brt.close()

        # ---- Phi parallel known-value ----
        d, vocab, inter = 4, 8, 8
        emb = rng.normal(0, .5, (vocab, d)).astype(np.float32)
        head = rng.normal(0, .5, (vocab, d)).astype(np.float32)
        fc1 = rng.normal(0, .3, (inter, d)).astype(np.float32)
        fc2 = rng.normal(0, .3, (d, inter)).astype(np.float32)
        pt = {"model.embed_tokens.weight": f32(emb),
              "model.final_layernorm.weight": f32(np.ones(d)),
              "model.final_layernorm.bias": f32(np.zeros(d)),
              "lm_head.weight": f32(head),
              "lm_head.bias": f32(np.zeros(vocab))}
        p = "model.layers.0."
        pt[p + "input_layernorm.weight"] = f32(np.ones(d))
        pt[p + "input_layernorm.bias"] = f32(np.zeros(d))
        for nm in ("q_proj", "k_proj", "v_proj", "dense"):
            pt[p + f"self_attn.{nm}.weight"] = \
                f32(np.zeros((d, d)))
            pt[p + f"self_attn.{nm}.bias"] = f32(np.zeros(d))
        pt[p + "mlp.fc1.weight"] = f32(fc1)
        pt[p + "mlp.fc1.bias"] = f32(np.zeros(inter))
        pt[p + "mlp.fc2.weight"] = f32(fc2)
        pt[p + "mlp.fc2.bias"] = f32(np.zeros(d))
        pp_ = os.path.join(td, "phi.safetensors")
        write_st(pp_, pt)
        json.dump({"model_type": "phi", "hidden_size": d,
                   "num_hidden_layers": 1,
                   "num_attention_heads": 2, "vocab_size": vocab,
                   "intermediate_size": inter,
                   "partial_rotary_factor": 0.5,
                   "hidden_act": "gelu_new",
                   "layer_norm_eps": 1e-5},
                  open(os.path.join(td, "config.json"), "w"))
        prt = RH.HFRuntime(pp_)
        pout = prt.forward([2, 5])
        x0 = emb[[2, 5]].astype(np.float64)
        h0 = (x0 - x0.mean(-1, keepdims=True)) / np.sqrt(
            x0.var(-1, keepdims=True) + 1e-5)
        pre = h0 @ fc1.T.astype(np.float64)
        act = 0.5 * pre * (1 + np.tanh(math.sqrt(2 / math.pi)
                                       * (pre + 0.044715
                                          * pre ** 3)))
        y = x0 + act @ fc2.T.astype(np.float64)  # parallel
        yn = (y - y.mean(-1, keepdims=True)) / np.sqrt(
            y.var(-1, keepdims=True) + 1e-5)
        check("phi parallel known-value exact",
              prt.arch == "phi" and np.allclose(
                  pout, yn @ head.T.astype(np.float64),
                  atol=1e-5))
        prt.close()

        # ---- Phi3 fused zero-block known ----
        d, vocab, inter = 4, 8, 4
        emb = rng.normal(0, .5, (vocab, d)).astype(np.float32)
        head = rng.normal(0, .5, (vocab, d)).astype(np.float32)
        p3 = {"model.embed_tokens.weight": f32(emb),
              "model.norm.weight": f32(np.ones(d)),
              "lm_head.weight": f32(head)}
        p = "model.layers.0."
        p3[p + "input_layernorm.weight"] = f32(np.ones(d))
        p3[p + "post_attention_layernorm.weight"] = \
            f32(np.ones(d))
        p3[p + "self_attn.qkv_proj.weight"] = \
            f32(np.zeros((3 * d, d)))
        p3[p + "self_attn.o_proj.weight"] = f32(np.zeros((d, d)))
        p3[p + "mlp.gate_up_proj.weight"] = \
            f32(np.zeros((2 * inter, d)))
        p3[p + "mlp.down_proj.weight"] = \
            f32(np.zeros((d, inter)))
        p3p = os.path.join(td, "phi3.safetensors")
        write_st(p3p, p3)
        json.dump({"model_type": "phi3", "hidden_size": d,
                   "num_hidden_layers": 1,
                   "num_attention_heads": 2,
                   "num_key_value_heads": 2,
                   "vocab_size": vocab,
                   "intermediate_size": inter,
                   "rms_norm_eps": 1e-5},
                  open(os.path.join(td, "config.json"), "w"))
        p3rt = RH.HFRuntime(p3p)
        x0 = emb[[1, 3]].astype(np.float64)
        xn = x0 / np.sqrt(np.mean(x0 * x0, -1, keepdims=True)
                          + 1e-5)
        check("phi3 fused known-value exact",
              p3rt.arch == "phi3" and np.allclose(
                  p3rt.forward([1, 3]),
                  xn @ head.T.astype(np.float64), atol=1e-6))
        p3rt.close()

        # ---- NeoX interleaved QKV known ----
        d, vocab, inter, nh = 4, 8, 8, 2
        emb = rng.normal(0, .5, (vocab, d)).astype(np.float32)
        head = rng.normal(0, .5, (vocab, d)).astype(np.float32)
        qkv_w = rng.normal(0, .4, (3 * d, d)).astype(np.float32)
        bvec = np.array([.3, -.2, .5, .1], dtype=np.float32)
        nt = {"gpt_neox.embed_in.weight": f32(emb),
              "gpt_neox.final_layer_norm.weight": f32(np.ones(d)),
              "gpt_neox.final_layer_norm.bias": f32(np.zeros(d)),
              "embed_out.weight": f32(head)}
        p = "gpt_neox.layers.0."
        nt[p + "input_layernorm.weight"] = f32(np.zeros(d))
        nt[p + "input_layernorm.bias"] = f32(bvec)
        nt[p + "post_attention_layernorm.weight"] = \
            f32(np.ones(d))
        nt[p + "post_attention_layernorm.bias"] = \
            f32(np.zeros(d))
        nt[p + "attention.query_key_value.weight"] = f32(qkv_w)
        nt[p + "attention.query_key_value.bias"] = \
            f32(np.zeros(3 * d))
        nt[p + "attention.dense.weight"] = f32(np.eye(d))
        nt[p + "attention.dense.bias"] = f32(np.zeros(d))
        nt[p + "mlp.dense_h_to_4h.weight"] = \
            f32(np.zeros((inter, d)))
        nt[p + "mlp.dense_h_to_4h.bias"] = f32(np.zeros(inter))
        nt[p + "mlp.dense_4h_to_h.weight"] = \
            f32(np.zeros((d, inter)))
        nt[p + "mlp.dense_4h_to_h.bias"] = f32(np.zeros(d))
        npth = os.path.join(td, "neox.safetensors")
        write_st(npth, nt)
        json.dump({"model_type": "gpt_neox", "hidden_size": d,
                   "num_hidden_layers": 1,
                   "num_attention_heads": nh,
                   "vocab_size": vocab,
                   "intermediate_size": inter,
                   "rotary_pct": 0.0,
                   "use_parallel_residual": True,
                   "hidden_act": "gelu",
                   "layer_norm_eps": 1e-5},
                  open(os.path.join(td, "config.json"), "w"))
        nrt = RH.HFRuntime(npth)
        nout = nrt.forward([2, 5])
        # haate: h=bvec sob token e, qkv per-head interleaved
        qkv = (qkv_w.astype(np.float64)
               @ bvec.astype(np.float64)).reshape(nh, 3 * 2)
        ctx = np.empty((2, d))
        for hi in range(nh):
            q = qkv[hi, :2]
            k = qkv[hi, 2:4]
            v = qkv[hi, 4:]
            s = np.array([q @ k, q @ k]) / math.sqrt(2)
            # causal: token0 sudhu nijeke, token1 duijonkei
            ctx[0, hi * 2:(hi + 1) * 2] = v
            w = np.exp(s - s.max())
            w /= w.sum()
            ctx[1, hi * 2:(hi + 1) * 2] = v  # eki k/v duibar
        y = emb[[2, 5]].astype(np.float64) + ctx
        yn = (y - y.mean(-1, keepdims=True)) / np.sqrt(
            y.var(-1, keepdims=True) + 1e-5)
        check("neox interleaved qkv known-value exact",
              nrt.arch == "neox" and np.allclose(
                  nout, yn @ head.T.astype(np.float64),
                  atol=1e-5))
        nrt.close()

        # ---- MoE mixtral top1 known + qwen shared ----
        d, vocab, inter = 4, 8, 4
        emb = rng.normal(0, .5, (vocab, d)).astype(np.float32)
        head = rng.normal(0, .5, (vocab, d)).astype(np.float32)
        mt = {"model.embed_tokens.weight": f32(emb),
              "model.norm.weight": f32(np.ones(d)),
              "lm_head.weight": f32(head)}
        p = "model.layers.0."
        mt[p + "input_layernorm.weight"] = f32(np.ones(d))
        mt[p + "post_attention_layernorm.weight"] = \
            f32(np.ones(d))
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mt[p + f"self_attn.{nm}.weight"] = \
                f32(np.zeros((d, d)))
        gate_w = np.zeros((2, d), dtype=np.float32)
        gate_w[1, 0] = 10.0       # expert1 jitbe jodi h0>0
        mt[p + "block_sparse_moe.gate.weight"] = f32(gate_w)
        for e in range(2):
            for wnm, sh in (("w1", (inter, d)),
                            ("w3", (inter, d)),
                            ("w2", (d, inter))):
                mt[p + f"block_sparse_moe.experts.{e}."
                   f"{wnm}.weight"] = f32(
                    np.zeros(sh) if e == 0 else
                    rng.normal(0, .3, sh))
        mp2 = os.path.join(td, "moe.safetensors")
        write_st(mp2, mt)
        json.dump({"model_type": "mixtral", "hidden_size": d,
                   "num_hidden_layers": 1,
                   "num_attention_heads": 2,
                   "num_key_value_heads": 2,
                   "vocab_size": vocab,
                   "intermediate_size": inter,
                   "num_local_experts": 2,
                   "num_experts_per_tok": 1,
                   "rms_norm_eps": 1e-6},
                  open(os.path.join(td, "config.json"), "w"))
        mrt = RH.HFRuntime(mp2)
        mout, mcap = mrt.forward([2, 5], capture=True)
        check("moe mixtral top1 forward finite",
              mrt.cfg["moe"]["num_experts"] == 2 and
              np.isfinite(mout).all() and
              mcap["layers"][0]["gate_pre"].shape == (2, 2))
        msumm = mrt.runtime_summary((2, 5))
        check("moe summary config",
              msumm["config"]["moe"]["top_k"] == 1)
        mrt.close()

        # ---- CLIP vision known ----
        d, inter = 4, 8
        cls = rng.normal(0, .5, d).astype(np.float32)
        ct = {"vision_model.embeddings.patch_embedding.weight":
              f32(np.zeros((d, 3, 2, 2))),
              "vision_model.embeddings.patch_embedding.bias":
              f32(np.zeros(d)),
              "vision_model.embeddings.class_embedding":
              f32(cls),
              "vision_model.embeddings.position_embedding"
              ".weight": f32(np.zeros((5, d))),
              "vision_model.pre_layrnorm.weight":
              f32(np.ones(d)),
              "vision_model.pre_layrnorm.bias": f32(np.zeros(d)),
              "vision_model.post_layernorm.weight":
              f32(np.ones(d)),
              "vision_model.post_layernorm.bias":
              f32(np.zeros(d))}
        p = "vision_model.encoder.layers.0."
        for nm, sh in (("self_attn.q_proj", (d, d)),
                       ("self_attn.k_proj", (d, d)),
                       ("self_attn.v_proj", (d, d)),
                       ("self_attn.out_proj", (d, d)),
                       ("mlp.fc1", (inter, d)),
                       ("mlp.fc2", (d, inter))):
            ct[p + nm + ".weight"] = f32(np.zeros(sh))
            ct[p + nm + ".bias"] = f32(np.zeros(sh[0]))
        for nm in ("layer_norm1", "layer_norm2"):
            ct[p + nm + ".weight"] = f32(np.ones(d))
            ct[p + nm + ".bias"] = f32(np.zeros(d))
        cp = os.path.join(td, "clip.safetensors")
        write_st(cp, ct)
        json.dump({"model_type": "clip_vision_model",
                   "hidden_size": d, "num_hidden_layers": 1,
                   "num_attention_heads": 2,
                   "intermediate_size": inter,
                   "hidden_act": "quick_gelu",
                   "layer_norm_eps": 1e-5},
                  open(os.path.join(td, "config.json"), "w"))
        crt = RH.HFRuntime(cp)
        pooled = crt.forward_pixels(np.zeros((3, 4, 4),
                                             dtype=np.float32))
        z = cls.astype(np.float64)
        lnz = (z - z.mean()) / math.sqrt(z.var() + 1e-5)
        lnz = (lnz - lnz.mean()) / math.sqrt(lnz.var() + 1e-5)  # pre+post LN
        check("clip vision known pooled exact",
              crt.arch == "clip_vision" and np.allclose(
                  pooled, lnz, atol=1e-6))
        crt.close()

        # BERT mask: masked key bodlale onno position same
        json.dump({"model_type": "bert", "hidden_size": 4,
                   "num_hidden_layers": 1,
                   "num_attention_heads": 2, "vocab_size": 8,
                   "intermediate_size": 8,
                   "layer_norm_eps": 1e-12},
                  open(os.path.join(td, "config.json"), "w"))
        bt2 = dict(bt)
        for nm in ("attention.self.query", "attention.self.key",
                   "attention.self.value",
                   "attention.output.dense"):
            bt2[p.replace("bert.", "", 1) if False else
                "bert.encoder.layer.0." + nm + ".weight"] = f32(
                rng.normal(0, .3, (4, 4)))
        bp2 = os.path.join(td, "bert2.safetensors")
        write_st(bp2, bt2)
        brt2 = RH.HFRuntime(bp2)
        o1 = brt2.forward([2, 5, 1], attention_mask=[1, 1, 0])
        o2 = brt2.forward([2, 5, 7], attention_mask=[1, 1, 0])
        check("bert attention_mask masked token alada",
              np.allclose(o1[:2], o2[:2], atol=1e-6) and
              not np.allclose(o1[2], o2[2]))
        brt2.close()

        # Qwen MoE + shared expert; unknown model_type refuse
        qt = {"model.embed_tokens.weight": f32(emb),
              "model.norm.weight": f32(np.ones(4)),
              "lm_head.weight": f32(head)}
        p = "model.layers.0."
        qt[p + "input_layernorm.weight"] = f32(np.ones(4))
        qt[p + "post_attention_layernorm.weight"] = \
            f32(np.ones(4))
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            qt[p + f"self_attn.{nm}.weight"] = \
                f32(np.zeros((4, 4)))
        qt[p + "mlp.gate.weight"] = f32(
            rng.normal(0, .3, (2, 4)))
        for e in range(2):
            for wnm, sh in (("gate_proj", (4, 4)),
                            ("up_proj", (4, 4)),
                            ("down_proj", (4, 4))):
                qt[p + f"mlp.experts.{e}.{wnm}.weight"] = f32(
                    rng.normal(0, .3, sh))
        for wnm in ("gate_proj", "up_proj", "down_proj"):
            qt[p + f"mlp.shared_expert.{wnm}.weight"] = f32(
                rng.normal(0, .3, (4, 4)))
        qt[p + "mlp.shared_expert_gate.weight"] = f32(
            rng.normal(0, .3, (1, 4)))
        qp = os.path.join(td, "qmoe.safetensors")
        write_st(qp, qt)
        qcfg = {"model_type": "qwen2_moe", "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2, "vocab_size": 8,
                "intermediate_size": 4, "num_experts": 2,
                "num_experts_per_tok": 2,
                "norm_topk_prob": True, "rms_norm_eps": 1e-6}
        json.dump(qcfg, open(os.path.join(td, "config.json"),
                             "w"))
        qrt = RH.HFRuntime(qp)
        check("qwen moe shared expert forward",
              np.isfinite(qrt.forward([2, 5])).all() and
              qrt.cfg["moe"]["shared_expert"])
        qrt.close()
        qcfg["model_type"] = "deepseek_v3"
        json.dump(qcfg, open(os.path.join(td, "config.json"),
                             "w"))
        rep = RH.runtime_summary(qp)
        check("unknown router semantics refuse",
              rep.get("skipped") and "router" in rep["reason"])

        # master integration: bert/moe runtime brief shape
        import weight_master as WM
        json.dump({"model_type": "mixtral", "hidden_size": 4,
                   "num_hidden_layers": 1,
                   "num_attention_heads": 2,
                   "num_key_value_heads": 2, "vocab_size": 8,
                   "intermediate_size": 4,
                   "num_local_experts": 2,
                   "num_experts_per_tok": 1,
                   "rms_norm_eps": 1e-6},
                  open(os.path.join(td, "config.json"), "w"))
        mrep = WM.runtime_summary(mp2, "safetensors")
        check("master runtime moe integration",
              not mrep.get("skipped") and
              mrep["config"]["moe"]["kind"] == "mixtral" and
              "memory" in mrep)

        # ---- refuses ----
        def refused(name, tensors, cfg=None):
            dd = os.path.join(td, name)
            os.makedirs(dd, exist_ok=True)
            pp = os.path.join(dd, "model.safetensors")
            write_st(pp, tensors)
            if cfg is not None:
                json.dump(cfg, open(os.path.join(
                    dd, "config.json"), "w"))
            rep = RH.runtime_summary(pp)
            check(f"refuse {name}",
                  rep.get("skipped") and rep.get("reason"))
            print("   karon:", rep["reason"][:110])

        refused("bert-incomplete",
                {"bert.embeddings.word_embeddings.weight":
                         f32(rng.normal(0, .1, (64, 32))),
                         "bert.encoder.layer.0.attention.self"
                         ".query.weight":
                         f32(rng.normal(0, .1, (32, 32)))})
        moe = llama_tensors(rng)
        moe["model.layers.0.mlp.experts.0.gate_proj.weight"] = \
            f32(np.zeros((64, 32)))
        refused("moe", moe, {"hidden_size": 32,
                             "num_attention_heads": 4})
        refused("cfgmismatch", llama_tensors(rng),
                {"hidden_size": 64, "num_attention_heads": 4})
        intt = llama_tensors(rng)
        intt["model.embed_tokens.weight"] = (
            "I8", np.zeros((64, 32), dtype=np.int8))
        refused("intdtype", intt, {"hidden_size": 32,
                                   "num_attention_heads": 4})
        refused("yarn", llama_tensors(rng),
                {"hidden_size": 32, "num_attention_heads": 4,
                 "rope_scaling": {"type": "yarn", "factor": 4}})
        miss = llama_tensors(rng)
        del miss["model.layers.1.mlp.down_proj.weight"]
        refused("missing", miss, {"hidden_size": 32,
                                  "num_attention_heads": 4})
        # seq/vocab guard
        try:
            rt.forward([999])
            ok = False
        except RH.Refuse:
            ok = True
        check("vocab baire id refuse", ok)
    print(f"\nALL PASS {len(PASS)}/{len(PASS)}")


if __name__ == "__main__":
    main()
