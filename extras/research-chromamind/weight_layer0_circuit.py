#!/usr/bin/env python3
"""Layer0 circuit deep-dive (Task G, boss order 2026-12-28).

Backup copy only, training touch na, promotion na. CPU 1 thread.
1. L0 head-wise patch (clean head output -> corrupt run, prompt
   position matro) + head zero-ablate, colour/copy/math pair e.
2. L0 MLP top channel runtime ablation (zero/scale, weight edit
   na) + bottom-channel control, probe NLL + generation.
3. QK/OV static decode L0 (RoPE relative-offset aware QK score,
   OV direct-logit approx; RMS denominator/bias ignore -- bola
   ache, approximation).
4. L0 downw rank-one edit candidate alpha sweep backup copy te:
   A) v942->v943 downw delta er top SVD component,
   B) ROME-style contrast key (formula hidden mean - chat/code)
      -> value (formula L0 residual_out last-prompt mean -
      chat/code), unit outer product.
   Probe NLL sob category + generation sample. Edited file
   alada save, original hash age-pore verify.

Usage:
  nice -n 19 ~/workspace/tools/tinyai-torch-venv/bin/python \
    kit/weight_layer0_circuit.py --json out.json
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
KIT_DIR = os.path.dirname(os.path.dirname(HERE))
TINYAI_DIR = os.environ.get("WEIGHT_EDITOR_TINYAI_DIR", os.path.dirname(KIT_DIR))
sys.path.insert(0, HERE)
sys.path.insert(0, KIT_DIR)
sys.path.insert(0, TINYAI_DIR)
sys.path.insert(0, os.path.join(TINYAI_DIR, "torch"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from model import BOS, EOS, PAD, SEP, BpeTokenizer, encode  # noqa: E402
from model_v2 import ChromaMindV2  # noqa: E402
from weight_activation import PATCH_PAIRS, target_nll, token_text  # noqa: E402
from weight_editor import PROBES, clone_model  # noqa: E402

torch.set_num_threads(1)
BASE = os.path.join(TINYAI_DIR, "weight-editor-experiments",
                    "backup-base-v943-step3000.ccai2")
SOURCE = os.path.join(TINYAI_DIR, "weight-editor-experiments",
                      "backup-source-v942-step5000.ccai2")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _r(x, nd=4):
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def _rms(x, w, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


@torch.no_grad()
def forward_int(model, ids, head_patch=None, head_zero=(),
                mlp_scale=None):
    """Intervened forward. head_patch {(layer,head): [T,hd] full
    replacement tensor (caller prompt-mask kore)}; head_zero
    {(layer,head)} sob position zero; mlp_scale {layer:
    (channel_list, factor)} hidden channel scale.
    Returns (logits, cap) cap e per-layer head_out [H,T,hd],
    mlp_hidden, residual_out, attn_w."""
    head_patch = head_patch or {}
    mlp_scale = mlp_scale or {}
    cfg, d, h = model.cfg, model.cfg.d_model, model.cfg.n_head
    hd = d // h
    t = ids.shape[1]
    x = model.tokEmb[ids]
    cap = {"layers": []}
    for li, blk in enumerate(model.layers):
        y = _rms(x, blk.rms1w)
        qkv = y @ blk.qkvw + blk.qkvb
        q, k, v = qkv.chunk(3, dim=-1)
        shp = (1, t, h, hd)
        q = model._rope(q.view(shp).transpose(1, 2))
        k = model._rope(k.view(shp).transpose(1, 2))
        v = v.view(shp).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool), 1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn_w = torch.softmax(scores.float(), dim=-1)
        att = (attn_w @ v)[0]                      # [H,T,hd]
        att = att.clone()
        for head in range(h):
            if (li, head) in head_zero:
                att[head] = 0
            if (li, head) in head_patch:
                att[head] = head_patch[(li, head)]
        attn_write = att.transpose(0, 1).reshape(1, t, d) \
            @ blk.projw + blk.projb
        x = x + attn_write
        y = _rms(x, blk.rms2w)
        hidden = F.silu(y @ blk.gatew) * (y @ blk.upw)
        if li in mlp_scale:
            chans, factor = mlp_scale[li]
            hidden = hidden.clone()
            hidden[0, :, chans] *= factor
        x = x + hidden @ blk.downw
        cap["layers"].append({
            "head_out": att.clone(), "attn_w": attn_w.clone(),
            "mlp_hidden": hidden.clone(),
            "residual_out": x.clone()})
    xf = _rms(x, model.finalRmsw)
    return xf @ model.tokEmb.T + model.headb, cap


def probe_nll_int(model, tok, **kw):
    out = {}
    for cat, items in PROBES.items():
        losses = []
        for prompt, target in items:
            p_ids = encode(prompt, tokenizer=tok)
            ids = encode(prompt, dsl=target, tokenizer=tok)
            logits, _ = forward_int(
                model, torch.tensor([ids]), **kw)
            losses.append(target_nll(logits, ids, len(p_ids)))
        out[cat] = _r(sum(losses) / len(losses))
    out["mean"] = _r(sum(out.values()) / len(out))
    return out


@torch.no_grad()
def generate_int(model, tok, prompt, max_new=60, **kw):
    from model import decode_dsl
    ids = encode(prompt, tokenizer=tok)
    out = []
    for _ in range(max_new):
        logits, _ = forward_int(model, torch.tensor([ids + out]),
                                **kw)
        row = logits[0, -1].clone()
        row[PAD] = row[BOS] = row[SEP] = -1e18
        nxt = int(row.argmax())
        if nxt == EOS:
            break
        out.append(nxt)
    return decode_dsl(out, tok)


GEN_PROMPTS = [
    "chat:hi",
    "code:teal canvas only, nothing else",
    "learn:digit copy: 57, 83",
    "chat:97+86?",
    "chat:68x9?",
    "learn:formula apply: 35 percent of 560 koto, steps shoho bolo",
    "learn:formula apply: lomba 44, chowra 36 rectangle er area koto, steps shoho bolo",
]


# ---------- 1. head patch / ablate ----------
def head_report(model, tok):
    rows = []
    for pair in PATCH_PAIRS:
        clean_ids = encode(pair["clean_prompt"], dsl=pair["target"],
                           tokenizer=tok)
        corrupt_ids = encode(pair["corrupt_prompt"],
                             dsl=pair["target"], tokenizer=tok)
        plen = len(encode(pair["clean_prompt"], tokenizer=tok))
        c_logits, c_cap = forward_int(model, torch.tensor([clean_ids]))
        x_logits, x_cap = forward_int(
            model, torch.tensor([corrupt_ids]))
        clean_nll = target_nll(c_logits, clean_ids, plen)
        corrupt_nll = target_nll(x_logits, corrupt_ids, plen)
        denom = corrupt_nll - clean_nll
        heads = []
        for head in range(model.cfg.n_head):
            # patch: corrupt head_out, prompt position clean diye
            repl = x_cap["layers"][0]["head_out"][head].clone()
            repl[:plen] = c_cap["layers"][0]["head_out"][head][:plen]
            p_logits, _ = forward_int(
                model, torch.tensor([corrupt_ids]),
                head_patch={(0, head): repl})
            p_nll = target_nll(p_logits, corrupt_ids, plen)
            # ablate: clean run e head zero (sob position)
            a_logits, _ = forward_int(
                model, torch.tensor([clean_ids]),
                head_zero={(0, head)})
            a_nll = target_nll(a_logits, clean_ids, plen)
            # empirical attention ei pair e (clean)
            aw = c_cap["layers"][0]["attn_w"][0, head]
            t = aw.shape[0]
            heads.append({
                "head": head,
                "patch_recovery": _r((corrupt_nll - p_nll) / denom),
                "patched_nll": _r(p_nll),
                "ablate_clean_nll": _r(a_nll),
                "ablate_delta": _r(a_nll - clean_nll),
                "attn_to_first": _r(aw[1:, 0].mean()),
                "attn_to_prev": _r(torch.stack(
                    [aw[i, i - 1] for i in range(1, t)]).mean()),
                "attn_to_self": _r(torch.stack(
                    [aw[i, i] for i in range(1, t)]).mean()),
                "head_out_norm_prompt": _r(
                    c_cap["layers"][0]["head_out"][head][:plen]
                    .norm(dim=-1).mean()),
            })
        # sob head eksathe patch = attn_write patch sanity
        all_patch = {}
        for head in range(model.cfg.n_head):
            repl = x_cap["layers"][0]["head_out"][head].clone()
            repl[:plen] = c_cap["layers"][0]["head_out"][head][:plen]
            all_patch[(0, head)] = repl
        ap_logits, _ = forward_int(model, torch.tensor([corrupt_ids]),
                                   head_patch=all_patch)
        ap_nll = target_nll(ap_logits, corrupt_ids, plen)
        rows.append({
            "pair": pair["name"], "clean_prompt": pair["clean_prompt"],
            "corrupt_prompt": pair["corrupt_prompt"],
            "target": pair["target"], "prompt_tokens": plen,
            "clean_nll": _r(clean_nll), "corrupt_nll": _r(corrupt_nll),
            "all_head_patch_recovery": _r(
                (corrupt_nll - ap_nll) / denom),
            "heads": heads})
    return rows


# ---------- 2. MLP channel ablation ----------
def channel_report(model, tok, base_nll):
    # top channel: math+copy probe prompt position e contribution
    # mean|hidden_c| * ||downw[c]||
    hiddens = []
    for cat in ("math", "copy"):
        for prompt, target in PROBES[cat]:
            ids = encode(prompt, tokenizer=tok)
            _, cap = forward_int(model, torch.tensor([ids]))
            hiddens.append(cap["layers"][0]["mlp_hidden"][0])
    hid = torch.cat(hiddens, 0)                       # [N,512]
    down_norm = model.layers[0].downw.detach().norm(dim=-1)
    contrib = hid.abs().mean(0) * down_norm
    order = torch.argsort(contrib, descending=True)
    top = [int(i) for i in order[:50]]
    bottom = [int(i) for i in order[-10:]]
    chan_info = [{
        "channel": int(i), "contrib": _r(contrib[i], 6),
        "mean_abs_hidden": _r(hid[:, i].abs().mean(), 6),
        "max_abs_hidden": _r(hid[:, i].abs().max()),
        "downw_row_norm": _r(down_norm[i]),
    } for i in order[:20]]
    variants = []
    specs = [(f"top{k}-zero", top[:k], 0.0) for k in (1, 5, 10, 20, 50)]
    specs += [("top10-scale0.5", top[:10], 0.5),
              ("top10-scale1.5", top[:10], 1.5),
              ("bottom10-zero-control", bottom, 0.0),
              ("bottom50-zero-control",
               [int(i) for i in order[-50:]], 0.0)]
    for name, chans, factor in specs:
        nll = probe_nll_int(model, tok,
                            mlp_scale={0: (chans, factor)})
        variants.append({
            "variant": name, "channels": chans, "factor": factor,
            "nll": nll,
            "delta": {c: _r(nll[c] - base_nll[c]) for c in nll}})
    gens = {}
    for name, chans, factor in [
            ("base", [], 1.0), ("top10-zero", top[:10], 0.0),
            ("top50-zero", top[:50], 0.0),
            ("bottom10-zero-control", bottom, 0.0)]:
        kw = {} if name == "base" else {
            "mlp_scale": {0: (chans, factor)}}
        gens[name] = {p: generate_int(model, tok, p, **kw)
                      for p in GEN_PROMPTS}
    return {"selection": "math+copy probe prompt position, "
            "contrib=mean|hidden|*||downw row||",
            "positions": int(hid.shape[0]),
            "top20": chan_info, "top50": top, "bottom10": bottom,
            "variants": variants, "generation": gens}


# ---------- 3. QK / OV static ----------
def rope_matrix(model, delta):
    hd = model.cfg.d_model // model.cfg.n_head
    # inv freq: rope_cos[1] = cos(inv), angle delta*inv
    inv = torch.acos(model.rope_cos[1].clamp(-1, 1))
    ang = delta * inv
    R = torch.zeros(hd, hd)
    for i in range(hd // 2):
        c, s = float(torch.cos(ang[i])), float(torch.sin(ang[i]))
        R[2 * i, 2 * i], R[2 * i, 2 * i + 1] = c, -s
        R[2 * i + 1, 2 * i], R[2 * i + 1, 2 * i + 1] = s, c
    return R


def qk_ov_report(model, tok):
    d, h = model.cfg.d_model, model.cfg.n_head
    hd = d // h
    blk = model.layers[0]
    E = model.tokEmb.detach().float()
    rms1 = blk.rms1w.detach().float()
    Er = E * rms1                       # approx: RMS denom ignore
    sample_texts = ["teal", "pink", "red", "canvas", "57", "97",
                    "86", "answer", "circle", "hi"]
    sample_ids = {}
    for txt in sample_texts:
        ids = tok.encode_text(txt)
        if ids:
            sample_ids[txt] = ids[0]
    heads = []
    for head in range(h):
        sl = slice(head * hd, (head + 1) * hd)
        Wq = blk.qkvw.detach().float()[:, sl]
        Wk = blk.qkvw.detach().float()[:, d + sl.start:d + sl.stop]
        Wv = blk.qkvw.detach().float()[:, 2 * d + sl.start:
                                       2 * d + sl.stop]
        Wo = blk.projw.detach().float()[sl, :]
        # QK
        Mqk = (Wq @ Wk.T) * rms1[:, None] * rms1[None, :]
        sv = torch.linalg.svdvals(Mqk)
        qk = {"frobenius": _r(Mqk.norm()),
              "top_singular": [_r(v) for v in sv[:3]],
              "effective_rank_entropy": _r(_eff_rank(sv))}
        for delta, label in ((0, "self_delta0"), (-1, "prev_delta-1"),
                             (-2, "delta-2"), (-5, "delta-5")):
            R = rope_matrix(model, delta)
            S = Er @ Wq @ R @ Wk.T @ Er.T / math.sqrt(hd)
            diag = S.diagonal()
            off = S[~torch.eye(S.shape[0], dtype=torch.bool)]
            qk[label] = {
                "diag_mean": _r(diag.mean()),
                "offdiag_mean": _r(off.mean()),
                "offdiag_std": _r(off.std()),
                "diag_z_vs_off": _r(
                    (diag.mean() - off.mean()) / off.std()),
                "bos_key_col_mean": _r(S[:, BOS].mean()),
                "sep_key_col_mean": _r(S[:, SEP].mean()),
            }
            # bias-only positional score: (R_t bq).(R_{t+delta} bk)
            # = bq^T R_delta bk, absolute position nirbhar na
            bq = blk.qkvb.detach().float()[sl]
            bk = blk.qkvb.detach().float()[d + sl.start:d + sl.stop]
            qk[label]["bias_position_score"] = _r(
                float(bq @ R @ bk) / math.sqrt(hd))
            if delta == -1:
                # prev-token: query token -> key token max pair
                flat = S.clone()
                flat.fill_diagonal_(-1e9)
                idx = int(flat.argmax())
                qi, ki = divmod(idx, S.shape[1])
                qk["prev_max_pair"] = {
                    "query": token_text(tok, qi),
                    "key_prev": token_text(tok, ki),
                    "score": _r(S[qi, ki])}
        # OV direct logit approx
        Mov = (Wv @ Wo) * rms1[:, None]
        L = Mov @ (model.finalRmsw.detach().float()[:, None]
                   * E.T)          # [in_d? no: Mov d x d, -> d x V]
        # L_input_token = Er @ L  [V,V]
        Lt = Er @ L
        diag = Lt.diagonal()
        off = Lt[~torch.eye(Lt.shape[0], dtype=torch.bool)]
        ov = {"frobenius": _r(Mov.norm()),
              "top_singular": [_r(v) for v in
                               torch.linalg.svdvals(Mov)[:3]],
              "direct_logit_diag_mean": _r(diag.mean()),
              "direct_logit_offdiag_mean": _r(off.mean()),
              "direct_logit_offdiag_std": _r(off.std()),
              "samples": {}}
        for txt, tid in sample_ids.items():
            row = Lt[tid]
            top = torch.topk(row, 5)
            bot = torch.topk(-row, 5)
            ov["samples"][txt] = {
                "token_id": tid, "self_logit": _r(row[tid]),
                "promote": [{"text": token_text(tok, int(i)),
                             "logit": _r(v)}
                            for v, i in zip(top.values, top.indices)],
                "suppress": [{"text": token_text(tok, int(i)),
                              "logit": _r(-v)}
                             for v, i in zip(bot.values, bot.indices)]}
        heads.append({"head": head, "qk": qk, "ov": ov,
                      "bias_norms": {
                          "q": _r(blk.qkvb.detach()[sl].norm()),
                          "k": _r(blk.qkvb.detach()
                                  [d + sl.start:d + sl.stop].norm()),
                          "v": _r(blk.qkvb.detach()
                                  [2 * d + sl.start:
                                   2 * d + sl.stop].norm())}})
    return {"approx_note": "RMS denominator + qkv/proj bias static "
            "score e ignore; RoPE relative delta exact rotation; "
            "OV finalRMS diag approx, porer layer ignore",
            "sample_token_ids": sample_ids, "heads": heads}


def _eff_rank(sv):
    p = sv / sv.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))


# ---------- 4. rank-one downw edit ----------
def rankone_report(model, tok, base_nll, out_dir):
    src = ChromaMindV2.load_ccai2(SOURCE)
    down = model.layers[0].downw.detach().float()
    delta = down - src.layers[0].downw.detach().float()
    U, S, Vt = torch.linalg.svd(delta, full_matrices=False)
    comp_a = S[0] * torch.outer(U[:, 0], Vt[0])   # top component
    # B: contrast key/value
    def mean_hidden_resid(cats):
        hs, rs = [], []
        for cat in cats:
            for prompt, _ in PROBES[cat]:
                ids = encode(prompt, tokenizer=tok)
                _, cap = forward_int(model, torch.tensor([ids]))
                hs.append(cap["layers"][0]["mlp_hidden"][0].mean(0))
                rs.append(cap["layers"][0]["residual_out"][0][-1])
        return torch.stack(hs).mean(0), torch.stack(rs).mean(0)
    fh, fr = mean_hidden_resid(("formula", "math"))
    ch, cr = mean_hidden_resid(("chat", "code"))
    key = fh - ch
    val = fr - cr
    comp_b = torch.outer(key / key.norm(), val / val.norm())
    cands = {
        "A_delta_top_svd": {
            "matrix": comp_a,
            "design": "v942->v943 L0 downw delta er top SVD "
                      "component; alpha>0 training direction "
                      "extrapolate, alpha<0 purano dike",
            "alphas": [-1.0, -0.3, -0.1, 0.1, 0.3, 1.0],
            "delta_frobenius": _r(delta.norm()),
            "top_singular": _r(S[0]),
            "top_singular_share_energy": _r(
                float(S[0] ** 2 / (S ** 2).sum())),
            "singular_top5": [_r(v) for v in S[:5]],
        },
        "B_rome_contrast": {
            "matrix": comp_b,
            "design": "key=formula+math L0 hidden mean - chat+code, "
                      "value=formula+math L0 residual_out last "
                      "prompt mean - chat+code; unit outer, "
                      "alpha = Frobenius size",
            "alphas": [-0.3, -0.1, -0.03, 0.03, 0.1, 0.3, 1.0, 2.0],
            "key_norm_before_unit": _r(key.norm()),
            "value_norm_before_unit": _r(val.norm()),
            "key_top_channels": [
                int(i) for i in torch.argsort(
                    key.abs(), descending=True)[:10]],
        },
    }
    out = {"downw_frobenius": _r(down.norm()),
           "downw_shape": list(down.shape), "candidates": {}}
    for name, cand in cands.items():
        rows = []
        for alpha in cand["alphas"]:
            m2 = clone_model(model)
            with torch.no_grad():
                m2.layers[0].downw.add_(
                    alpha * cand["matrix"].to(
                        m2.layers[0].downw.dtype))
            nll = probe_nll_int(m2, tok)
            rows.append({"alpha": alpha, "nll": nll, "delta": {
                c: _r(nll[c] - base_nll[c]) for c in nll}})
            del m2
        best = min(rows, key=lambda r: r["nll"]["mean"])
        # best alpha edited copy save + generation
        m2 = clone_model(model)
        with torch.no_grad():
            m2.layers[0].downw.add_(
                best["alpha"] * cand["matrix"].to(
                    m2.layers[0].downw.dtype))
        path = os.path.join(
            out_dir, f"layer0-rankone-{name}-a{best['alpha']}.ccai2")
        m2.save_ccai2(path)
        gens = {p: generate_int(m2, tok, p) for p in GEN_PROMPTS}
        entry = {k: v for k, v in cand.items() if k != "matrix"}
        entry.update({"sweep": rows, "best_alpha_by_mean_nll":
                      best["alpha"], "saved_copy": path,
                      "saved_sha256": sha256(path),
                      "generation_best": gens})
        out["candidates"][name] = entry
        del m2
    out["generation_base"] = {p: generate_int(model, tok, p)
                              for p in GEN_PROMPTS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--ckpt", default=BASE)
    args = ap.parse_args()
    before = sha256(args.ckpt)
    src_before = sha256(SOURCE)
    model = ChromaMindV2.load_ccai2(args.ckpt)
    tok = BpeTokenizer.load(model.cfg.vocab)
    base_nll = probe_nll_int(model, tok)
    print("base_nll", base_nll, flush=True)
    report = {
        "schema": "chromamind.weight-layer0-circuit/1",
        "checkpoint_copy": args.ckpt, "sha256_before": before,
        "source_copy": SOURCE, "source_sha256_before": src_before,
        "params": model.param_count(),
        "config": {"d": model.cfg.d_model, "L": model.cfg.n_layer,
                   "H": model.cfg.n_head, "mlp": model.cfg.mlp,
                   "ctx": model.cfg.ctx, "vocab": model.cfg.vocab},
        "base_probe_nll": base_nll,
        "head_patch_ablate": head_report(model, tok),
        "mlp_channel_ablation": channel_report(model, tok, base_nll),
        "qk_ov_static": qk_ov_report(model, tok),
        "rankone_downw": rankone_report(
            model, tok, base_nll,
            os.path.join(TINYAI_DIR, "weight-editor-experiments")),
    }
    report["sha256_after"] = sha256(args.ckpt)
    report["source_sha256_after"] = sha256(SOURCE)
    report["original_unchanged"] = (
        before == report["sha256_after"]
        and src_before == report["source_sha256_after"])
    assert report["original_unchanged"]
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print("json", args.json, "unchanged", report["original_unchanged"])
    for r in report["head_patch_ablate"]:
        print(r["pair"], "patch_rec",
              [h["patch_recovery"] for h in r["heads"]],
              "ablate_delta", [h["ablate_delta"] for h in r["heads"]])
    for v in report["mlp_channel_ablation"]["variants"]:
        print(v["variant"], v["delta"])
    for name, c in report["rankone_downw"]["candidates"].items():
        print(name, [(s["alpha"], s["delta"]["mean"],
                      s["delta"]["formula"]) for s in c["sweep"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
