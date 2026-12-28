#!/usr/bin/env python3
"""Activation capture + logit lens + activation patching adapter.

Task E (boss order 2026-12-28): weight meaning er runtime ongsho.
weight_meaning.py passive number pattern dey; ei module model
CHALIYE dekhe kon layer/channel kokhon jole:

- forward_capture(): model_v2 forward er hubehu punorlikhon
  (parity test: logits model(seq) er sathe max-diff ~0), majhkhane
  prottek site capture: embed, residual_in, attn_write (proj out
  + bias), residual_mid, gate_pre, silu(gate), up, mlp_hidden
  (silu(gate)*up), mlp_write (down out), residual_out, attention
  weight (manual softmax, SDPA r bodle -- same math).
- activation stats: per layer/site mean|r|ms/max, near-zero frac,
  per-channel mean-abs -> top channel, dead channel (max abs
  threshold er niche), gate saturated-off frac (gate_pre < -5),
  category onujayi top MLP channel + overlap (Jaccard).
- logit lens: prottek layer er residual_out (ar embed) e finalRMS
  + tied tokEmb + headb lagiye top token. HONEST: early layer er
  top token = direction hint matro, model er siddhanto na; lens
  final norm/head dhore ney jeta early layer er jonno trained na.
- activation patching: clean vs corrupt prompt pair, corrupt run e
  clean er activation (sudhu prompt position e) ek layer/site e
  bosiye clean target NLL recovery map. Kon layer e fact/copy
  binding bohon kore tar causal proman (correlation na).

Safety: checkpoint sudhu pora hoy, hash age-pore verify; edit/
training/promotion kichui na. CPU halka: 1 thread default.

Usage (torch venv lagbe, system python3 te torch nai):
  nice -n 19 ~/workspace/tools/tinyai-torch-venv/bin/python \
      kit/weight_activation.py --ckpt COPY.ccai2 \
      --json out.json --md out.md
"""
import argparse
import hashlib
import json
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

KIT_DIR = os.path.dirname(os.path.abspath(__file__))
TINYAI_DIR = os.environ.get("WEIGHT_EDITOR_TINYAI_DIR", os.path.dirname(KIT_DIR))
sys.path.insert(0, KIT_DIR)
sys.path.insert(0, TINYAI_DIR)
sys.path.insert(0, os.path.join(TINYAI_DIR, "torch"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from model import BOS, EOS, PAD, SEP, BpeTokenizer, encode  # noqa: E402
from model_v2 import ChromaMindV2, generate_v2  # noqa: E402
from weight_editor import PROBES  # noqa: E402

torch.set_num_threads(1)

SITES = ("residual_in", "attn_write", "residual_mid", "gate_pre",
         "silu_gate", "up", "mlp_hidden", "mlp_write",
         "residual_out")
PATCH_SITES = ("residual_out", "attn_write", "mlp_write",
               "mlp_hidden")
DEAD_MAX_ABS = 1e-3      # channel er sob activation ei niche = dead
NEAR_ZERO = 1e-3
GATE_OFF = -5.0          # silu(-5) ~= 0.033, pray bondho


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _r(x, nd=6):
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def _rms(x, w, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


@torch.no_grad()
def forward_capture(model, ids, patch=None):
    """ids: [1,T] long. patch: {(layer, site): tensor [1,T,C]} --
    oi site er activation oi tensor diye replace (shape mile hobe;
    position mask patch tensor bananor somoy caller kore).

    Returns (logits [1,T,V], cap) jekhane cap = {
      'embed': [1,T,d],
      'layers': [ {site: tensor, 'attn_w': [1,H,T,T]}, ... ],
      'final_normed': [1,T,d]}"""
    patch = patch or {}
    cfg, d, h = model.cfg, model.cfg.d_model, model.cfg.n_head
    hd = d // h
    t = ids.shape[1]
    x = model.tokEmb[ids]
    cap = {"embed": x.clone(), "layers": []}
    for li, blk in enumerate(model.layers):
        lc = {"residual_in": x.clone()}
        y = _rms(x, blk.rms1w)
        qkv = y @ blk.qkvw + blk.qkvb
        q, k, v = qkv.chunk(3, dim=-1)
        shp = (ids.shape[0], t, h, hd)
        q = model._rope(q.view(shp).transpose(1, 2))
        k = model._rope(k.view(shp).transpose(1, 2))
        v = v.view(shp).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool), 1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn_w = torch.softmax(scores.float(), dim=-1)
        att = attn_w @ v
        attn_write = att.transpose(1, 2).reshape(
            ids.shape[0], t, d) @ blk.projw + blk.projb
        if (li, "attn_write") in patch:
            attn_write = patch[(li, "attn_write")]
        lc["attn_w"] = attn_w
        lc["attn_write"] = attn_write.clone()
        x = x + attn_write
        lc["residual_mid"] = x.clone()
        y = _rms(x, blk.rms2w)
        gate_pre = y @ blk.gatew
        silu_gate = F.silu(gate_pre)
        up = y @ blk.upw
        hidden = silu_gate * up
        if (li, "mlp_hidden") in patch:
            hidden = patch[(li, "mlp_hidden")]
        mlp_write = hidden @ blk.downw
        if (li, "mlp_write") in patch:
            mlp_write = patch[(li, "mlp_write")]
        lc["gate_pre"] = gate_pre.clone()
        lc["silu_gate"] = silu_gate.clone()
        lc["up"] = up.clone()
        lc["mlp_hidden"] = hidden.clone()
        lc["mlp_write"] = mlp_write.clone()
        x = x + mlp_write
        if (li, "residual_out") in patch:
            x = patch[(li, "residual_out")]
        lc["residual_out"] = x.clone()
        cap["layers"].append(lc)
    xf = _rms(x, model.finalRmsw)
    cap["final_normed"] = xf.clone()
    logits = xf @ model.tokEmb.T + model.headb
    return logits, cap


def parity_check(model, ids):
    """Capture forward vs asol model forward: max |logit diff|."""
    with torch.no_grad():
        ref = model(ids)
    got, _ = forward_capture(model, ids)
    return float((ref - got).abs().max())


# ---------------- stats ----------------

def channel_stats(mat):
    """mat [N, C] -> per-channel mean-abs, max-abs, dead list."""
    mean_abs = mat.abs().mean(0)
    max_abs = mat.abs().amax(0)
    dead = [int(i) for i in range(mat.shape[1])
            if float(max_abs[i]) < DEAD_MAX_ABS]
    order = torch.argsort(mean_abs, descending=True)
    return mean_abs, max_abs, dead, order


def site_stats(mat):
    """mat [N, C] activation -> summary + top/dead channel."""
    mean_abs, max_abs, dead, order = channel_stats(mat)
    top = [{"channel": int(i), "mean_abs": _r(mean_abs[i]),
            "max_abs": _r(max_abs[i])} for i in order[:8]]
    return {
        "mean": _r(mat.mean()), "std": _r(mat.std()),
        "mean_abs": _r(mat.abs().mean()),
        "rms": _r(mat.pow(2).mean().sqrt()),
        "max_abs": _r(mat.abs().max()),
        "near_zero_frac": _r((mat.abs() < NEAR_ZERO).float().mean()),
        "channels": int(mat.shape[1]),
        "dead_channels": dead,
        "dead_count": len(dead),
        "top_channels": top,
    }


def collect_probe_activations(model, tok):
    """PROBES er prottek (prompt,target) teacher-forcing run.
    Returns (per_layer_site_mat, per_cat_mlp_hidden, rows) jekhane
    mat gulo [mot position, C] kore jora."""
    mats = {}          # (layer, site) -> list of [T,C]
    cat_hidden = {}    # (cat, layer) -> list of [T,mlp]
    embed_mats = []
    attn_rows = []     # (layer, head, entropy, maxw, bos, prev, self)
    rows = []
    for cat, items in PROBES.items():
        for prompt, target in items:
            ids_list = encode(prompt, dsl=target, tokenizer=tok)
            ids = torch.tensor([ids_list], dtype=torch.long)
            logits, cap = forward_capture(model, ids)
            embed_mats.append(cap["embed"][0])
            for li, lc in enumerate(cap["layers"]):
                for site in SITES:
                    mats.setdefault((li, site), []).append(lc[site][0])
                cat_hidden.setdefault((cat, li), []).append(
                    lc["mlp_hidden"][0])
                aw = lc["attn_w"][0]           # [H,T,T]
                t = aw.shape[-1]
                ent = -(aw.clamp_min(1e-12).log() * aw).sum(-1)
                for head in range(aw.shape[0]):
                    # position 0 bad (ekta-i key, entropy 0)
                    e = ent[head, 1:]
                    attn_rows.append({
                        "layer": li, "head": head,
                        "entropy_mean": _r(e.mean()),
                        "entropy_max_possible": _r(
                            math.log(max(t, 2))),
                        "max_weight_mean": _r(
                            aw[head, 1:].amax(-1).mean()),
                        "to_first_mean": _r(aw[head, 1:, 0].mean()),
                        "to_prev_mean": _r(torch.stack(
                            [aw[head, i, i - 1]
                             for i in range(1, t)]).mean()),
                        "to_self_mean": _r(torch.stack(
                            [aw[head, i, i]
                             for i in range(1, t)]).mean()),
                    })
            rows.append({"category": cat, "prompt": prompt,
                         "target": target,
                         "tokens": len(ids_list)})
    joined = {k: torch.cat(v, 0) for k, v in mats.items()}
    joined_cat = {k: torch.cat(v, 0) for k, v in cat_hidden.items()}
    return joined, joined_cat, torch.cat(embed_mats, 0), attn_rows, rows


def activation_report(model, tok):
    mats, cat_hidden, embed, attn_rows, rows = \
        collect_probe_activations(model, tok)
    n_layer = model.cfg.n_layer
    layers = []
    for li in range(n_layer):
        entry = {"layer": li, "sites": {}}
        for site in SITES:
            entry["sites"][site] = site_stats(mats[(li, site)])
        gate = mats[(li, "gate_pre")]
        entry["gate_off_frac"] = _r((gate < GATE_OFF).float().mean())
        entry["gate_strong_on_frac"] = _r((gate > 2).float().mean())
        # residual growth + write ratio (per-position norm mean)
        def pnorm(site):
            return mats[(li, site)].norm(dim=-1).mean()
        entry["residual_norm_in"] = _r(pnorm("residual_in"))
        entry["residual_norm_mid"] = _r(pnorm("residual_mid"))
        entry["residual_norm_out"] = _r(pnorm("residual_out"))
        entry["attn_write_over_residual"] = _r(
            pnorm("attn_write") / pnorm("residual_in"))
        entry["mlp_write_over_residual"] = _r(
            pnorm("mlp_write") / pnorm("residual_mid"))
        rin, rout = mats[(li, "residual_in")], mats[(li, "residual_out")]
        cos = F.cosine_similarity(rin, rout, dim=-1)
        entry["residual_cos_in_out_mean"] = _r(cos.mean())
        layers.append(entry)
    # category top MLP channels + overlap
    cat_top = {}
    for cat in PROBES:
        cat_top[cat] = {}
        for li in range(n_layer):
            mean_abs = cat_hidden[(cat, li)].abs().mean(0)
            order = torch.argsort(mean_abs, descending=True)
            cat_top[cat][str(li)] = [
                {"channel": int(i), "mean_abs": _r(mean_abs[i])}
                for i in order[:10]]
    overlap = {}
    cats = list(PROBES)
    for li in range(n_layer):
        sets = {c: {r["channel"] for r in cat_top[c][str(li)]}
                for c in cats}
        pairs = {}
        for i, a in enumerate(cats):
            for b in cats[i + 1:]:
                u = sets[a] | sets[b]
                pairs[f"{a}~{b}"] = _r(
                    len(sets[a] & sets[b]) / max(len(u), 1), 3)
        overlap[str(li)] = pairs
    # attention aggregate per layer/head over probes
    attn_agg = {}
    for r in attn_rows:
        key = (r["layer"], r["head"])
        attn_agg.setdefault(key, []).append(r)
    attn = []
    for (li, head), rs in sorted(attn_agg.items()):
        agg = {"layer": li, "head": head, "probes": len(rs)}
        for k in ("entropy_mean", "max_weight_mean", "to_first_mean",
                  "to_prev_mean", "to_self_mean"):
            agg[k] = _r(sum(r[k] for r in rs) / len(rs))
        attn.append(agg)
    return {
        "probe_rows": rows,
        "total_positions": int(embed.shape[0]),
        "embed": site_stats(embed),
        "layers": layers,
        "category_top_mlp_channels": cat_top,
        "category_top10_jaccard": overlap,
        "attention": attn,
    }


# ---------------- logit lens ----------------

def token_text(tok, tid):
    if tid == PAD:
        return "<PAD>"
    if tid == BOS:
        return "<BOS>"
    if tid == SEP:
        return "<SEP>"
    if tid == EOS:
        return "<EOS>"
    return tok.decode_ids([tid])


@torch.no_grad()
def logit_lens(model, tok, prompt, topk=5):
    """Prompt run; prottek position e embed + prottek layer er
    residual_out theke lens top token. Sesh position bistarito,
    baki position top1 matro (JSON halka rakha)."""
    ids_list = encode(prompt, tokenizer=tok)
    ids = torch.tensor([ids_list], dtype=torch.long)
    logits, cap = forward_capture(model, ids)
    stages = [("embed", cap["embed"])] + [
        (f"layer{li}", lc["residual_out"])
        for li, lc in enumerate(cap["layers"])]
    # asol model er next-token (sesh position) + tar prob/rank
    final_lp = torch.log_softmax(logits[0, -1].float(), -1)
    greedy = int(logits[0, -1].argmax())
    lens_rows = []
    for name, resid in stages:
        xf = _rms(resid, model.finalRmsw)
        lg = (xf @ model.tokEmb.T + model.headb)[0]
        lp = torch.log_softmax(lg.float(), -1)
        top = torch.topk(lp[-1], topk)
        rank = int((lp[-1] > lp[-1, greedy]).sum()) + 1
        lens_rows.append({
            "stage": name,
            "last_pos_top": [
                {"token_id": int(i), "text": token_text(tok, int(i)),
                 "prob": _r(math.exp(float(v)), 4)}
                for v, i in zip(top.values, top.indices)],
            "greedy_token_prob": _r(math.exp(float(lp[-1, greedy])), 6),
            "greedy_token_rank": rank,
            "top1_per_position": [
                token_text(tok, int(i)) for i in lg.argmax(-1)],
        })
    return {
        "prompt": prompt,
        "tokens": [token_text(tok, i) for i in ids_list],
        "token_ids": ids_list,
        "greedy_next": {"token_id": greedy,
                        "text": token_text(tok, greedy),
                        "prob": _r(math.exp(float(final_lp[greedy])), 4)},
        "stages": lens_rows,
    }


# ---------------- activation patching ----------------

def target_nll(logits, ids_list, prompt_len):
    """Target token gulor (prompt_len theke sesh) teacher NLL."""
    ids = torch.tensor([ids_list], dtype=torch.long)
    lp = torch.log_softmax(logits[0].float(), -1)
    start = prompt_len - 1
    nll = -lp[start:-1].gather(
        -1, ids[0, start + 1:].unsqueeze(-1)).mean()
    return float(nll)


PATCH_PAIRS = [
    {
        "name": "digit_copy",
        "clean_prompt": "learn:digit copy: 57, 83",
        "corrupt_prompt": "learn:digit copy: 42, 19",
        "target": "57, 83",
        "note": "copy binding: prompt er digit answer e ana",
    },
    {
        "name": "math_digit",
        "clean_prompt": "chat:97+86?",
        # 86/85 ek-i token count (46 hole BPE length bodle jay)
        "corrupt_prompt": "chat:97+85?",
        "target": "97+86: ones 7+6=13, write 3 carry 1; tens "
                  "9+8+1=18, write 8 carry 1; hundreds 0+0+1=1; "
                  "= 183; answer 183",
        "note": "math operand binding: 86 vs 85, answer 183",
    },
    {
        "name": "colour_code",
        # teal/pink duitai 2 token (red/green length mile na)
        "clean_prompt": "code:teal canvas only, nothing else",
        "corrupt_prompt": "code:pink canvas only, nothing else",
        "target": "canvas 512 512 #00897B",
        "note": "colour binding: teal #00897B vs pink",
    },
]


@torch.no_grad()
def patching_report(model, tok):
    out = []
    for pair in PATCH_PAIRS:
        clean_ids = encode(pair["clean_prompt"], dsl=pair["target"],
                           tokenizer=tok)
        corrupt_ids = encode(pair["corrupt_prompt"],
                             dsl=pair["target"], tokenizer=tok)
        clean_plen = len(encode(pair["clean_prompt"], tokenizer=tok))
        corrupt_plen = len(encode(pair["corrupt_prompt"],
                                  tokenizer=tok))
        row = dict(pair)
        row["clean_tokens"] = len(clean_ids)
        row["corrupt_tokens"] = len(corrupt_ids)
        row["prompt_tokens_clean"] = clean_plen
        row["prompt_tokens_corrupt"] = corrupt_plen
        if len(clean_ids) != len(corrupt_ids) or \
                clean_plen != corrupt_plen:
            row["skipped"] = ("token length mile nai, position "
                              "alignment hobe na -- patch kori nai")
            out.append(row)
            continue
        c_logits, c_cap = forward_capture(
            model, torch.tensor([clean_ids]))
        x_logits, x_cap = forward_capture(
            model, torch.tensor([corrupt_ids]))
        clean_nll = target_nll(c_logits, clean_ids, clean_plen)
        corrupt_nll = target_nll(x_logits, corrupt_ids, corrupt_plen)
        row["clean_nll"] = _r(clean_nll, 4)
        row["corrupt_nll"] = _r(corrupt_nll, 4)
        denom = corrupt_nll - clean_nll
        patches = []
        for li in range(model.cfg.n_layer):
            for site in PATCH_SITES:
                src = c_cap["layers"][li][site].clone()
                dst = x_cap["layers"][li][site].clone()
                # sudhu prompt position patch: target position
                # patch korle teacher-forcing leakage hoto
                dst[0, :clean_plen] = src[0, :clean_plen]
                p_logits, _ = forward_capture(
                    model, torch.tensor([corrupt_ids]),
                    patch={(li, site): dst})
                p_nll = target_nll(p_logits, corrupt_ids,
                                   corrupt_plen)
                patches.append({
                    "layer": li, "site": site,
                    "patched_nll": _r(p_nll, 4),
                    "recovery_frac": _r(
                        (corrupt_nll - p_nll) / denom, 4)
                    if abs(denom) > 1e-9 else None,
                })
        row["patches"] = patches
        row["best"] = max(patches,
                          key=lambda r: r["recovery_frac"] or -9)
        out.append(row)
    return out


@torch.no_grad()
def generation_compare(model, tok, max_new=60):
    rows = []
    for cat, items in PROBES.items():
        for prompt, target in items:
            text, _, hit = generate_v2(model, prompt, tokenizer=tok,
                                       max_new=max_new)
            rows.append({"category": cat, "prompt": prompt,
                         "target": target, "output": text,
                         "eos": bool(hit)})
    return rows


def full_report(ckpt):
    before = sha256(ckpt)
    model = ChromaMindV2.load_ccai2(ckpt)
    tok = BpeTokenizer.load(model.cfg.vocab)
    probe_ids = torch.tensor(
        [encode("chat:97+86?", tokenizer=tok)], dtype=torch.long)
    report = {
        "schema": "chromamind.weight-activation/1",
        "checkpoint": ckpt,
        "sha256_before": before,
        "config": {"d_model": model.cfg.d_model,
                   "n_layer": model.cfg.n_layer,
                   "n_head": model.cfg.n_head, "ctx": model.cfg.ctx,
                   "vocab": model.cfg.vocab, "mlp": model.cfg.mlp},
        "params": model.param_count(),
        "parity_max_logit_diff": parity_check(model, probe_ids),
        "dead_threshold_max_abs": DEAD_MAX_ABS,
        "gate_off_threshold": GATE_OFF,
        "activation": activation_report(model, tok),
        "logit_lens": [
            logit_lens(model, tok, p) for p in (
                "chat:hi",
                "code:red circle on blue canvas",
                "chat:97+86?")],
        "patching": patching_report(model, tok),
        "generation": generation_compare(model, tok),
    }
    report["sha256_after"] = sha256(ckpt)
    report["original_unchanged"] = (
        report["sha256_before"] == report["sha256_after"])
    assert report["original_unchanged"], "CHECKPOINT BODLE GECHE"
    return report


def render_md(report):
    cfg = report["config"]
    L = [f"# Activation capture + logit lens — "
         f"{os.path.basename(report['checkpoint'])}", "",
         f"- Params **{report['params']:,}** d{cfg['d_model']} "
         f"L{cfg['n_layer']} H{cfg['n_head']} mlp{cfg['mlp']} "
         f"ctx{cfg['ctx']} vocab{cfg['vocab']}",
         f"- sha256 `{report['sha256_before']}` unchanged: "
         f"{report['original_unchanged']}",
         f"- Capture parity max |logit diff| vs model forward: "
         f"{report['parity_max_logit_diff']:.2e}", ""]
    act = report["activation"]
    L += [f"## Activation (PROBES 15 prompt+target, "
          f"{act['total_positions']} position)", "",
          "| Layer | resid norm in->out | attn write/resid | "
          "mlp write/resid | cos in-out | gate off% | "
          "mlp_hidden dead | top mlp channel |",
          "|---|---|---|---|---|---|---|---|"]
    for e in act["layers"]:
        hid = e["sites"]["mlp_hidden"]
        top = hid["top_channels"][0]
        L.append(
            f"| {e['layer']} | {e['residual_norm_in']}->"
            f"{e['residual_norm_out']} | "
            f"{e['attn_write_over_residual']} | "
            f"{e['mlp_write_over_residual']} | "
            f"{e['residual_cos_in_out_mean']} | "
            f"{round(100 * e['gate_off_frac'], 1)} | "
            f"{hid['dead_count']}/{hid['channels']} | "
            f"ch{top['channel']} mean_abs {top['mean_abs']} |")
    L += ["", "## Attention (probe average)", "",
          "| Layer.Head | entropy | max weight | to first | "
          "to prev | to self |", "|---|---|---|---|---|---|"]
    for a in act["attention"]:
        L.append(f"| {a['layer']}.{a['head']} | {a['entropy_mean']} "
                 f"| {a['max_weight_mean']} | {a['to_first_mean']} "
                 f"| {a['to_prev_mean']} | {a['to_self_mean']} |")
    L += ["", "## Logit lens (sesh position, top token)", ""]
    for lens in report["logit_lens"]:
        L.append(f"### `{lens['prompt']}` -> greedy "
                 f"`{lens['greedy_next']['text']}` "
                 f"(p={lens['greedy_next']['prob']})")
        for s in lens["stages"]:
            top = ", ".join(
                f"`{t['text']}` {t['prob']}"
                for t in s["last_pos_top"][:3])
            L.append(f"- {s['stage']}: {top} | greedy rank "
                     f"{s['greedy_token_rank']} "
                     f"p={s['greedy_token_prob']}")
        L.append("")
    L += ["## Activation patching (prompt position matro)", ""]
    for p in report["patching"]:
        if "skipped" in p:
            L.append(f"- {p['name']}: SKIP {p['skipped']}")
            continue
        L.append(f"### {p['name']}: clean NLL {p['clean_nll']} "
                 f"corrupt {p['corrupt_nll']} best "
                 f"layer{p['best']['layer']}.{p['best']['site']} "
                 f"recovery {p['best']['recovery_frac']}")
        for site in PATCH_SITES:
            vals = " ".join(
                f"L{r['layer']}={r['recovery_frac']}"
                for r in p["patches"] if r["site"] == site)
            L.append(f"- {site}: {vals}")
    L += ["", "## Generation (greedy)", ""]
    for g in report["generation"]:
        L.append(f"- [{g['category']}] `{g['prompt'][:60]}` -> "
                 f"`{g['output'][:80]}`")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    report = full_report(args.ckpt)
    print(f"params {report['params']:,} parity "
          f"{report['parity_max_logit_diff']:.2e} unchanged "
          f"{report['original_unchanged']}")
    for p in report["patching"]:
        if "best" in p:
            print(f"patch {p['name']} clean {p['clean_nll']} "
                  f"corrupt {p['corrupt_nll']} best "
                  f"L{p['best']['layer']}.{p['best']['site']} "
                  f"recovery {p['best']['recovery_frac']}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
        print("json", args.json)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(render_md(report))
        print("md", args.md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
