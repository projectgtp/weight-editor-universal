#!/usr/bin/env python3
"""Mapping Atlas -- systematic brain mapping, evidence-graded.

Boss order 2026-12-28: 'Amader akhon mapping discover korte hobe.'
Ager map Layer0/L2 ghono chilo; ei script sob layer soman bhabe map kore:

- 6 layer x 6 head ABLATION (head zero) category onujayi NLL delta
- 6x6 head PATCHING (clean->corrupt pair, prompt position) recovery
- prottek layer MLP channel group ablation: top10/top50 vs bottom50 control
- layer attn_write/mlp_write zero ablation
- residual stream: PCA direction, category centroid cosine (correlation)
- embedding/head token cluster: k-means tokEmb (correlation, label na)
- logit lens decision map category onujayi

Prottek atlas entry: evidence type (causal_ablate / causal_patch /
correlation), effect, control, confidence. Fake word/fact label NA --
functional hint sudhu jekhane causal effect control er cheye boro.

Universal method: intervention forward adapter pattern (head_zero,
head_patch, mlp_zero, write_zero) -- onno architecture e adapter
likhle ek-i atlas schema. Ekhon CCAI student adapter proof.

Safety: checkpoint sudhu pora, hash age-pore; CPU 1 thread nice.
Usage: nice -n 19 <torch-venv>/python kit/weight_mapping.py \
  --ckpt COPY.ccai2 --json atlas.json --md atlas.md
"""
import argparse, hashlib, json, math, os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
KIT_DIR = os.path.dirname(os.path.dirname(HERE))
TINYAI_DIR = os.environ.get("WEIGHT_EDITOR_TINYAI_DIR", os.path.dirname(KIT_DIR))
sys.path.insert(0, HERE); sys.path.insert(0, KIT_DIR); sys.path.insert(0, TINYAI_DIR)
sys.path.insert(0, os.path.join(TINYAI_DIR, "torch"))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from model import BpeTokenizer, encode  # noqa: E402
from model_v2 import ChromaMindV2  # noqa: E402
from weight_activation import _rms, target_nll, token_text, sha256, _r  # noqa: E402
from weight_editor import PROBES  # noqa: E402
torch.set_num_threads(1)

# 2 probe/category (CPU halka) + colour alada category
ATLAS_PROBES = {c: items[:2] for c, items in PROBES.items()}
ATLAS_PROBES["colour"] = [
    ("code:teal canvas only, nothing else", "canvas 512 512 #00897B"),
    ("code:draw a human, coral shirt, teal pants, arms down, pink background",
     "canvas 512 512 #EC407A"),
]
CATS = list(ATLAS_PROBES)

# clean/corrupt same token-length pair, category proti ekta
PATCH_PAIRS = [
    ("chat", "chat:how is your day", "chat:how is your night",
     "I am doing well, thanks! And you?"),
    ("code", "code:teal canvas only, nothing else",
     "code:pink canvas only, nothing else", "canvas 512 512 #00897B"),
    ("colour", "code:teal canvas only, nothing else",
     "code:pink canvas only, nothing else", "canvas 512 512 #00897B"),
    ("math", "chat:97+86?", "chat:97+85?",
     "97+86: ones 7+6=13, write 3 carry 1; tens 9+8+1=18, write 8 "
     "carry 1; hundreds 0+0+1=1; = 183; answer 183"),
    ("formula", "learn:formula apply: 35 percent of 560 koto, steps shoho bolo",
     "learn:formula apply: 35 percent of 570 koto, steps shoho bolo",
     "35 percent of 560: 560x35=19600; 19600/100=196; 35 percent of 560 = 196"),
    ("copy", "learn:digit copy: 57, 83", "learn:digit copy: 42, 19", "57, 83"),
]


@torch.no_grad()
def forward_map(model, ids, head_zero=(), head_patch=None,
                mlp_zero=None, write_zero=()):
    """Intervention forward. head_patch {(l,h): att slice [1,T,hd]
    prompt-position masked by caller}; mlp_zero {l: [channels]};
    write_zero {(l,'attn'|'mlp')}. Returns logits, cap."""
    head_patch = head_patch or {}; mlp_zero = mlp_zero or {}
    cfg, d, h = model.cfg, model.cfg.d_model, model.cfg.n_head
    hd, t = d // h, ids.shape[1]
    x = model.tokEmb[ids]
    cap = {"embed": x.clone(), "layers": []}
    for li, blk in enumerate(model.layers):
        lc = {"residual_in": x.clone()}
        y = _rms(x, blk.rms1w)
        q, k, v = (y @ blk.qkvw + blk.qkvb).chunk(3, dim=-1)
        shp = (1, t, h, hd)
        q = model._rope(q.view(shp).transpose(1, 2))
        k = model._rope(k.view(shp).transpose(1, 2))
        v = v.view(shp).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool), 1)
        attn_w = torch.softmax(
            scores.masked_fill(mask, float("-inf")).float(), dim=-1)
        att = attn_w @ v                      # [1,H,T,hd]
        lc["att_heads"] = att.clone(); lc["attn_w"] = attn_w
        for head in range(h):
            if (li, head) in head_zero:
                att[:, head] = 0
            if (li, head) in head_patch:
                att[:, head] = head_patch[(li, head)]
        attn_write = att.transpose(1, 2).reshape(1, t, d) @ blk.projw + blk.projb
        if (li, "attn") in write_zero:
            attn_write = torch.zeros_like(attn_write)
        lc["attn_write"] = attn_write.clone()
        x = x + attn_write
        y = _rms(x, blk.rms2w)
        hidden = F.silu(y @ blk.gatew) * (y @ blk.upw)
        if li in mlp_zero:
            hidden = hidden.clone(); hidden[:, :, mlp_zero[li]] = 0
        lc["mlp_hidden"] = hidden.clone()
        mlp_write = hidden @ blk.downw
        if (li, "mlp") in write_zero:
            mlp_write = torch.zeros_like(mlp_write)
        lc["mlp_write"] = mlp_write.clone()
        x = x + mlp_write
        lc["residual_out"] = x.clone()
        cap["layers"].append(lc)
    logits = _rms(x, model.finalRmsw) @ model.tokEmb.T + model.headb
    return logits, cap


def probe_ids(tok, prompt, target):
    return (encode(prompt, dsl=target, tokenizer=tok),
            len(encode(prompt, tokenizer=tok)))


def cat_nll(model, tok, **kw):
    """Category onujayi mean target NLL intervention shoho."""
    out = {}
    for cat, items in ATLAS_PROBES.items():
        vals = []
        for prompt, target in items:
            ids, plen = probe_ids(tok, prompt, target)
            logits, _ = forward_map(model, torch.tensor([ids]), **kw)
            vals.append(target_nll(logits, ids, plen))
        out[cat] = sum(vals) / len(vals)
    out["mean"] = sum(out[c] for c in CATS) / len(CATS)
    return out


def confidence(effect, control):
    a, c = abs(effect), abs(control)
    if a >= 0.5 and a >= 5 * max(c, 1e-9):
        return "high"
    if a >= 0.05 and a >= 3 * max(c, 1e-9):
        return "medium"
    if a >= 0.01:
        return "low"
    return "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--md", required=True)
    args = ap.parse_args()
    before = sha256(args.ckpt)
    model = ChromaMindV2.load_ccai2(args.ckpt)
    tok = BpeTokenizer.load(model.cfg.vocab)
    L, H = model.cfg.n_layer, model.cfg.n_head
    entries = []

    base = cat_nll(model, tok)
    print("base", {k: round(v, 4) for k, v in base.items()}, flush=True)

    # --- head ablation 6x6 ---
    head_abl = {}
    for li in range(L):
        for head in range(H):
            nll = cat_nll(model, tok, head_zero={(li, head)})
            delta = {c: _r(nll[c] - base[c], 4) for c in CATS + ["mean"]}
            head_abl[f"L{li}H{head}"] = delta
    # control = sob head delta-r median absolute (category proti)
    import statistics
    ctrl = {c: statistics.median(
        abs(head_abl[k][c]) for k in head_abl) for c in CATS}
    for li in range(L):
        for head in range(H):
            d = head_abl[f"L{li}H{head}"]
            worst = max(CATS, key=lambda c: d[c])
            entries.append({
                "id": f"head_ablate_L{li}H{head}", "kind": "head",
                "layer": li, "head": head, "evidence": "causal_ablate",
                "effect_mean_delta_nll": d["mean"],
                "effect_by_category": {c: d[c] for c in CATS},
                "strongest_category": worst,
                "control_median_abs_delta": _r(ctrl[worst], 4),
                "confidence": confidence(d[worst], ctrl[worst]),
                "label_status": "functional_hint_only_no_word_label"})
    print("head ablation done", flush=True)

    # --- head patching per category pair ---
    head_patch = {}
    for cat, clean_p, corrupt_p, target in PATCH_PAIRS:
        c_ids, c_plen = probe_ids(tok, clean_p, target)
        x_ids, x_plen = probe_ids(tok, corrupt_p, target)
        row = {"clean": clean_p, "corrupt": corrupt_p,
               "len_clean": len(c_ids), "len_corrupt": len(x_ids)}
        if len(c_ids) != len(x_ids) or c_plen != x_plen:
            row["skipped"] = "token length mile nai"
            head_patch[cat] = row; continue
        c_logits, c_cap = forward_map(model, torch.tensor([c_ids]))
        x_logits, _ = forward_map(model, torch.tensor([x_ids]))
        clean_nll = target_nll(c_logits, c_ids, c_plen)
        corrupt_nll = target_nll(x_logits, x_ids, x_plen)
        denom = corrupt_nll - clean_nll
        row.update(clean_nll=_r(clean_nll, 4),
                   corrupt_nll=_r(corrupt_nll, 4), recovery={})
        for li in range(L):
            for head in range(H):
                # clean head output, sudhu prompt position
                src = c_cap["layers"][li]["att_heads"][:, head].clone()
                _, x_cap = forward_map(model, torch.tensor([x_ids]))
                dst = x_cap["layers"][li]["att_heads"][:, head].clone()
                dst[:, :c_plen] = src[:, :c_plen]
                p_logits, _ = forward_map(
                    model, torch.tensor([x_ids]),
                    head_patch={(li, head): dst})
                p_nll = target_nll(p_logits, x_ids, x_plen)
                rec = (corrupt_nll - p_nll) / denom if abs(denom) > 1e-9 else 0.0
                row["recovery"][f"L{li}H{head}"] = _r(rec, 4)
        head_patch[cat] = row
        recs = sorted(row["recovery"].items(), key=lambda kv: -kv[1])
        med = statistics.median(abs(v) for v in row["recovery"].values())
        for name, rec in recs[:3]:
            entries.append({
                "id": f"head_patch_{cat}_{name}", "kind": "head_carrier",
                "category": cat, "unit": name, "evidence": "causal_patch",
                "effect_recovery_frac": rec,
                "control_median_abs_recovery": _r(med, 4),
                "confidence": confidence(rec, med),
                "label_status": "carrier_hint_only_no_word_label"})
        print("patch", cat, "top", recs[:3], flush=True)

    # --- MLP channel groups + layer write ablation ---
    # channel ranking: mean|hidden| x ||downw row|| base probe theke
    hidden_by_layer = {li: [] for li in range(L)}
    resid_by_cat = {c: {li: [] for li in range(L)} for c in CATS}
    for cat, items in ATLAS_PROBES.items():
        for prompt, target in items:
            ids, _ = probe_ids(tok, prompt, target)
            _, cap = forward_map(model, torch.tensor([ids]))
            for li in range(L):
                hidden_by_layer[li].append(cap["layers"][li]["mlp_hidden"][0])
                resid_by_cat[cat][li].append(cap["layers"][li]["residual_out"][0])
    mlp_groups = {}
    for li in range(L):
        hid = torch.cat(hidden_by_layer[li], 0)
        contrib = hid.abs().mean(0) * model.layers[li].downw.norm(dim=1)
        order = torch.argsort(contrib, descending=True).tolist()
        groups = {"top10": order[:10], "top50": order[:50],
                  "bottom50": order[-50:]}
        mlp_groups[f"L{li}"] = {"top10_channels": order[:10],
                                "top10_contrib": [_r(contrib[i], 4) for i in order[:10]]}
        for gname, chans in groups.items():
            nll = cat_nll(model, tok, mlp_zero={li: chans})
            delta = {c: _r(nll[c] - base[c], 4) for c in CATS + ["mean"]}
            mlp_groups[f"L{li}"][gname + "_delta"] = delta
        ctrl_d = mlp_groups[f"L{li}"]["bottom50_delta"]["mean"]
        for gname in ("top10", "top50"):
            d = mlp_groups[f"L{li}"][gname + "_delta"]
            entries.append({
                "id": f"mlp_{gname}_L{li}", "kind": "mlp_channel_group",
                "layer": li, "group": gname, "evidence": "causal_ablate",
                "effect_mean_delta_nll": d["mean"],
                "effect_by_category": {c: d[c] for c in CATS},
                "control_bottom50_mean_delta": ctrl_d,
                "confidence": confidence(d["mean"], ctrl_d),
                "label_status": "group_pattern_no_single_channel_label"})
    print("mlp groups done", flush=True)

    write_abl = {}
    for li in range(L):
        for site in ("attn", "mlp"):
            nll = cat_nll(model, tok, write_zero={(li, site)})
            delta = {c: _r(nll[c] - base[c], 4) for c in CATS + ["mean"]}
            write_abl[f"L{li}.{site}_write_zero"] = delta
            entries.append({
                "id": f"write_zero_L{li}_{site}", "kind": "layer_write",
                "layer": li, "site": site, "evidence": "causal_ablate",
                "effect_mean_delta_nll": delta["mean"],
                "effect_by_category": {c: delta[c] for c in CATS},
                "control": "other layers same site (table)",
                "confidence": "high" if abs(delta["mean"]) >= 0.5 else
                              "medium" if abs(delta["mean"]) >= 0.05 else "low",
                "label_status": "layer_role_hint_only"})

    # --- residual stream direction (correlation) ---
    residual = {}
    for li in range(L):
        allr = torch.cat([torch.cat(resid_by_cat[c][li], 0) for c in CATS], 0)
        centered = allr - allr.mean(0, keepdim=True)
        sv = torch.linalg.svdvals(centered.float())
        var = sv.pow(2); var = var / var.sum()
        cents = {c: torch.cat(resid_by_cat[c][li], 0).mean(0) for c in CATS}
        cos_pairs = {}
        for i, a in enumerate(CATS):
            for b in CATS[i + 1:]:
                cos_pairs[f"{a}~{b}"] = _r(float(F.cosine_similarity(
                    cents[a], cents[b], dim=0)), 3)
        residual[f"L{li}"] = {
            "resid_norm_mean": _r(allr.norm(dim=-1).mean(), 3),
            "pca_top1_var_frac": _r(var[0], 4),
            "pca_top5_var_frac": _r(var[:5].sum(), 4),
            "pca_top20_var_frac": _r(var[:20].sum(), 4),
            "category_centroid_cosine": cos_pairs}
        entries.append({
            "id": f"residual_L{li}", "kind": "residual_stream", "layer": li,
            "evidence": "correlation",
            "effect_pca_top5_var_frac": residual[f"L{li}"]["pca_top5_var_frac"],
            "control": "none_correlation_only", "confidence": "low",
            "label_status": "direction_exists_no_meaning_label"})

    # --- embedding/head token cluster (correlation) ---
    emb = model.tokEmb.detach().float()
    g = torch.Generator().manual_seed(7)
    k = 8
    cent = emb[torch.randperm(emb.shape[0], generator=g)[:k]].clone()
    for _ in range(30):
        assign = torch.cdist(emb, cent).argmin(1)
        for j in range(k):
            if (assign == j).any():
                cent[j] = emb[assign == j].mean(0)
    clusters = []
    norms = emb.norm(dim=1)
    for j in range(k):
        idx = (assign == j).nonzero().flatten()
        top = idx[torch.argsort(norms[idx], descending=True)[:8]]
        clusters.append({
            "cluster": j, "size": int(len(idx)),
            "mean_norm": _r(norms[idx].mean(), 3),
            "mean_headb": _r(model.headb.detach()[idx].mean(), 3),
            "top_norm_tokens": [token_text(tok, int(i)) for i in top]})
    entries.append({
        "id": "embedding_clusters", "kind": "embedding", "evidence": "correlation",
        "effect": f"{k} k-means cluster, size {[c['size'] for c in clusters]}",
        "control": "seed fixed 7, label na", "confidence": "low",
        "label_status": "cluster_membership_only_no_semantic_label"})

    # --- logit lens decision map ---
    lens = {}
    for cat, items in ATLAS_PROBES.items():
        prompt, target = items[0]
        ids = encode(prompt, tokenizer=tok)
        _, cap = forward_map(model, torch.tensor([ids]))
        stages = [("embed", cap["embed"])] + [
            (f"L{li}", cap["layers"][li]["residual_out"]) for li in range(L)]
        rows = []
        greedy = None
        for name, resid in reversed(stages):
            lg = (_rms(resid, model.finalRmsw) @ model.tokEmb.T + model.headb)[0, -1]
            if greedy is None:
                greedy = int(lg.argmax())
            lp = torch.log_softmax(lg.float(), -1)
            rows.append({"stage": name,
                         "top1": token_text(tok, int(lg.argmax())),
                         "greedy_rank": int((lp > lp[greedy]).sum()) + 1,
                         "greedy_prob": _r(math.exp(float(lp[greedy])), 4)})
        lens[cat] = {"prompt": prompt, "greedy_next": token_text(tok, greedy),
                     "stages": list(reversed(rows))}
        first_rank1 = next((r["stage"] for r in lens[cat]["stages"]
                            if r["greedy_rank"] == 1), None)
        entries.append({
            "id": f"lens_{cat}", "kind": "decision_timing", "category": cat,
            "evidence": "correlation_lens",
            "effect_first_rank1_stage": first_rank1,
            "control": "lens final norm/head dhore ney, early stage hint matro",
            "confidence": "medium" if first_rank1 else "low",
            "label_status": "timing_only"})

    after = sha256(args.ckpt)
    atlas = {
        "schema": "weight-mapping-atlas/1", "checkpoint": args.ckpt,
        "sha256_before": before, "sha256_after": after,
        "original_unchanged": before == after,
        "params": model.param_count(),
        "config": {"d": model.cfg.d_model, "layers": L, "heads": H,
                   "mlp": model.cfg.mlp, "vocab": model.cfg.vocab},
        "probes_per_category": 2, "categories": CATS,
        "base_nll": {k: _r(v, 4) for k, v in base.items()},
        "head_ablation_delta": head_abl,
        "head_patch": head_patch,
        "mlp_groups": mlp_groups,
        "write_ablation_delta": write_abl,
        "residual": residual,
        "embedding_clusters": clusters,
        "logit_lens": lens,
        "entries": entries,
        "unknown": [
            "single weight/channel/feature er word-fact label -- nai, fake hobe",
            "probe matro 2/category -- boro corpus e confidence bodlate pare",
            "cluster/PCA correlation -- causal proof na",
            "head patch ek pair/category -- onno prompt e carrier bodlate pare"],
    }
    assert atlas["original_unchanged"]
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(atlas, f, indent=1, ensure_ascii=False)
    with open(args.md, "w", encoding="utf-8") as f:
        f.write(render_md(atlas))
    print("entries", len(entries), "unchanged", atlas["original_unchanged"])
    print("json", args.json, "md", args.md)
    return 0


def render_md(a):
    L = ["# Mapping Atlas — student brain systematic map", "",
         f"Params **{a['params']:,}**, L{a['config']['layers']} "
         f"H{a['config']['heads']}, probe 2/category, original unchanged "
         f"{a['original_unchanged']}. Evidence: causal_ablate/patch = "
         "proof, correlation = hint matro. Fake label nai.", "",
         "## Base NLL", "",
         "| " + " | ".join(a["categories"] + ["mean"]) + " |",
         "|" + "---|" * (len(a["categories"]) + 1),
         "| " + " | ".join(str(a["base_nll"][c])
                            for c in a["categories"] + ["mean"]) + " |", "",
         "## Head ablation (mean delta NLL, + = head dorkari)", "",
         "| Layer | " + " | ".join(f"H{h}" for h in range(6)) + " |",
         "|---|" + "---|" * 6]
    for li in range(6):
        L.append(f"| L{li} | " + " | ".join(
            str(a["head_ablation_delta"][f"L{li}H{h}"]["mean"])
            for h in range(6)) + " |")
    L += ["", "## Head patch carrier (top3 recovery/category)", ""]
    for cat, row in a["head_patch"].items():
        if "recovery" not in row:
            L.append(f"- {cat}: SKIP {row.get('skipped')}"); continue
        top = sorted(row["recovery"].items(), key=lambda kv: -kv[1])[:3]
        L.append(f"- {cat}: clean {row['clean_nll']} corrupt "
                 f"{row['corrupt_nll']} top " +
                 ", ".join(f"{k}={v}" for k, v in top))
    L += ["", "## MLP channel group ablation (mean delta, bottom50=control)", "",
          "| Layer | top10 ch | top10 delta | top50 delta | bottom50 delta |",
          "|---|---|---|---|---|"]
    for li in range(6):
        g = a["mlp_groups"][f"L{li}"]
        L.append(f"| L{li} | {g['top10_channels']} | "
                 f"{g['top10_delta']['mean']} | {g['top50_delta']['mean']} | "
                 f"{g['bottom50_delta']['mean']} |")
    L += ["", "## Layer write zero (mean delta)", "",
          "| Layer | attn write | mlp write |", "|---|---|---|"]
    for li in range(6):
        L.append(f"| L{li} | {a['write_ablation_delta'][f'L{li}.attn_write_zero']['mean']} "
                 f"| {a['write_ablation_delta'][f'L{li}.mlp_write_zero']['mean']} |")
    L += ["", "## Residual stream (correlation)", "",
          "| Layer | norm | PCA top1 | top5 | top20 |", "|---|---|---|---|---|"]
    for li in range(6):
        r = a["residual"][f"L{li}"]
        L.append(f"| L{li} | {r['resid_norm_mean']} | {r['pca_top1_var_frac']} "
                 f"| {r['pca_top5_var_frac']} | {r['pca_top20_var_frac']} |")
    L += ["", "## Embedding cluster (correlation, semantic label NA)", ""]
    for c in a["embedding_clusters"]:
        L.append(f"- cluster{c['cluster']} size {c['size']} norm "
                 f"{c['mean_norm']} headb {c['mean_headb']} top "
                 f"{c['top_norm_tokens']}")
    L += ["", "## Logit lens decision (greedy rank by stage)", ""]
    for cat, row in a["logit_lens"].items():
        L.append(f"- {cat}: `{row['prompt'][:50]}` -> "
                 f"`{row['greedy_next']}` ranks " +
                 " ".join(f"{s['stage']}={s['greedy_rank']}"
                          for s in row["stages"]))
    L += ["", "## Jana / Ajana", "",
          "Jana: uporer causal table gula (ablate/patch, control shoho).",
          "Ajana:"] + [f"- {u}" for u in a["unknown"]]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
