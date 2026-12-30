#!/usr/bin/env python3
"""Training diagnostic tracker: 2+ checkpoint copy compare.

Task P (boss order 2026-12-28): Weight Editor editor na,
training er CHOKH. Curriculum change order na -- sudhu
diagnostic tool + evidence shoho hint (hint matro).

Ja kore:
- per-tensor weight delta: ||new-old||, relative delta
  (||delta||/||old||), cosine(old,new), max/mean |delta|,
  koto % weight boro kore bodlalo (>0.01, >0.05)
- per-layer + per-group (attn/mlp/norm/embed/head) aggregate:
  training e kon layer sobcheye beshi bodlalo, delta share
- meaning stats change: std/median|w|/near-zero/outlier/
  effective-rank (SVD, cap shoho) old -> new
- activation/logit-lens fail point (CCAI + torch thakle):
  PROBES teacher NLL category onujayi, greedy generation
  first-divergence, logit-lens decision layer (formula/math/
  copy prompt), patching best recovery layer -- old vs new,
  fail point sorlo kina
- editor brief: evidence shoho curriculum HINT (order na,
  training line er siddhanto training line er-i)

Safety: checkpoint sudhu pora hoy, hash age-pore verify;
edit/training/promotion kichui na. CPU halka: 1 thread.

Usage:
  nice -n 19 ~/workspace/tools/tinyai-torch-venv/bin/python \
      kit/weight_diagnostic.py \
      --old backup-source-v942-step5000.ccai2 \
      --new backup-base-v943-step3000.ccai2 \
      --old-label "v942 step5000" --new-label "v943 step3000" \
      --json out.json --md out.md
  Torch chara (weight+meaning sudhu): --no-activation
"""
import argparse
import json
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

KIT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT_DIR)

import numpy as np  # noqa: E402
import weight_formats as WF  # noqa: E402
import weight_meaning as WM  # noqa: E402

BIG_DELTA = (0.01, 0.05)


def _r(x, nd=6):
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


# ---------------- pure delta math (testable) ----------------

def delta_stats(old, new):
    """Ek tensor er old->new delta summary. Shape mile hobe."""
    o = np.asarray(old, dtype=np.float64).reshape(-1)
    n = np.asarray(new, dtype=np.float64).reshape(-1)
    if o.shape != n.shape:
        raise ValueError(f"shape mile na {o.shape} vs {n.shape}")
    d = n - o
    on, nn, dn = (float(np.linalg.norm(o)),
                  float(np.linalg.norm(n)),
                  float(np.linalg.norm(d)))
    cos = float(o @ n / (on * nn)) if on > 0 and nn > 0 else None
    ad = np.abs(d)
    return {
        "params": int(o.size),
        "old_norm": _r(on, 4), "new_norm": _r(nn, 4),
        "delta_norm": _r(dn, 4),
        "rel_delta": _r(dn / on, 6) if on > 0 else None,
        "cosine": _r(cos, 6),
        "mean_abs_delta": _r(ad.mean(), 6) if o.size else None,
        "max_abs_delta": _r(ad.max(), 6) if o.size else None,
        "frac_changed_gt_0.01": _r(float((ad > 0.01).mean()), 6),
        "frac_changed_gt_0.05": _r(float((ad > 0.05).mean()), 6),
        "frac_exact_same": _r(float((d == 0).mean()), 6)
        if o.size else None,
        "old_nonfinite": int((~np.isfinite(o)).sum()),
        "new_nonfinite": int((~np.isfinite(n)).sum()),
        "_delta_sumsq": float((d ** 2).sum()),
        "_old_sumsq": float((o ** 2).sum()),
        "_new_sumsq": float((n ** 2).sum()),
        "_dot": float(o @ n),
    }


def meaning_snapshot(arr):
    """Tensor er meaning stats choto snapshot (SVD cap shoho)."""
    a = np.asarray(arr, dtype=np.float32)
    st = WM.tensor_stats(a)
    flat = np.abs(a.astype(np.float64).reshape(-1))
    svd = WM.svd_summary(a)
    return {
        "mean": st["mean"], "std": st["std"],
        "median_abs": _r(np.median(flat), 6) if flat.size else None,
        "p99_abs": _r(np.percentile(flat, 99), 6)
        if flat.size else None,
        "max_abs": st["max_abs"],
        "near_zero_frac": st["near_zero_frac"],
        "outlier_frac_5mad": st["outlier_frac_5mad"],
        "effective_rank": svd.get("effective_rank"),
        "svd_skipped": svd.get("skipped"),
    }


def _diff_snapshot(old, new):
    out = {}
    for k in old:
        if k == "svd_skipped":
            continue
        o, n = old[k], new[k]
        out[k] = {"old": o, "new": n,
                  "delta": _r(n - o, 6)
                  if isinstance(o, (int, float))
                  and isinstance(n, (int, float)) else None}
    return out


def group_kind(name, group):
    n = name.lower()
    if WM.layer_index(name) is not None:
        for k in ("attn", "mlp", "norm"):
            if group and group.endswith("." + k):
                return k
        return "layer_other"
    if "tokemb" in n or "embed" in n:
        return "embedding"
    if "head" in n:
        return "head"
    if "rms" in n or "norm" in n:
        return "norm"
    return "other"


def _aggregate(rows):
    """Tensor row list -> aggregate delta (sumsq theke exact)."""
    if not rows:
        return None
    ds = sum(r["_delta_sumsq"] for r in rows)
    os_ = sum(r["_old_sumsq"] for r in rows)
    ns = sum(r["_new_sumsq"] for r in rows)
    dot = sum(r["_dot"] for r in rows)
    params = sum(r["params"] for r in rows)
    return {
        "tensors": len(rows), "params": params,
        "delta_norm": _r(math.sqrt(ds), 4),
        "rel_delta": _r(math.sqrt(ds / os_), 6) if os_ > 0 else None,
        "cosine": _r(dot / math.sqrt(os_ * ns), 6)
        if os_ > 0 and ns > 0 else None,
        # NaN tensor thakle mean/max None: None*params crash
        # na kore aggregate o None + nonfinite count shoho
        "mean_abs_delta_weighted": _r(
            sum(r["mean_abs_delta"] * r["params"] for r in rows)
            / params, 6)
        if params and all(r["mean_abs_delta"] is not None
                          for r in rows) else None,
        "max_abs_delta": max(
            (r["max_abs_delta"] for r in rows
             if r["max_abs_delta"] is not None), default=None),
        "old_nonfinite": sum(r.get("old_nonfinite", 0)
                             for r in rows),
        "new_nonfinite": sum(r.get("new_nonfinite", 0)
                             for r in rows),
        "_delta_sumsq": ds,
    }


def compare_weights(old_path, new_path):
    """2 file er tensor-by-tensor delta + layer/group aggregate.
    Format jekono weight_formats-supported; name+shape milte hobe,
    na mille skipped karon shoho (fake compare na)."""
    oi, ni = WF.parse(old_path), WF.parse(new_path)
    new_by = {t["name"]: t for t in ni["tensors"]}
    rows, skipped = [], []
    for t in oi["tensors"]:
        nt = new_by.get(t["name"])
        if nt is None:
            skipped.append({"name": t["name"],
                            "reason": "new file e tensor nai"})
            continue
        if list(t["shape"]) != list(nt["shape"]):
            skipped.append({"name": t["name"],
                            "reason": f"shape bodleche {t['shape']} "
                                      f"-> {nt['shape']}"})
            continue
        try:
            oa = WF.read_tensor(old_path, oi, t)
            na = WF.read_tensor(new_path, ni, nt)
        except Exception as e:
            skipped.append({"name": t["name"],
                            "reason": f"decode hoy nai: {e}"})
            continue
        if oa is None or na is None:
            skipped.append({"name": t["name"],
                            "reason": "quantized decode supported na"})
            continue
        row = delta_stats(oa, na)
        row.update({
            "name": t["name"], "shape": list(t["shape"]),
            "group": t.get("group"), "role": t.get("role"),
            "layer": WM.layer_index(t["name"]),
            "kind": group_kind(t["name"], t.get("group")),
            "meaning_change": _diff_snapshot(
                meaning_snapshot(oa), meaning_snapshot(na)),
        })
        rows.append(row)
    old_names = {t["name"] for t in oi["tensors"]}
    for t in ni["tensors"]:
        if t["name"] not in old_names:
            skipped.append({"name": t["name"],
                            "reason": "old file e tensor nai (notun)"})
    total = _aggregate(rows)
    total_ds = total["_delta_sumsq"] if total else 0.0
    layers = {}
    for li in sorted({r["layer"] for r in rows
                      if r["layer"] is not None}):
        agg = _aggregate([r for r in rows if r["layer"] == li])
        agg["delta_share"] = _r(
            agg["_delta_sumsq"] / total_ds, 6) if total_ds else None
        layers[f"layer{li}"] = agg
    kinds = {}
    for k in sorted({r["kind"] for r in rows}):
        agg = _aggregate([r for r in rows if r["kind"] == k])
        agg["delta_share"] = _r(
            agg["_delta_sumsq"] / total_ds, 6) if total_ds else None
        kinds[k] = agg
    if total:
        total["delta_share"] = 1.0
    ranked = sorted(rows, key=lambda r: -(r["rel_delta"] or 0))
    for coll in [total, *layers.values(), *kinds.values()]:
        if coll:
            coll.pop("_delta_sumsq", None)
    for r in rows:
        for k in list(r):
            if k.startswith("_"):
                del r[k]
    return {
        "old_format": oi["format"], "new_format": ni["format"],
        "tensors_compared": len(rows), "skipped": skipped,
        "total": total, "layers": layers, "kinds": kinds,
        "top_rel_delta_tensors": [
            {k: r[k] for k in ("name", "params", "rel_delta",
                               "cosine", "delta_norm",
                               "max_abs_delta")}
            for r in ranked[:10]],
        "bottom_rel_delta_tensors": [
            {k: r[k] for k in ("name", "params", "rel_delta",
                               "cosine", "delta_norm")}
            for r in ranked[-5:]],
        "tensors": rows,
    }


# ---------------- activation fail point (CCAI/torch) ----------------

FAIL_PROMPTS = [
    ("formula", "learn:formula apply: lomba 44, chowra 36 "
                "rectangle er area koto, steps shoho bolo"),
    ("math", "chat:97+86?"),
    ("math_hard", "chat:68x9?"),
    ("copy", "learn:digit copy: 57, 83"),
    ("code", "code:red circle on blue canvas"),
    ("chat", "chat:hi"),
]


def _first_divergence(output, target):
    for i, (a, b) in enumerate(zip(output, target)):
        if a != b:
            return i
    return min(len(output), len(target)) \
        if len(output) != len(target) else None


def _decision_layer(lens):
    """Prothom stage jekhane greedy token rank 1 (embed=0)."""
    for i, s in enumerate(lens["stages"]):
        if s["greedy_token_rank"] == 1:
            return {"stage_index": i, "stage": s["stage"],
                    "greedy_prob_at_stage":
                        s["greedy_token_prob"]}
    last = lens["stages"][-1]
    return {"stage_index": None, "stage": None,
            "greedy_prob_at_stage": last["greedy_token_prob"]}


def activation_side(ckpt):
    """Ek checkpoint er probe NLL + generation + lens + patching.
    weight_activation reuse; model sudhu pora hoy."""
    import weight_activation as WA
    from model import BpeTokenizer, encode
    from model_v2 import ChromaMindV2, generate_v2
    import torch
    model = ChromaMindV2.load_ccai2(ckpt)
    tok = BpeTokenizer.load(model.cfg.vocab)
    probe_ids = torch.tensor(
        [encode("chat:97+86?", tokenizer=tok)], dtype=torch.long)
    nll, gen = {}, []
    for cat, items in WA.PROBES.items():
        losses = []
        for prompt, target in items:
            ids = encode(prompt, dsl=target, tokenizer=tok)
            plen = len(encode(prompt, tokenizer=tok))
            with torch.no_grad():
                logits = model(torch.tensor([ids]))
            losses.append(WA.target_nll(logits, ids, plen))
            text, _, hit = generate_v2(model, prompt,
                                       tokenizer=tok, max_new=60)
            gen.append({
                "category": cat, "prompt": prompt,
                "target": target, "output": text, "eos": bool(hit),
                "exact": text.strip() == target.strip(),
                "first_divergence_char":
                    _first_divergence(text.strip(), target.strip()),
            })
        nll[cat] = _r(sum(losses) / len(losses), 4)
    nll["mean"] = _r(sum(v for k, v in nll.items()) / len(nll), 4)
    lens = {}
    for name, prompt in FAIL_PROMPTS:
        L = WA.logit_lens(model, tok, prompt)
        lens[name] = {
            "prompt": prompt,
            "greedy_next": L["greedy_next"],
            "decision": _decision_layer(L),
            "stage_top1": [s["last_pos_top"][0]["text"]
                           for s in L["stages"]],
            "greedy_rank_by_stage": [s["greedy_token_rank"]
                                     for s in L["stages"]],
        }
    patch = []
    for p in WA.patching_report(model, tok):
        if "best" in p:
            patch.append({"name": p["name"],
                          "clean_nll": p["clean_nll"],
                          "corrupt_nll": p["corrupt_nll"],
                          "best_layer": p["best"]["layer"],
                          "best_site": p["best"]["site"],
                          "best_recovery":
                              p["best"]["recovery_frac"]})
        else:
            patch.append({"name": p["name"],
                          "skipped": p.get("skipped")})
    return {
        "params": model.param_count(),
        "parity_max_logit_diff": WA.parity_check(model, probe_ids),
        "probe_nll": nll, "generation": gen,
        "generation_exact": sum(g["exact"] for g in gen),
        "generation_total": len(gen),
        "logit_lens": lens, "patching": patch,
    }


def compare_activation(old_path, new_path):
    old, new = activation_side(old_path), activation_side(new_path)
    nll_delta = {k: _r(new["probe_nll"][k] - old["probe_nll"][k], 4)
                 for k in old["probe_nll"]}
    gen_rows = []
    for o, n in zip(old["generation"], new["generation"]):
        gen_rows.append({
            "category": o["category"], "prompt": o["prompt"],
            "old_output": o["output"], "new_output": n["output"],
            "old_exact": o["exact"], "new_exact": n["exact"],
            "old_first_divergence": o["first_divergence_char"],
            "new_first_divergence": n["first_divergence_char"],
            "output_changed": o["output"] != n["output"],
        })
    lens_rows = {}
    for name in old["logit_lens"]:
        o, n = old["logit_lens"][name], new["logit_lens"][name]
        lens_rows[name] = {
            "prompt": o["prompt"],
            "old_greedy": o["greedy_next"],
            "new_greedy": n["greedy_next"],
            "old_decision": o["decision"],
            "new_decision": n["decision"],
            "decision_moved": (
                o["decision"]["stage_index"]
                != n["decision"]["stage_index"]),
            "old_stage_top1": o["stage_top1"],
            "new_stage_top1": n["stage_top1"],
        }
    return {"old": old, "new": new, "probe_nll_delta": nll_delta,
            "generation_compare": gen_rows,
            "logit_lens_compare": lens_rows}


# ---------------- hints (evidence shoho, order na) ----------------

def curriculum_hints(weights, activation=None):
    """Evidence -> hint. Hint matro: curriculum siddhanto
    training line er, ei tool order dey na."""
    hints = []
    layers = weights.get("layers") or {}
    if layers:
        top = max(layers.items(),
                  key=lambda kv: kv[1]["delta_share"] or 0)
        hints.append({
            "hint": f"Training delta sobcheye beshi {top[0]} te "
                    f"(share {top[1]['delta_share']}, rel_delta "
                    f"{top[1]['rel_delta']}) -- oi layer er kaj "
                    f"probe diye alada kore dekha jete pare",
            "evidence": {"layer": top[0], **top[1]},
            "kind": "where_training_moved",
        })
        quiet = min(layers.items(),
                    key=lambda kv: kv[1]["rel_delta"] or 9)
        hints.append({
            "hint": f"{quiet[0]} pray bodlay nai (rel_delta "
                    f"{quiet[1]['rel_delta']}) -- oi layer er "
                    f"dokkhota atke thakle curriculum e oi kajer "
                    f"signal kom kina check hint",
            "evidence": {"layer": quiet[0], **quiet[1]},
            "kind": "quiet_layer",
        })
    if activation:
        d = activation["probe_nll_delta"]
        gen = activation["generation_compare"]
        for cat in ("formula", "math", "copy"):
            rows = [g for g in gen if g["category"] == cat]
            exact_new = sum(g["new_exact"] for g in rows)
            if rows and exact_new < len(rows):
                hints.append({
                    "hint": f"{cat}: NLL delta {d.get(cat)} holeo "
                            f"generation exact {exact_new}/"
                            f"{len(rows)} -- NLL gain pass na; "
                            f"composition/binding drill hint, "
                            f"example mukosto na",
                    "evidence": {"category": cat,
                                 "nll_delta": d.get(cat),
                                 "exact_new": exact_new,
                                 "total": len(rows),
                                 "outputs": [g["new_output"][:60]
                                             for g in rows]},
                    "kind": "nll_vs_generation",
                })
        for name, row in activation["logit_lens_compare"].items():
            idx = row["new_decision"]["stage_index"]
            if idx is not None and idx >= 4 and name in (
                    "math", "math_hard", "formula"):
                hints.append({
                    "hint": f"{name} siddhanto deri te "
                            f"({row['new_decision']['stage']}) -- "
                            f"operand binding age bosanor drill "
                            f"hint (L0 binding map onujayi)",
                    "evidence": {"prompt": row["prompt"],
                                 "old_decision":
                                     row["old_decision"],
                                 "new_decision":
                                     row["new_decision"]},
                    "kind": "late_decision",
                })
        moved = [n for n, r in
                 activation["logit_lens_compare"].items()
                 if r["decision_moved"]]
        hints.append({
            "hint": ("Fail point sorse: " + ", ".join(moved)
                     if moved else
                     "Logit-lens decision layer ektao sore nai "
                     "-- fail point ager jaygay-i"),
            "evidence": {"moved": moved},
            "kind": "fail_point_moved",
        })
    for h in hints:
        h["order"] = False
        h["note"] = "hint matro, curriculum order na"
    return hints


# ---------------- report ----------------

def diagnostic_report(old_path, new_path, old_label=None,
                      new_label=None, activation=True):
    hashes_before = {old_path: WF.sha256(old_path),
                     new_path: WF.sha256(new_path)}
    weights = compare_weights(old_path, new_path)
    act, act_skip = None, None
    if activation:
        try:
            act = compare_activation(old_path, new_path)
        except Exception as e:
            act_skip = (f"activation adapter chol lo na: {e} "
                        f"(CCAI + torch venv lagbe; weight/"
                        f"meaning ongsho thik ache)")
    else:
        act_skip = "--no-activation: activation ongsho chalano hoy nai"
    hashes_after = {p: WF.sha256(p) for p in hashes_before}
    unchanged = hashes_before == hashes_after
    assert unchanged, "CHECKPOINT BODLE GECHE (diagnostic read-only)"
    return {
        "schema": "chromamind.weight-diagnostic/1",
        "old": {"path": old_path,
                "label": old_label or os.path.basename(old_path),
                "sha256": hashes_before[old_path]},
        "new": {"path": new_path,
                "label": new_label or os.path.basename(new_path),
                "sha256": hashes_before[new_path]},
        "originals_unchanged": unchanged,
        "weights": weights,
        "activation": act,
        "activation_skipped": act_skip,
        "curriculum_hints": curriculum_hints(weights, act),
        "honesty": ("Diagnostic matro: delta/NLL/lens number "
                    "evidence, curriculum siddhanto training "
                    "line er. NLL gain = dokkhota na, hint = "
                    "order na, promotion claim na."),
    }


def render_md(rep):
    o, n, w = rep["old"], rep["new"], rep["weights"]
    L = [f"# Training diagnostic — {o['label']} -> {n['label']}",
         "",
         f"- Old `{o['path']}` sha256 `{o['sha256'][:16]}…`",
         f"- New `{n['path']}` sha256 `{n['sha256'][:16]}…`",
         f"- Originals unchanged: **{rep['originals_unchanged']}**",
         f"- Tensor compared {w['tensors_compared']}, "
         f"skipped {len(w['skipped'])}",
         f"- Mot delta_norm {w['total']['delta_norm']}, "
         f"rel_delta {w['total']['rel_delta']}, "
         f"cosine {w['total']['cosine']}",
         "", "## Kon layer sobcheye beshi bodlalo", "",
         "| Layer | params | delta_norm | rel_delta | cosine | "
         "delta share |", "|---|---|---|---|---|---|"]
    for name, a in sorted(
            w["layers"].items(),
            key=lambda kv: -(kv[1]["delta_share"] or 0)):
        L.append(f"| {name} | {a['params']:,} | "
                 f"{a['delta_norm']} | {a['rel_delta']} | "
                 f"{a['cosine']} | {a['delta_share']} |")
    L += ["", "## Group onujayi delta", "",
          "| Group | params | delta_norm | rel_delta | cosine | "
          "delta share |", "|---|---|---|---|---|---|"]
    for name, a in sorted(
            w["kinds"].items(),
            key=lambda kv: -(kv[1]["delta_share"] or 0)):
        L.append(f"| {name} | {a['params']:,} | "
                 f"{a['delta_norm']} | {a['rel_delta']} | "
                 f"{a['cosine']} | {a['delta_share']} |")
    L += ["", "## Sobcheye beshi bodlano tensor (rel_delta)", "",
          "| Tensor | params | rel_delta | cosine | "
          "max \\|delta\\| |", "|---|---|---|---|---|"]
    for r in w["top_rel_delta_tensors"]:
        L.append(f"| {r['name']} | {r['params']:,} | "
                 f"{r['rel_delta']} | {r['cosine']} | "
                 f"{r['max_abs_delta']} |")
    L += ["", "## Meaning stats change (boro tensor sample)", "",
          "| Tensor | std old->new | median\\|w\\| old->new | "
          "eff.rank old->new |", "|---|---|---|---|"]
    big = sorted(w["tensors"], key=lambda r: -r["params"])[:8]
    for r in big:
        mc = r["meaning_change"]
        L.append(f"| {r['name']} | {mc['std']['old']}->"
                 f"{mc['std']['new']} | "
                 f"{mc['median_abs']['old']}->"
                 f"{mc['median_abs']['new']} | "
                 f"{mc['effective_rank']['old']}->"
                 f"{mc['effective_rank']['new']} |")
    act = rep.get("activation")
    if act:
        L += ["", "## Probe NLL (kom = bhalo)", "",
              "| Category | old | new | delta |",
              "|---|---|---|---|"]
        for k in act["old"]["probe_nll"]:
            L.append(f"| {k} | {act['old']['probe_nll'][k]} | "
                     f"{act['new']['probe_nll'][k]} | "
                     f"{act['probe_nll_delta'][k]} |")
        L += ["", f"Generation exact: old "
              f"{act['old']['generation_exact']}/"
              f"{act['old']['generation_total']} -> new "
              f"{act['new']['generation_exact']}/"
              f"{act['new']['generation_total']}", "",
              "| Cat | prompt | old out | new out | exact "
              "old->new |", "|---|---|---|---|---|"]
        for g in act["generation_compare"]:
            L.append(f"| {g['category']} | "
                     f"`{g['prompt'][:44]}` | "
                     f"`{g['old_output'][:44]}` | "
                     f"`{g['new_output'][:44]}` | "
                     f"{g['old_exact']}->{g['new_exact']} |")
        L += ["", "## Logit-lens fail point (decision layer)", "",
              "| Probe | old greedy | new greedy | decision "
              "old->new | sorlo? |", "|---|---|---|---|---|"]
        for name, r in act["logit_lens_compare"].items():
            L.append(f"| {name} | `{r['old_greedy']['text']}` | "
                     f"`{r['new_greedy']['text']}` | "
                     f"{r['old_decision']['stage']}->"
                     f"{r['new_decision']['stage']} | "
                     f"{r['decision_moved']} |")
        L += ["", "## Patching best recovery", "",
              "| Pair | old best | new best |",
              "|---|---|---|"]
        for po, pn in zip(act["old"]["patching"],
                          act["new"]["patching"]):
            def fmt(p):
                return (f"L{p['best_layer']}.{p['best_site']} "
                        f"{p['best_recovery']}"
                        if "best_layer" in p else "skip")
            L.append(f"| {po['name']} | {fmt(po)} | {fmt(pn)} |")
    else:
        L += ["", f"## Activation skipped", "",
              f"{rep.get('activation_skipped')}"]
    L += ["", "## Curriculum hint (evidence shoho, order NA)", ""]
    for h in rep["curriculum_hints"]:
        L.append(f"- [{h['kind']}] {h['hint']}")
    L += ["", f"_{rep['honesty']}_", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--old-label", default=None)
    ap.add_argument("--new-label", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--no-activation", action="store_true")
    args = ap.parse_args()
    WF.guard_report_paths([args.json, args.md],
                          [args.old, args.new])
    rep = diagnostic_report(args.old, args.new, args.old_label,
                            args.new_label,
                            activation=not args.no_activation)
    w = rep["weights"]
    top_layer = max(w["layers"].items(),
                    key=lambda kv: kv[1]["delta_share"] or 0) \
        if w["layers"] else None
    print(f"tensors {w['tensors_compared']} rel_delta "
          f"{w['total']['rel_delta']} cosine "
          f"{w['total']['cosine']} unchanged "
          f"{rep['originals_unchanged']}")
    if top_layer:
        print(f"sobcheye bodlano layer {top_layer[0]} share "
              f"{top_layer[1]['delta_share']}")
    if rep["activation"]:
        print("probe NLL delta", rep["activation"]
              ["probe_nll_delta"])
    elif rep["activation_skipped"]:
        print("activation skipped:", rep["activation_skipped"])
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(WF.json_safe(rep), f, indent=1,
                          ensure_ascii=False, allow_nan=False)
        print("json", args.json)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(render_md(rep))
        print("md", args.md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
