#!/usr/bin/env python3
"""Weight Editor MASTER pipeline: ek command e full editor brief.

Boss order 2026-12-28 (Task J): sob module ready, ekhon ek
command e Editor AI er jonno structured brief:

  python3 weight_master.py MODEL --brief out.md --json out.json

Ja ja hoy (sob read-only, original hash age-pore verify):
  1. format auto-discover (content diye, extension diye na):
     safetensors / sharded / GGUF+quant / CCAI / ONNX+external /
     raw-bin+manifest / npz / TFLite / PyTorch .pt-.bin
  2. structure: params, tensor, layer (name theke infer),
     group/role param hisab, dtype hisab, metadata
  3. meaning decode summary (weight_meaning): group/layer stats,
     editor hints evidence shoho, skipped list (fake number na)
  4. explain sample value: default -0.041 ar 0.560 sobcheye
     boro 2D matrix tensor e (ba --explain TENSOR=VALUE)
  5. edit capability table: exact / lossy (requant) / refuse
     (karon shoho), dtype onujayi aggregate
  6. runtime adapter thakle (ekhon CCAI ChromaMind, torch venv
     lagbe) activation + logit-lens summary; na thakle honest
     skipped + exact command jeta diye cholbe

Brief er sesh ongsho Editor AI er jonno: ki jana, ki ajana,
edit candidate kothay, risk ki. Passive decode ekai edit er
permission na: hint -> probe/ablation -> backup copy te edit
-> frozen exam, ei order.

CPU halka: nice 10, torch thakle 1 thread. Training line age.
"""
import argparse
import json
import os
import re
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

KIT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT_DIR)

import weight_formats as WF  # noqa: E402
import weight_meaning as WM  # noqa: E402

LAYER_RE = re.compile(r"(?:layers?|blk|blocks?|h)\.(\d+)\.")


def _hash_target(path):
    """Hash korar file: directory hole shard index, na hole path."""
    if os.path.isdir(path):
        idx = os.path.join(path, "model.safetensors.index.json")
        return idx if os.path.exists(idx) else path
    return path


def edit_capability(inspect):
    """Tensor onujayi exact/lossy/refuse + dtype aggregate."""
    rows, agg = [], {}
    for t in inspect["tensors"]:
        if t.get("editable") and t.get("edit_lossy"):
            status = "lossy"
            note = ("dequant->edit->requant: scale/min notun "
                    "hisab, original number hubohu fire na; "
                    "edit result e requant error report hoy")
        elif t.get("editable"):
            status = "exact"
            note = "same-dtype storage patch/rebuild"
            if str(t["dtype"]).upper() in ("F16", "FLOAT16",
                                           "BF16", "BFLOAT16"):
                note += (" (narrow dtype: edited value oi "
                         "dtype e round hobe)")
        else:
            status = "refuse"
            note = t.get("edit_refuse_reason") or \
                "editable na (karon tensor metadata te nai)"
        rows.append({"name": t["name"], "dtype": t["dtype"],
                     "shape": t["shape"], "params": t["params"],
                     "status": status, "note": note})
        key = (t["dtype"], status)
        a = agg.setdefault(key, {"dtype": t["dtype"],
                                 "status": status, "tensors": 0,
                                 "params": 0})
        a["tensors"] += 1
        a["params"] += t["params"]
    totals = {}
    for status in ("exact", "lossy", "refuse"):
        sel = [r for r in rows if r["status"] == status]
        totals[status] = {"tensors": len(sel),
                          "params": sum(r["params"] for r in sel)}
    return {"totals": totals,
            "by_dtype": sorted(agg.values(),
                               key=lambda a: (a["status"],
                                              a["dtype"])),
            "tensors": rows}


def structure_summary(inspect):
    layers = sorted({int(m.group(1)) for t in inspect["tensors"]
                     for m in [LAYER_RE.search(t["name"].lower())]
                     if m})
    groups = {g: {"params": v["params"],
                  "tensors": len(v["tensors"])}
              for g, v in sorted(inspect["groups"].items())}
    return {
        "format": inspect["format"],
        "params": inspect["params"],
        "params_known": inspect.get("params_known", True),
        "tensor_count": inspect["tensor_count"],
        "bytes": inspect["bytes"],
        "dtype_counts": inspect["dtype_counts"],
        "layers_inferred": layers,
        "layer_count_inferred": len(layers),
        "layer_note": ("layer name pattern (layers.N/blk.N/h.N) "
                       "theke infer; name e pattern na thakle "
                       "layer ajana, guess na"),
        "groups": groups,
        "metadata": inspect.get("metadata", {}),
        "warnings": inspect.get("warnings", []),
    }


def meaning_summary(path, manifest=None, svd_cap_elems=2_000_000):
    """weight_meaning decode; manifest/dir case e honest skip."""
    if manifest:
        return {"skipped": True,
                "reason": "explicit --manifest diye meaning "
                          "decode ekhon chole na (decode_meaning "
                          "manifest ney na); inspect/edit chole, "
                          "sidecar manifest file er pashe thakle "
                          "manifest chara chalale decode hobe"}
    if os.path.isdir(path):
        return {"skipped": True,
                "reason": "directory (sharded set) diye meaning "
                          "decode chole na; index.json file path "
                          "diye chalao"}
    try:
        rep = WM.decode_meaning(path, svd_cap_elems=svd_cap_elems)
    except Exception as e:
        return {"skipped": True,
                "reason": f"meaning decode hoy nai: {e}"}
    return {
        "skipped": False,
        "params_total": rep["params_total"],
        "params_decoded": rep["params_decoded"],
        "tensors_decoded": rep["tensors_decoded"],
        "tensor_count": rep["tensor_count"],
        "groups": rep["groups"],
        "layers": rep["layers"],
        "roles": rep["roles"],
        "same_role_cosine": rep["same_role_cosine"],
        "editor_hints": rep["editor_hints"],
        "skipped_tensors": rep["skipped"],
        "honesty": rep["honesty"],
        "full": rep,
    }


def explain_samples(path, inspect, specs):
    """--explain TENSOR=VALUE, na dile default -0.041/0.560."""
    out = []
    if specs:
        for spec in specs:
            tname, _, val = spec.rpartition("=")
            try:
                out.append(WM.explain_value(path, tname, float(val)))
            except Exception as e:
                out.append({"tensor": tname, "value": val,
                            "skipped": True, "reason": str(e)})
        return out
    # default: sobcheye boro 2D editable/decode-able matrix
    cand = [t for t in inspect["tensors"]
            if len(t["shape"]) == 2 and t["params"] > 0
            and "emb" not in t["name"].lower()
            and (t.get("editable") or t.get("decode_supported"))]
    if not cand:  # embedding-i ekmatro matrix hole setai
        cand = [t for t in inspect["tensors"]
                if len(t["shape"]) == 2 and t["params"] > 0
                and (t.get("editable")
                     or t.get("decode_supported"))]
    if not cand:
        return [{"skipped": True,
                 "reason": "2D matrix tensor nai/decode hoy na, "
                           "default explain sample skip"}]
    t = max(cand, key=lambda x: x["params"])
    for v in (-0.041, 0.560):
        try:
            out.append(WM.explain_value(path, t["name"], v))
        except Exception as e:
            out.append({"tensor": t["name"], "value": v,
                        "skipped": True, "reason": str(e)})
    return out


def runtime_summary(path, fmt, enabled=True):
    """CCAI/HF-safetensors hole activation+logit lens;
    na hole honest skipped karon shoho."""
    if not enabled:
        return {"skipped": True, "reason": "--no-runtime deya"}
    if fmt in ("safetensors", "safetensors-sharded"):
        # Task Q: universal HF adapter (llama/qwen/gpt2 naming,
        # numpy, token-id probe). Unknown arch hole exact
        # karon shoho skipped, fake probe na.
        try:
            import weight_runtime_hf as RH
            tok = None
            try:
                import weight_tokenizer as WT
                tok = WT.find_for_model(path)
            except Exception:
                tok = None
            return RH.runtime_summary(
                path, tokenizer=tok,
                prompt_text="Hello world" if tok else None)
        except Exception as e:
            return {"skipped": True,
                    "reason": f"HF runtime adapter fail: {e}"}
    if fmt == "gguf":
        # 2026-12-30 L2: GGUF dequant runtime (llama/qwen2/
        # qwen3 dense). Onno arch/MoE hole skipped karon shoho.
        try:
            import weight_runtime_gguf as RG
            tok = None
            try:
                import weight_tokenizer as WT
                tok = WT.find_for_model(path)
            except Exception:
                tok = None
            return RG.runtime_summary(
                path, tokenizer=tok,
                prompt_text="Hello world" if tok else None)
        except Exception as e:
            return {"skipped": True,
                    "reason": f"GGUF runtime adapter fail: {e}"}
    if fmt == "onnx":
        # 2026-12-30 L2: ONNX graph runtime (numpy common op).
        # Unsupported op hole skipped, op naam shoho.
        try:
            import weight_runtime_onnx as RO
            return RO.runtime_summary(path)
        except Exception as e:
            return {"skipped": True,
                    "reason": f"ONNX runtime adapter fail: {e}"}
    if fmt != "ccai":
        return {"skipped": True,
                "reason": f"{fmt} runtime adapter nai (CCAI + "
                          f"HF safetensors + GGUF llama/qwen + "
                          f"ONNX graph adapter ache); "
                          f"inspect/meaning/edit universal, "
                          f"activation er jonno model runtime "
                          f"lagbe -- fake probe na"}
    try:
        import weight_activation as WA
    except Exception as e:
        return {"skipped": True,
                "reason": f"CCAI runtime adapter load hoy nai "
                          f"({e}); torch venv diye chalao: "
                          f"~/workspace/tools/tinyai-torch-venv/"
                          f"bin/python weight_master.py MODEL "
                          f"--brief out.md --json out.json"}
    try:
        model = WA.ChromaMindV2.load_ccai2(path)
        tok = WA.BpeTokenizer.load(model.cfg.vocab)
        import torch
        probe_ids = torch.tensor(
            [WA.encode("chat:97+86?", tokenizer=tok)],
            dtype=torch.long)
        act = WA.activation_report(model, tok)
        lens = [WA.logit_lens(model, tok, p) for p in (
            "chat:hi", "code:red circle on blue canvas",
            "chat:97+86?")]
    except Exception as e:
        return {"skipped": True,
                "reason": f"runtime summary fail: {e}"}
    layers = [{
        "layer": e["layer"],
        "residual_norm_in": e["residual_norm_in"],
        "residual_norm_out": e["residual_norm_out"],
        "attn_write_over_residual":
            e["attn_write_over_residual"],
        "mlp_write_over_residual": e["mlp_write_over_residual"],
        "residual_cos_in_out_mean":
            e["residual_cos_in_out_mean"],
        "gate_off_frac": e["gate_off_frac"],
        "mlp_hidden_dead_channels":
            e["sites"]["mlp_hidden"].get("dead_channels"),
    } for e in act["layers"]]
    lens_sum = []
    for L in lens:
        stages = [{"stage": s["stage"],
                   "greedy_rank": s["greedy_token_rank"],
                   "greedy_prob": s["greedy_token_prob"],
                   "top1": s["last_pos_top"][0]["text"]
                   if s["last_pos_top"] else None}
                  for s in L["stages"]]
        lens_sum.append({"prompt": L["prompt"],
                         "greedy_next": L["greedy_next"],
                         "stages": stages})
    attn = act["attention"]
    top_prev = max(attn, key=lambda a: a["to_prev_mean"]) \
        if attn else None
    top_first = max(attn, key=lambda a: a["to_first_mean"]) \
        if attn else None
    return {
        "skipped": False,
        "adapter": "ccai-chromamind (weight_activation.py)",
        "config": {"d_model": model.cfg.d_model,
                   "n_layer": model.cfg.n_layer,
                   "n_head": model.cfg.n_head,
                   "ctx": model.cfg.ctx,
                   "vocab": model.cfg.vocab,
                   "mlp": model.cfg.mlp},
        "params": model.param_count(),
        "parity_max_logit_diff": WA.parity_check(model, probe_ids),
        "probe_positions": act["total_positions"],
        "layers": layers,
        "logit_lens": lens_sum,
        "attention_top_prev_token_head": top_prev,
        "attention_top_first_token_head": top_first,
        "note": ("patching/generation full report er jonno "
                 "weight_activation.py alada chalao; master "
                 "summary te activation+lens matro"),
    }


def editor_brief(structure, meaning, capability, runtime,
                 explanations):
    known, unknown, candidates, risks = [], [], [], []
    known.append(
        f"format {structure['format']} auto-discovered, "
        f"params {structure['params']:,}"
        + ("" if structure["params_known"]
           else " (params_known=false, candidate map matro)"))
    if structure["layer_count_inferred"]:
        known.append(
            f"layer {structure['layer_count_inferred']} ta "
            f"(name theke infer: {structure['layers_inferred']})")
    else:
        unknown.append("layer structure name theke bujha jay nai")
    tot = capability["totals"]
    known.append(
        f"edit: exact {tot['exact']['tensors']} tensor / "
        f"{tot['exact']['params']:,} param, lossy "
        f"{tot['lossy']['tensors']} / {tot['lossy']['params']:,}, "
        f"refuse {tot['refuse']['tensors']} / "
        f"{tot['refuse']['params']:,}")
    if not meaning.get("skipped"):
        known.append(
            f"meaning decode {meaning['tensors_decoded']}/"
            f"{meaning['tensor_count']} tensor, "
            f"{len(meaning['editor_hints'])} hint evidence shoho")
        for h in meaning["editor_hints"][:10]:
            candidates.append(
                f"[{h['kind']}] {h['where']}: {h['evidence']} "
                f"-> probe: {h['suggested_probe']}")
        if meaning["skipped_tensors"]:
            unknown.append(
                f"{len(meaning['skipped_tensors'])} tensor "
                f"decode skip (karon JSON e)")
    else:
        unknown.append(f"meaning decode skip: {meaning['reason']}")
    if not runtime.get("skipped"):
        if runtime.get("layers"):
            known.append(
                f"runtime activation+logit lens ache, parity "
                f"diff {runtime['parity_max_logit_diff']:.2e}")
        else:
            known.append(
                f"runtime graph forward ache "
                f"({runtime.get('adapter')}), layer lens nai")
        # L0 boro rewrite hole candidate note
        if runtime["layers"]:
            l0 = runtime["layers"][0]
            candidates.append(
                f"layer0 residual cos in-out "
                f"{l0['residual_cos_in_out_mean']} -- binding "
                f"probe/edit ekhan theke suru korar candidate "
                f"(patching diye causal proof age)")
    else:
        unknown.append(f"runtime skip: {runtime['reason']}")
        unknown.append(
            "activation chara neuron/channel e word/fact label "
            "ajana (dile fake)")
    unknown.append(
        "neuron/channel er word/fact label passive+summary "
        "theke ajana; patching/ablation/SAE causal proof lagbe")
    if tot["lossy"]["tensors"]:
        risks.append(
            "lossy tensor edit e requant error asbe; choto "
            "alpha + error bound report chara edit na")
    if tot["refuse"]["tensors"]:
        risks.append(
            "refuse tensor e jor kore edit korle file noshto/"
            "fake edit hobe; convert ba adapter lagbe")
    risks.append(
        "passive hint ekai edit permission na: probe/ablation "
        "-> backup copy te edit -> frozen exam, original safe")
    risks.append(
        "single weight e word/fact thake na; meaning = role + "
        "activation + behaviour")
    return {"known": known, "unknown": unknown,
            "edit_candidates": candidates, "risks": risks}


def master_report(path, manifest=None, explain_specs=None,
                  runtime=True, svd_cap_elems=2_000_000):
    hash_path = _hash_target(path)
    before = WF.sha256(hash_path) if os.path.isfile(hash_path) \
        else None
    inspect = WF.inspect_universal(path, manifest=manifest)
    structure = structure_summary(inspect)
    meaning = meaning_summary(path, manifest=manifest,
                              svd_cap_elems=svd_cap_elems)
    capability = edit_capability(inspect)
    explanations = explain_samples(path, inspect,
                                   explain_specs or [])
    runtime_rep = runtime_summary(path, inspect["format"],
                                  enabled=runtime)
    after = WF.sha256(hash_path) if os.path.isfile(hash_path) \
        else None
    unchanged = (before == after) if before else None
    if before:
        assert unchanged, "ORIGINAL BODLE GECHE (master read-only)"
    brief = editor_brief(structure, meaning, capability,
                         runtime_rep, explanations)
    return {
        "schema": "chromamind.weight-master/1",
        "model": path,
        "format": inspect["format"],
        "sha256": before,
        "original_unchanged": unchanged,
        "structure": structure,
        "inspect": inspect,
        "meaning": meaning,
        "explain_samples": explanations,
        "edit_capability": capability,
        "runtime": runtime_rep,
        "editor_brief": brief,
    }


def render_brief(rep):
    s = rep["structure"]
    L = [f"# Weight Master Brief — {os.path.basename(rep['model'])}",
         "",
         f"- Format: **{rep['format']}** (auto-discovered) · "
         f"params **{s['params']:,}**"
         + ("" if s["params_known"] else " (known=false)")
         + f" · tensors {s['tensor_count']} · bytes {s['bytes']:,}",
         f"- Layers inferred: {s['layer_count_inferred']} "
         f"{s['layers_inferred']} · dtypes {s['dtype_counts']}",
         f"- sha256 `{str(rep['sha256'])[:16]}…` · original "
         f"unchanged: {rep['original_unchanged']}",
         ""]
    if s["metadata"]:
        L += [f"- Metadata: `{s['metadata']}`", ""]
    L += ["## Structure (group param hisab)", "",
          "| Group | Params | Tensors |", "|---|---|---|"]
    for g, v in s["groups"].items():
        L.append(f"| {g} | {v['params']:,} | {v['tensors']} |")
    L.append("")
    m = rep["meaning"]
    L += ["## Meaning decode summary", ""]
    if m.get("skipped"):
        L += [f"- Skipped: {m['reason']}", ""]
    else:
        L += [f"- Decoded {m['tensors_decoded']}/"
              f"{m['tensor_count']} tensor, params "
              f"{m['params_decoded']:,}/{m['params_total']:,}",
              f"> {m['honesty']}", "",
              "| Layer | Params | Std | Norm | Near-zero% | "
              "Outlier% |", "|---|---|---|---|---|---|"]
        for name, g in m["layers"].items():
            L.append(
                f"| {name} | {g['params']:,} | {g['std']} | "
                f"{g['norm']} | "
                f"{(g['near_zero_frac'] or 0)*100:.2f} | "
                f"{(g['outlier_frac_5mad'] or 0)*100:.3f} |")
        L += ["", "### Editor hints (evidence shoho)", ""]
        if not m["editor_hints"]:
            L.append("- Boro passive anomaly nai; behaviour "
                     "probe lagbei.")
        for h in m["editor_hints"][:15]:
            L.append(f"- **[{h['kind']}]** `{h['where']}` — "
                     f"{h['evidence']}. Probe: "
                     f"{h['suggested_probe']}")
        if m["skipped_tensors"]:
            L += ["", f"- Skipped tensor "
                  f"{len(m['skipped_tensors'])} ta (karon JSON e, "
                  f"fake number na)"]
        L.append("")
    L += ["## Explain sample value", ""]
    for e in rep["explain_samples"]:
        if e.get("skipped"):
            L.append(f"- `{e.get('tensor')}`={e.get('value')}: "
                     f"skip — {e['reason']}")
        else:
            d = e["distribution"]
            L.append(
                f"- `{e['tensor']}` = **{e['value']}**: "
                f"{e['sign']}, percentile "
                f"{d['percentile_of_value']}, |w| boro ache "
                f"{d['pct_weights_abs_bigger']}%, robust-z "
                f"{d['robust_z_mad']} -> {d['size_class']}. "
                f"{e['sign_meaning']}")
    L.append("")
    cap = rep["edit_capability"]
    L += ["## Edit capability table", "",
          "| Status | Tensors | Params |", "|---|---|---|"]
    for status in ("exact", "lossy", "refuse"):
        t = cap["totals"][status]
        L.append(f"| {status} | {t['tensors']} | "
                 f"{t['params']:,} |")
    L += ["", "| Dtype | Status | Tensors | Params |",
          "|---|---|---|---|"]
    for a in cap["by_dtype"]:
        L.append(f"| {a['dtype']} | {a['status']} | "
                 f"{a['tensors']} | {a['params']:,} |")
    refused = [r for r in cap["tensors"]
               if r["status"] == "refuse"][:15]
    if refused:
        L += ["", "Refuse sample (karon shoho):"]
        for r in refused:
            L.append(f"- `{r['name']}` {r['dtype']}: {r['note']}")
    L.append("")
    rt = rep["runtime"]
    L += ["## Runtime activation / logit lens", ""]
    if rt.get("skipped"):
        L += [f"- Skipped: {rt['reason']}", ""]
    elif not rt.get("config"):
        # ONNX graph runtime: layer table nai, graph summary
        onnx = rt.get("onnx") or {}
        L += [f"- Adapter {rt['adapter']} · nodes "
              f"{onnx.get('nodes')} · ops "
              f"{onnx.get('op_counts')} · params "
              f"{rt.get('params')}", ""]
        for name, o in (onnx.get("probe_outputs")
                        or {}).items():
            L.append(f"- output `{name}` shape {o['shape']} "
                     f"mean {o.get('mean')} std "
                     f"{o.get('std')}")
        L += [f"- {rt['note']}", ""]
    else:
        cfg = rt["config"]
        L += [f"- Adapter {rt['adapter']} · d{cfg['d_model']} "
              f"L{cfg['n_layer']} H{cfg['n_head']} "
              f"mlp{cfg['mlp']} ctx{cfg['ctx']} · parity diff "
              f"{rt['parity_max_logit_diff']:.2e} · probe "
              f"position {rt['probe_positions']}", "",
              "| Layer | resid norm in->out | attn/resid | "
              "mlp/resid | cos in-out | gate off% | dead ch |",
              "|---|---|---|---|---|---|---|"]
        for e in rt["layers"]:
            L.append(
                f"| {e['layer']} | {e['residual_norm_in']}->"
                f"{e['residual_norm_out']} | "
                f"{e['attn_write_over_residual']} | "
                f"{e['mlp_write_over_residual']} | "
                f"{e['residual_cos_in_out_mean']} | "
                f"{(e['gate_off_frac'] or 0)*100:.2f} | "
                f"{len(e['mlp_hidden_dead_channels'] or [])} |")
        if rt.get("tokenizer"):
            tk = rt["tokenizer"]
            L += [f"- Tokenizer: {tk['kind']} vocab "
                  f"{tk['vocab_size']} ({tk['source']})"
                  + (f" · warning: {tk['warnings']}"
                     if tk.get("warnings") else ""), ""]
        L += ["", "Logit lens (greedy token kon stage e rank 1):"]
        for lens in rt["logit_lens"]:
            prog = " -> ".join(
                f"{st['stage']}:r{st['greedy_rank']}"
                for st in lens["stages"])
            L.append(f"- `{lens['prompt']}` -> "
                     f"{lens['greedy_next']['text']!r} "
                     f"(p={lens['greedy_next']['prob']}): {prog}")
        L += [f"- Top prev-token head: "
              f"{rt['attention_top_prev_token_head']}",
              f"- Top first-token head: "
              f"{rt['attention_top_first_token_head']}",
              f"- {rt['note']}", ""]
    b = rep["editor_brief"]
    L += ["## Editor AI brief", "", "### Ki jana"]
    L += [f"- {x}" for x in b["known"]]
    L += ["", "### Ki ajana"]
    L += [f"- {x}" for x in b["unknown"]] or ["- (kichu na)"]
    L += ["", "### Edit candidate kothay"]
    L += [f"- {x}" for x in b["edit_candidates"]] or \
        ["- Passive candidate nai; probe theke suru"]
    L += ["", "### Risk"]
    L += [f"- {x}" for x in b["risks"]]
    L += ["", "Next order: hint -> runtime probe/ablation -> "
          "backup copy te edit recipe (weight_editor.py edit) "
          "-> frozen exam. Original kokhono edit na."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(
        description="Weight Editor master: ek command e brief")
    ap.add_argument("model")
    ap.add_argument("--brief", default=None, help="markdown out")
    ap.add_argument("--json", default=None, help="json out")
    ap.add_argument("--manifest", default=None,
                    help="raw .bin sidecar manifest")
    ap.add_argument("--explain", action="append", default=[],
                    metavar="TENSOR=VALUE")
    ap.add_argument("--no-runtime", action="store_true")
    ap.add_argument("--svd-cap-elems", type=int,
                    default=2_000_000)
    args = ap.parse_args()
    WF.guard_report_paths([args.brief, args.json],
                          [args.model, args.manifest])
    try:
        os.nice(10)
    except OSError:
        pass
    rep = master_report(args.model, manifest=args.manifest,
                        explain_specs=args.explain,
                        runtime=not args.no_runtime,
                        svd_cap_elems=args.svd_cap_elems)
    s = rep["structure"]
    cap = rep["edit_capability"]["totals"]
    print(f"format {rep['format']} params {s['params']:,} "
          f"tensors {s['tensor_count']} layers "
          f"{s['layer_count_inferred']} edit exact/"
          f"lossy/refuse {cap['exact']['tensors']}/"
          f"{cap['lossy']['tensors']}/{cap['refuse']['tensors']} "
          f"meaning {'skip' if rep['meaning'].get('skipped') else 'ok'} "
          f"runtime {'skip' if rep['runtime'].get('skipped') else 'ok'} "
          f"original_unchanged {rep['original_unchanged']}")
    if args.brief:
        with open(args.brief, "w", encoding="utf-8") as f:
            f.write(render_brief(rep))
        print("brief", args.brief)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(WF.json_safe(rep), f, indent=1,
                          ensure_ascii=False, allow_nan=False)
        print("json", args.json)
    if not args.brief and not args.json:
        print(render_brief(rep))


if __name__ == "__main__":
    main()
