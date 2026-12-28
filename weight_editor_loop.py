#!/usr/bin/env python3
"""Weight Editor LOOP: passive automatic edit candidate cycle.

Master brief (weight_master.py) -> candidate rank (evidence -
risk) -> recipe JSON auto-generate -> backup COPY te apply ->
probe exam auto compare (chat/code/math/formula/copy NLL +
greedy generation exact) -> verdict keep / keep-for-study /
reject explicit rule diye -> ledger JSONL prottek try.

Safety: original kokhono edit na (hash age-pore assert),
source == model refuse, out == model refuse. Promotion kokhono
na -- probe pass mane frozen full exam er candidate matro.
Single prompt/category flip e breakthrough claim na: keep er
jonno kompokkhe 2 category te gain lagbe.

Usage (CCAI student, torch venv):
  nice -n 19 ~/workspace/tools/tinyai-torch-venv/bin/python \
    weight_editor_loop.py --model COPY.ccai2 --source OLDER.ccai2 \
    --outdir weight-editor-experiments/loop1 \
    --ledger weight-editor-experiments/loop-ledger.jsonl \
    --json out.json --md out.md
Option: --master-json FILE (age banano master brief reuse),
--max-candidates N.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import weight_formats as WF  # noqa: E402

CATS = ("chat", "code", "math", "formula", "copy")

# Verdict rule (explicit, code + report e same):
RULE = {
    "keep": "mean NLL delta <= -0.005 AND kono category "
            "delta > +0.010 na AND generation exact-prefix "
            "count kome nai AND kompokkhe 2 category te "
            "delta < -0.002 (single flip e keep na)",
    "keep-for-study": "mean delta <= -0.002 AND kono category "
                      "delta > +0.020 na AND generation count "
                      "1 er beshi kome nai",
    "reject": "baki sob; regression floor bhanghle gain "
              "thakleo reject",
    "promotion": "kokhono na probe diye; keep mane frozen "
                 "full exam + hard audit gate er candidate",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------- candidate templates ----------------
# evidence: 3=causal patching/ablation ba prior edit probe,
# 2=runtime activation, 1=passive meaning hint.
# risk_pts: params touched + calibration/alpha risk.
# expected_gain_pts: prior probe theke anuman (0..2).
def _blend_ops(source, alpha, selects):
    return [{"op": "blend_toward", "source": source,
             "alpha": alpha, "select": s} for s in selects]


def candidate_templates(source):
    mlp = ["layers.*.gatew", "layers.*.upw", "layers.*.downw"]
    early = [f"layers.{i}.{p}" for i in (0, 1)
             for p in ("gatew", "upw", "downw")]
    return [
        {"id": "mlp-blend20", "kind": "blend",
         "evidence": 3, "expected_gain_pts": 1.9, "risk_pts": 1.2,
         "evidence_text": "edit-exp2 probe: mlp-blend20 mean "
                          "NLL delta -0.0187, formula_unseen "
                          "-0.0452 (v943<-v942); MLP knowledge "
                          "chorano (meaning rank 102-126)",
         "risk_text": "57.9% weight touched; purano dike "
                      "tana, notun shikkha harate pare",
         "recipe": {"name": "mlp-blend20",
                    "ops": _blend_ops(source, 0.20, mlp)}},
        {"id": "early-mlp-blend10", "kind": "blend",
         "evidence": 3, "expected_gain_pts": 1.2, "risk_pts": 0.7,
         "evidence_text": "patching: binding Layer0 te sesh, "
                          "digit/math L0 MLP diye (recovery "
                          "0.93); edit-exp2 early-mlp late-mlp "
                          "er cheye bhalo",
         "risk_text": "L0/L1 MLP matro touched; binding "
                      "jayga bole ulta khoti sombhob",
         "recipe": {"name": "early-mlp-blend10",
                    "ops": _blend_ops(source, 0.10, early)}},
        {"id": "rankone-rome-a03", "kind": "rank_one",
         "evidence": 3, "expected_gain_pts": 0.8, "risk_pts": 0.5,
         "evidence_text": "layer0 circuit: ROME contrast "
                          "alpha0.3 mean delta -0.006, formula "
                          "-0.010, regression choto; generation "
                          "pass ashe nai",
         "risk_text": "ek direction matro; alpha barale "
                      "chat/math khoti (alpha2.0 proof)",
         "recipe": {"name": "rankone-rome-a03", "ops": [{
             "op": "rank_one_contrast",
             "select": "layers.0.downw", "alpha": 0.3,
             "key_cats": ["formula", "math"],
             "value_cats": ["formula", "math"],
             "contrast_cats": ["chat", "code"],
             "design": "key=formula+math L0 mlp_hidden mean "
                       "- chat+code; value=L0 residual_out "
                       "last-pos mean contrast; unit outer, "
                       "alpha=Frobenius size"}]}},
        {"id": "tokemb-scale099", "kind": "scale",
         "evidence": 2, "expected_gain_pts": 1.0, "risk_pts": 1.6,
         "evidence_text": "edit-exp2: tokEmb scale0.97 NLL "
                          "gain sobcheye boro kintu calibration-"
                          "type, generation bodlay nai; "
                          "meaning: tokEmb eff.rank 48.6/192",
         "risk_text": "tied head logit calibration; knowledge "
                      "gain na, math NLL ulta kharap chilo",
         "recipe": {"name": "tokemb-scale099", "ops": [{
             "op": "scale", "alpha": 0.99, "select": "tokEmb"}]}},
        {"id": "projw5-scale099", "kind": "scale",
         "evidence": 1, "expected_gain_pts": 0.3, "risk_pts": 0.4,
         "evidence_text": "meaning hint: layers.5.projw "
                          "eff.rank 27.9/192 low; passive hint "
                          "matro, causal proof nai",
         "risk_text": "sesh layer attn output; choto scale "
                      "probe, khoti holeo choto",
         "recipe": {"name": "projw5-scale099", "ops": [{
             "op": "scale", "alpha": 0.99,
             "select": "layers.5.projw"}]}},
        {"id": "layer5-out-scale102", "kind": "scale",
         "evidence": 1, "expected_gain_pts": 0.2, "risk_pts": 0.8,
         "evidence_text": "meaning hint: layer5 norm median "
                          "er 0.76x (scale imbalance); normal "
                          "o hote pare, behaviour jachai baki",
         "risk_text": "output boro korle logit calibration "
                      "bodlate pare",
         "recipe": {"name": "layer5-out-scale102", "ops": [
             {"op": "scale", "alpha": 1.02,
              "select": "layers.5.projw"},
             {"op": "scale", "alpha": 1.02,
              "select": "layers.5.downw"}]}},
    ]


def rank_candidates(master, source):
    """Score = 2*evidence + expected_gain_pts - risk_pts
    + master-brief boost. Boost karon shoho record hoy."""
    hints = []
    runtime = {}
    if master:
        hints = (master.get("meaning") or {}).get(
            "editor_hints") or []
        runtime = master.get("runtime") or {}
    hint_where = " ".join(h.get("where", "") for h in hints)
    l0_cos = None
    if runtime.get("layers"):
        l0_cos = runtime["layers"][0].get(
            "residual_cos_in_out_mean")
    out = []
    for c in candidate_templates(source):
        boost, why = 0.0, []
        if c["id"] == "tokemb-scale099" and "tokEmb" in hint_where:
            boost += 0.5
            why.append("master hint tokEmb low-rank +0.5")
        if c["id"] == "projw5-scale099" and \
                "layers.5.projw" in hint_where:
            boost += 0.5
            why.append("master hint layers.5.projw +0.5")
        if c["id"] == "layer5-out-scale102" and \
                "layer5" in hint_where:
            boost += 0.5
            why.append("master hint layer5 imbalance +0.5")
        if c["id"] in ("early-mlp-blend10", "rankone-rome-a03") \
                and l0_cos is not None and l0_cos < 0.5:
            boost += 0.5
            why.append(f"runtime L0 cos {l0_cos} <0.5, "
                       f"binding L0 candidate +0.5")
        c = dict(c)
        c["master_boost"] = boost
        c["boost_reasons"] = why
        c["score"] = round(2 * c["evidence"]
                           + c["expected_gain_pts"]
                           - c["risk_pts"] + boost, 3)
        out.append(c)
    out.sort(key=lambda c: -c["score"])
    for i, c in enumerate(out, 1):
        c["rank"] = i
    return out


# ---------------- verdict ----------------
def gen_exact_count(gen):
    """probe_generate output theke exact-prefix count."""
    n = tot = 0
    for rows in (gen or {}).values():
        for r in rows:
            tot += 1
            n += 1 if r.get("exact_prefix") else 0
    return n, tot


def verdict(base_nll, cand_nll, base_gen, cand_gen):
    delta = {c: round(cand_nll[c] - base_nll[c], 4)
             for c in CATS}
    mean_d = round(cand_nll["mean"] - base_nll["mean"], 4)
    worst = max(delta.values())
    improved = [c for c in CATS if delta[c] < -0.002]
    b_exact, tot = gen_exact_count(base_gen)
    c_exact, _ = gen_exact_count(cand_gen)
    gen_drop = b_exact - c_exact
    reasons = []
    if mean_d <= -0.005 and worst <= 0.010 and gen_drop <= 0 \
            and len(improved) >= 2:
        v = "keep"
        reasons.append("mean gain + regression floor pass + "
                       "generation drop nai + 2+ category gain")
    elif mean_d <= -0.002 and worst <= 0.020 and gen_drop <= 1:
        v = "keep-for-study"
        reasons.append("choto gain, floor er bhetore; full "
                       "exam er age promotion na")
        if len(improved) < 2:
            reasons.append("gain 2 category te na -- single "
                           "flip breakthrough na")
    else:
        v = "reject"
        if mean_d > -0.002:
            reasons.append(f"mean delta {mean_d} gain nai/"
                           f"khub choto")
        if worst > 0.020:
            reasons.append(f"regression floor bhangse: worst "
                           f"category delta +{worst}")
        if gen_drop > 1:
            reasons.append(f"generation exact {b_exact}->"
                           f"{c_exact} drop")
    return {"verdict": v, "delta": delta, "mean_delta": mean_d,
            "worst_category_delta": worst,
            "improved_categories": improved,
            "gen_exact_base": b_exact, "gen_exact_cand": c_exact,
            "gen_total": tot, "reasons": reasons,
            "promotion": False}


# ---------------- apply + probe (CCAI) ----------------
def apply_candidate(model_path, cand, out_path):
    """Recipe backup copy te apply. Rank-one custom, baki
    universal edit (blend/scale) weight_formats diye."""
    assert os.path.abspath(out_path) != \
        os.path.abspath(model_path), "out == model refuse"
    ops = cand["recipe"]["ops"]
    if any(o["op"] == "rank_one_contrast" for o in ops):
        return _apply_rank_one(model_path, cand, out_path)
    return WF.edit_universal(model_path, cand["recipe"], out_path)


def _apply_rank_one(model_path, cand, out_path):
    import torch
    import weight_editor as WE
    import weight_layer0_circuit as LC
    op = cand["recipe"]["ops"][0]
    model = WE.ChromaMindV2.load_ccai2(model_path)
    tok = WE.tokenizer()

    def mean_hidden_resid(cats):
        hs, rs = [], []
        for cat in cats:
            for prompt, _ in WE.PROBES[cat]:
                ids = WE.encode(prompt, tokenizer=tok)
                _, cap = LC.forward_int(
                    model, torch.tensor([ids]))
                hs.append(cap["layers"][0]["mlp_hidden"][0]
                          .mean(0))
                rs.append(cap["layers"][0]["residual_out"][0][-1])
        return (torch.stack(hs).mean(0),
                torch.stack(rs).mean(0))

    fh, fr = mean_hidden_resid(op["key_cats"])
    ch, cr = mean_hidden_resid(op["contrast_cats"])
    key, val = fh - ch, fr - cr
    comp = torch.outer(key / key.norm(), val / val.norm())
    m2 = WE.clone_model(model)
    with torch.no_grad():
        m2.layers[0].downw.add_(
            op["alpha"] * comp.to(m2.layers[0].downw.dtype))
    m2.save_ccai2(out_path)
    return {"rank_one": {"key_norm": round(float(key.norm()), 4),
                         "value_norm": round(float(val.norm()), 4),
                         "alpha": op["alpha"],
                         "select": op["select"]}}


def probe_ckpt(path):
    """NLL + generation exact, weight_editor probe diye."""
    import weight_editor as WE
    model = WE.ChromaMindV2.load_ccai2(path)
    nll = WE.probe_nll(model)
    gen = WE.probe_generate(model)
    exact, tot = gen_exact_count(gen)
    samples = {c: [{"prompt": r["prompt"],
                    "output": r["output"],
                    "exact_prefix": r["exact_prefix"]}
                   for r in rows]
               for c, rows in gen.items()}
    return {"nll": nll, "gen_exact": exact, "gen_total": tot,
            "generation": samples}


# ---------------- loop ----------------
def run_loop(model_path, source, outdir, ledger_path,
             master=None, max_candidates=6,
             probe_fn=None, apply_fn=None):
    probe_fn = probe_fn or probe_ckpt
    apply_fn = apply_fn or apply_candidate
    assert os.path.abspath(source) != \
        os.path.abspath(model_path), "source == model refuse"
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.join(outdir, "recipes"), exist_ok=True)
    before = sha256(model_path)
    src_before = sha256(source)
    cands = rank_candidates(master, source)[:max_candidates]
    base = probe_fn(model_path)
    rows = []
    for cand in cands:
        recipe_path = os.path.join(
            outdir, "recipes", cand["id"] + ".json")
        with open(recipe_path, "w") as f:
            json.dump(cand["recipe"], f, indent=1)
        out_path = os.path.join(outdir, f"loop-{cand['id']}.ccai2")
        if os.path.exists(out_path):
            os.remove(out_path)  # ager loop copy, original na
        apply_info = apply_fn(model_path, cand, out_path)
        cand_probe = probe_fn(out_path)
        # verdict er jonno generation shape milano
        def _gen(p):
            return {c: [{"exact_prefix": r["exact_prefix"]}
                        for r in rows_]
                    for c, rows_ in p["generation"].items()}
        verd = verdict(base["nll"], cand_probe["nll"],
                       _gen(base), _gen(cand_probe))
        row = {
            "ts": datetime.datetime.now(
                datetime.timezone.utc).isoformat(),
            "candidate": cand["id"], "rank": cand["rank"],
            "score": cand["score"], "kind": cand["kind"],
            "evidence": cand["evidence"],
            "evidence_text": cand["evidence_text"],
            "risk_pts": cand["risk_pts"],
            "risk_text": cand["risk_text"],
            "master_boost": cand["master_boost"],
            "boost_reasons": cand["boost_reasons"],
            "recipe_file": recipe_path,
            "recipe": cand["recipe"],
            "out_file": out_path,
            "out_sha256": sha256(out_path)
            if os.path.isfile(out_path) else None,
            "apply_info": _jsonable(apply_info),
            "base_nll": base["nll"],
            "cand_nll": cand_probe["nll"],
            "gen_exact_base": base["gen_exact"],
            "gen_exact_cand": cand_probe["gen_exact"],
            "generation_cand": cand_probe["generation"],
            **verd,
        }
        rows.append(row)
        if ledger_path:
            os.makedirs(os.path.dirname(
                os.path.abspath(ledger_path)), exist_ok=True)
            with open(ledger_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        print(f"rank{cand['rank']} {cand['id']} score="
              f"{cand['score']} mean_delta={verd['mean_delta']} "
              f"worst=+{verd['worst_category_delta']} gen "
              f"{base['gen_exact']}->{cand_probe['gen_exact']} "
              f"verdict={verd['verdict']}")
    after = sha256(model_path)
    src_after = sha256(source)
    assert before == after, "ORIGINAL BODLE GECHE"
    assert src_before == src_after, "SOURCE BODLE GECHE"
    return {"schema": "chromamind.weight-editor-loop/1",
            "model": model_path, "source": source,
            "model_sha256": before, "source_sha256": src_before,
            "original_unchanged": True, "rule": RULE,
            "base": {"nll": base["nll"],
                     "gen_exact": base["gen_exact"],
                     "gen_total": base["gen_total"],
                     "generation": base["generation"]},
            "candidates": rows,
            "promotion": False}


def _jsonable(x):
    try:
        json.dumps(x)
        return x
    except Exception:
        return str(x)[:500]


def render_md(rep):
    L = ["# Weight Editor Loop — ek round", "",
         f"- Model (backup copy): `{rep['model']}`",
         f"- Source (older): `{rep['source']}`",
         f"- Original unchanged: **{rep['original_unchanged']}**"
         f" · promotion: **na**", "",
         "## Verdict rule (explicit)", ""]
    for k, v in rep["rule"].items():
        L.append(f"- **{k}**: {v}")
    b = rep["base"]
    L += ["", "## Base probe", "",
          f"NLL {b['nll']} · generation exact-prefix "
          f"{b['gen_exact']}/{b['gen_total']}", "",
          "## Candidate table (rank onujayi)", "",
          "| Rank | Candidate | Score | Mean Δ | Worst cat Δ |"
          " Gen exact | Verdict |",
          "|---:|---|---:|---:|---:|---|---|"]
    for r in rep["candidates"]:
        L.append(f"| {r['rank']} | {r['candidate']} | "
                 f"{r['score']} | {r['mean_delta']} | "
                 f"+{r['worst_category_delta']} | "
                 f"{r['gen_exact_base']}->{r['gen_exact_cand']} "
                 f"| **{r['verdict']}** |")
    L += ["", "## Prottek candidate details", ""]
    for r in rep["candidates"]:
        L += [f"### {r['rank']}. {r['candidate']} — "
              f"{r['verdict']}", "",
              f"- Evidence ({r['evidence']}/3): "
              f"{r['evidence_text']}",
              f"- Risk ({r['risk_pts']} pts): {r['risk_text']}",
              f"- Master boost: {r['master_boost']} "
              f"{r['boost_reasons']}",
              f"- Recipe: `{r['recipe_file']}` · out: "
              f"`{r['out_file']}`",
              f"- NLL base {r['base_nll']}",
              f"- NLL cand {r['cand_nll']}",
              f"- Delta {r['delta']} · improved "
              f"{r['improved_categories']}",
              f"- Karon: {'; '.join(r['reasons'])}", ""]
        for cat in CATS:
            for g in r["generation_cand"].get(cat, []):
                mark = "✅" if g["exact_prefix"] else "❌"
                L.append(f"  - {mark} [{cat}] `{g['prompt']}` "
                         f"-> `{g['output'][:110]}`")
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--ledger", default=None)
    ap.add_argument("--master-json", default=None)
    ap.add_argument("--max-candidates", type=int, default=6)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    master = None
    if args.master_json:
        with open(args.master_json) as f:
            master = json.load(f)
    else:
        import weight_master as WM
        master = WM.master_report(args.model, runtime=True)
    rep = run_loop(args.model, args.source, args.outdir,
                   args.ledger, master=master,
                   max_candidates=args.max_candidates)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rep, f, indent=1)
    if args.md:
        with open(args.md, "w") as f:
            f.write(render_md(rep))
    print("loop done:", [(r["candidate"], r["verdict"])
                         for r in rep["candidates"]],
          "original_unchanged", rep["original_unchanged"])


if __name__ == "__main__":
    main()
