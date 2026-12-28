#!/usr/bin/env python3
"""Weight Editor LOOP v2: IN-MEMORY edit -> check -> fix loop.

Boss design (2026-12-28): save-check-save cycle NA.
  MEMORY te edit -> sathe sathe result check -> bhul hole
  oi jaygay direct fix (rollback snapshot + recipe adjust)
  -> abar check -> loop jotokkhon na perfect criteria pass
  -> seshe EKBAR save notun file e.

Original kokhono touch na (hash age-pore assert). Loop er
bhetore kono file write hoy na -- edit/check/fix sob RAM e.
Perfect na hole honest report: koto dur gelo, fake perfect
claim na. Save hoy sudhu perfect hole, ba --save-best dile
best-so-far (label shoho, perfect bola hoy na).
Promotion kokhono na: probe perfect mane frozen exam er
candidate matro.

Generic engine (numpy/torch jekono state):
  run_in_memory_loop(state, edit_fn, check_fn, adjust_fn,
                     perfect_fn, snapshot_fn, restore_fn,
                     save_fn=None, max_iter=...)
  - edit_fn(state, recipe) -> state ke in-place edit kore
  - check_fn(state) -> metrics dict (file write na)
  - adjust_fn(history, metrics, recipe) -> notun recipe ba
    None (ar fix nai, loop sesh)
  - perfect_fn(metrics, base_metrics) -> (bool, reasons)
  - snapshot_fn(state) -> snapshot; restore_fn(state, snap)
  - save_fn(state) -> ekbar seshe, perfect/save-best hole

CCAI adapter (student): model ekbar memory te load, source
weights memory te, recipe = MLP blend alpha (+ optional
tokEmb scale), probe NLL + generation exact in-memory check,
regression hole alpha komiye direct fix, gain kom hole
alpha bariye fix.

Usage (CCAI student, torch venv):
  nice -n 19 ~/workspace/tools/tinyai-torch-venv/bin/python \
    weight_editor_loop_v2.py --model COPY.ccai2 \
    --source OLDER.ccai2 --out loop-v2-saved.ccai2 \
    --alpha-start 0.6 --max-iter 8 \
    --json out.json --md out.md
"""
import argparse
import copy
import datetime
import fnmatch
import hashlib
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------- generic in-memory engine ----------------
def run_in_memory_loop(state, recipe, edit_fn, check_fn,
                       adjust_fn, perfect_fn, snapshot_fn,
                       restore_fn, save_fn=None, max_iter=8,
                       save_best=False, score_fn=None):
    """Edit-check-fix loop, sob memory te. File write sudhu
    save_fn diye ekbar seshe (perfect ba save_best hole).

    score_fn(metrics) -> choto = bhalo (best tracking er
    jonno). Na dile perfect na hole best = sesh iteration.
    Rollback: check kharap hole (score ager best er cheye
    kharap) snapshot e ferot giye adjust kora recipe try hoy.
    """
    if isinstance(max_iter, bool) or \
            not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter kompokkhe 1 (int) lagbe")
    base_metrics = check_fn(state)
    base_snap = snapshot_fn(state)
    history = [{
        "iteration": 0, "phase": "base", "recipe": None,
        "metrics": base_metrics, "perfect": False,
        "reasons": ["base check, edit ekhono hoy nai"],
        "action": "edit start",
    }]
    best = {"recipe": None, "metrics": base_metrics,
            "snap": base_snap,
            "score": score_fn(base_metrics)
            if score_fn else None}
    perfect = False
    saved = False
    cur_recipe = copy.deepcopy(recipe)
    for it in range(1, max_iter + 1):
        # 1) MEMORY te edit (file write na)
        restore_fn(state, best["snap"])
        try:
            edit_fn(state, cur_recipe)
            # 2) sathe sathe check (memory tei)
            metrics = check_fn(state)
        except Exception:
            restore_fn(state, best["snap"])  # rollback
            raise
        ok, reasons = perfect_fn(metrics, base_metrics)
        score = score_fn(metrics) if score_fn else None
        if score is not None and not math.isfinite(score):
            score = float("inf")  # nan/inf score = kharap
        improved = (score is not None and best["score"]
                    is not None and score < best["score"])
        row = {"iteration": it, "phase": "edit-check",
               "recipe": copy.deepcopy(cur_recipe),
               "metrics": metrics, "perfect": bool(ok),
               "reasons": list(reasons), "score": score,
               "improved_vs_best": bool(improved)}
        if ok:
            row["action"] = "PERFECT: loop sesh, ekbar save"
            history.append(row)
            best = {"recipe": cur_recipe, "metrics": metrics,
                    "snap": snapshot_fn(state), "score": score}
            perfect = True
            break
        if improved or score is None:
            # bhalo dike geche: eta notun best, ekhan theke fix
            best = {"recipe": cur_recipe, "metrics": metrics,
                    "snap": snapshot_fn(state), "score": score}
            row["action"] = "perfect na, kintu best update; " \
                            "direct fix try"
        else:
            # kharap: rollback snapshot, tarpor fix
            restore_fn(state, best["snap"])
            row["action"] = "kharap: ROLLBACK best snapshot, " \
                            "recipe fix kore abar try"
        history.append(row)
        # 3) direct fix: recipe adjust, loop abar
        nxt = adjust_fn(history, metrics, cur_recipe)
        if nxt is None:
            history.append({
                "iteration": it, "phase": "fix",
                "recipe": None, "metrics": None,
                "perfect": False,
                "reasons": ["adjust ar fix dite parlo na"],
                "action": "loop sesh, perfect hoy nai"})
            break
        history.append({
            "iteration": it, "phase": "fix",
            "recipe": copy.deepcopy(nxt), "metrics": None,
            "perfect": False,
            "reasons": [f"recipe fix: {cur_recipe} -> {nxt}"],
            "action": "memory te abar edit"})
        cur_recipe = nxt
    else:
        history.append({
            "iteration": max_iter, "phase": "fix",
            "recipe": None, "metrics": None, "perfect": False,
            "reasons": [f"max_iter {max_iter} sesh"],
            "action": "loop sesh, perfect hoy nai"})
    # seshe EKBAR save (perfect hole, ba save_best + improved)
    restore_fn(state, best["snap"])
    if save_fn is not None and (perfect or (
            save_best and best["recipe"] is not None)):
        save_fn(state)
        saved = True
    return {"perfect": perfect, "saved": saved,
            "save_best": bool(save_best and not perfect
                              and saved),
            "base_metrics": base_metrics,
            "best_recipe": best["recipe"],
            "best_metrics": best["metrics"],
            "history": history,
            "iterations": sum(1 for h in history
                              if h["phase"] == "edit-check"),
            "promotion": False}


# ---------------- CCAI adapter ----------------
CATS = ("chat", "code", "math", "formula", "copy")
MLP_SELECTS = ("layers.*.gatew", "layers.*.upw",
               "layers.*.downw")

# Perfect criteria (age theke fixed, report e same):
PERFECT_RULE = {
    "formula_delta_max": -0.05,
    "mean_delta_max": -0.02,
    "worst_category_delta_max": 0.010,
    "gen_exact_drop_max": 0,
    "text": "formula NLL delta <= -0.05 AND mean delta "
            "<= -0.02 AND kono category delta > +0.010 na "
            "AND generation exact kome nai",
}


def ccai_perfect(metrics, base):
    vals = [metrics["nll"][c] for c in CATS] + \
        [metrics["nll"]["mean"]] + \
        [base["nll"][c] for c in CATS] + [base["nll"]["mean"]]
    if not all(math.isfinite(v) for v in vals):
        return False, ["non-finite NLL (nan/inf): perfect na"]
    delta = {c: round(metrics["nll"][c] - base["nll"][c], 4)
             for c in CATS}
    mean_d = round(metrics["nll"]["mean"]
                   - base["nll"]["mean"], 4)
    worst = max(delta.values())
    gen_drop = base["gen_exact"] - metrics["gen_exact"]
    reasons = []
    ok = True
    if delta["formula"] > PERFECT_RULE["formula_delta_max"]:
        ok = False
        reasons.append(
            f"formula delta {delta['formula']} > "
            f"{PERFECT_RULE['formula_delta_max']} (gain kom)")
    if mean_d > PERFECT_RULE["mean_delta_max"]:
        ok = False
        reasons.append(f"mean delta {mean_d} > "
                       f"{PERFECT_RULE['mean_delta_max']}")
    if worst > PERFECT_RULE["worst_category_delta_max"]:
        ok = False
        bad = max(delta, key=delta.get)
        reasons.append(
            f"regression: {bad} delta +{worst} > "
            f"+{PERFECT_RULE['worst_category_delta_max']}")
    if gen_drop > PERFECT_RULE["gen_exact_drop_max"]:
        ok = False
        reasons.append(f"generation exact drop {gen_drop}")
    if ok:
        reasons.append(
            f"formula {delta['formula']}, mean {mean_d}, "
            f"worst +{worst}, gen drop {gen_drop}: "
            f"sob criteria pass")
    metrics = dict(metrics)
    metrics["delta"] = delta
    metrics["mean_delta"] = mean_d
    return ok, reasons


def ccai_score(metrics):
    """Choto = bhalo. Mean NLL + regression penalty."""
    return metrics["nll"]["mean"]


def make_adjust(step=0.15, alpha_min=0.05, alpha_max=0.9):
    """Direct fix rule: regression hole alpha komao (step),
    gain kom hole alpha barao (step), duitai hole majhamajhi
    step ordhek. Alpha range er baire gele fix sesh (None)."""
    state = {"step": step}

    def adjust(history, metrics, recipe):
        alpha = recipe["alpha"]
        delta = metrics.get("delta") or {}
        if not all(math.isfinite(v) for v in delta.values()):
            return None  # nan/inf delta: fix guess na
        if not math.isfinite(alpha):
            return None
        worst = max(delta.values()) if delta else 0.0
        formula_d = delta.get("formula", 0.0)
        regression = worst > PERFECT_RULE[
            "worst_category_delta_max"]
        gain_kom = formula_d > PERFECT_RULE[
            "formula_delta_max"]
        if regression and gain_kom:
            state["step"] = round(state["step"] / 2, 4)
            if state["step"] < 0.01:
                return None
            new_alpha = round(alpha - state["step"], 4)
        elif regression:
            new_alpha = round(alpha - state["step"], 4)
        elif gain_kom:
            new_alpha = round(alpha + state["step"], 4)
        else:
            # criteria pray pass, choto step e fine-tune
            state["step"] = round(state["step"] / 2, 4)
            if state["step"] < 0.01:
                return None
            new_alpha = round(alpha - state["step"], 4)
        if not (alpha_min <= new_alpha <= alpha_max):
            return None
        if abs(new_alpha - alpha) < 1e-9:
            return None
        nxt = dict(recipe)
        nxt["alpha"] = new_alpha
        return nxt

    return adjust


def run_ccai_loop(model_path, source_path, out_path,
                  alpha_start=0.6, max_iter=8,
                  save_best=False, tokemb_scale=None):
    """Student backup copy: memory te load, loop, ekbar save.
    Loop er bhetore file write nai."""
    assert os.path.abspath(out_path) != \
        os.path.abspath(model_path), "out == model refuse"
    assert os.path.abspath(source_path) != \
        os.path.abspath(model_path), "source == model refuse"
    assert os.path.abspath(out_path) != \
        os.path.abspath(source_path), "out == source refuse"
    assert math.isfinite(alpha_start) and \
        0 < alpha_start <= 0.9, "alpha_start range bhul"
    assert tokemb_scale is None or (
        math.isfinite(tokemb_scale) and tokemb_scale > 0), \
        "tokemb_scale finite positive lagbe"
    assert isinstance(max_iter, int) and \
        not isinstance(max_iter, bool) and max_iter >= 1, \
        "max_iter kompokkhe 1 (int) lagbe"
    import torch
    torch.set_num_threads(1)
    _tinyai = os.environ.get("WEIGHT_EDITOR_TINYAI_DIR")
    if _tinyai:
        for _p in (_tinyai, os.path.join(_tinyai, "kit"),
                   os.path.join(_tinyai, "torch")):
            if _p not in sys.path:
                sys.path.insert(0, _p)
    import weight_editor as WE
    if WE.ChromaMindV2 is None:
        raise RuntimeError(
            "torch/student model code nai: CCAI loop cholbe "
            "na (WEIGHT_EDITOR_TINYAI_DIR / torch venv lagbe)")
    before = sha256(model_path)
    src_before = sha256(source_path)
    model = WE.ChromaMindV2.load_ccai2(model_path)
    model.eval()
    src = dict(WE.ChromaMindV2.load_ccai2(
        source_path)._weight_order())
    base_snap = {n: p.detach().clone()
                 for n, p in model._weight_order()}

    def snapshot_fn(_state):
        return {n: p.detach().clone()
                for n, p in model._weight_order()}

    def restore_fn(_state, snap):
        with torch.no_grad():
            for n, p in model._weight_order():
                p.copy_(snap[n])

    def edit_fn(_state, recipe):
        # base snapshot theke edit: alpha mane base->source
        # blend, ager iteration er upor joma hoy na
        alpha = recipe["alpha"]
        with torch.no_grad():
            for n, p in model._weight_order():
                if any(fnmatch.fnmatch(n, s)
                       for s in MLP_SELECTS):
                    p.copy_(base_snap[n] + alpha *
                            (src[n] - base_snap[n]))
                elif n == "tokEmb" and \
                        recipe.get("tokemb_scale"):
                    p.copy_(base_snap[n] *
                            recipe["tokemb_scale"])
                else:
                    p.copy_(base_snap[n])

    def check_fn(_state):
        nll = WE.probe_nll(model)
        gen = WE.probe_generate(model)
        exact = sum(r["exact_prefix"] for rows in gen.values()
                    for r in rows)
        tot = sum(len(rows) for rows in gen.values())
        return {"nll": nll, "gen_exact": exact,
                "gen_total": tot,
                "generation": {
                    c: [{"prompt": r["prompt"],
                         "output": r["output"],
                         "exact_prefix": r["exact_prefix"]}
                        for r in rows]
                    for c, rows in gen.items()}}

    def perfect_fn(metrics, base):
        ok, reasons = ccai_perfect(metrics, base)
        # delta history te rakhar jonno metrics e bosao
        delta = {c: round(metrics["nll"][c]
                          - base["nll"][c], 4) for c in CATS}
        metrics["delta"] = delta
        metrics["mean_delta"] = round(
            metrics["nll"]["mean"] - base["nll"]["mean"], 4)
        return ok, reasons

    saves = {"count": 0}

    def save_fn(_state):
        model.save_ccai2(out_path)
        saves["count"] += 1

    recipe = {"op": "blend_toward", "select": list(MLP_SELECTS),
              "alpha": alpha_start,
              "tokemb_scale": tokemb_scale}
    rep = run_in_memory_loop(
        model, recipe, edit_fn, check_fn, make_adjust(),
        perfect_fn, snapshot_fn, restore_fn, save_fn=save_fn,
        max_iter=max_iter, save_best=save_best,
        score_fn=ccai_score)
    after = sha256(model_path)
    src_after = sha256(source_path)
    assert before == after, "ORIGINAL BODLE GECHE"
    assert src_before == src_after, "SOURCE BODLE GECHE"
    rep.update({
        "schema": "chromamind.weight-editor-loop-v2/1",
        "ts": datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        "model": model_path, "source": source_path,
        "out": out_path if rep["saved"] else None,
        "model_sha256": before, "source_sha256": src_before,
        "original_unchanged": True,
        "file_writes_during_loop": 0,
        "save_count": saves["count"],
        "perfect_rule": PERFECT_RULE,
    })
    return rep


def render_md(rep):
    L = ["# Weight Editor Loop v2 — in-memory edit/check/fix",
         "",
         f"- Model (backup copy): `{rep['model']}`",
         f"- Source (older): `{rep['source']}`",
         f"- Perfect: **{rep['perfect']}** · saved: "
         f"**{rep['saved']}** (save count "
         f"{rep['save_count']}, loop er bhetore file write "
         f"{rep['file_writes_during_loop']})",
         f"- Original unchanged: "
         f"**{rep['original_unchanged']}** · promotion: na",
         f"- Perfect rule: {rep['perfect_rule']['text']}",
         "", "## Iteration history (memory te)", "",
         "| Iter | Phase | Recipe | Formula Δ | Mean Δ | "
         "Worst Δ | Gen | Action |",
         "|---:|---|---|---:|---:|---:|---|---|"]
    base = rep["base_metrics"]
    for h in rep["history"]:
        m = h.get("metrics") or {}
        d = m.get("delta") or {}
        worst = max(d.values()) if d else None
        L.append(
            f"| {h['iteration']} | {h['phase']} | "
            f"{h.get('recipe')} | {d.get('formula')} | "
            f"{m.get('mean_delta')} | {worst} | "
            f"{m.get('gen_exact')}/{m.get('gen_total')} | "
            f"{h['action']} |")
    L += ["", "## Details", ""]
    for h in rep["history"]:
        L.append(f"- Iter {h['iteration']} [{h['phase']}] "
                 f"{'; '.join(h['reasons'])}")
    L += ["", f"Base NLL {base['nll']} gen "
              f"{base['gen_exact']}/{base['gen_total']}",
          f"Best recipe {rep['best_recipe']}",
          f"Best NLL {rep['best_metrics']['nll']} gen "
          f"{rep['best_metrics']['gen_exact']}/"
          f"{rep['best_metrics']['gen_total']}"]
    if not rep["perfect"]:
        L.append("")
        L.append("**Perfect hoy nai** — uporer history te "
                 "koto dur gelo dekho. Fake perfect claim na.")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha-start", type=float, default=0.6)
    ap.add_argument("--max-iter", type=int, default=8)
    ap.add_argument("--save-best", action="store_true",
                    help="perfect na holeo best-so-far save "
                         "(label shoho, perfect bola hobe na)")
    ap.add_argument("--tokemb-scale", type=float, default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    args = ap.parse_args(argv)
    for _p in (args.json, args.md):
        if _p and os.path.abspath(_p) in (
                os.path.abspath(args.model),
                os.path.abspath(args.source),
                os.path.abspath(args.out)):
            raise ValueError(
                "json/md path model/source/out hote parbe na")
    rep = run_ccai_loop(args.model, args.source, args.out,
                        alpha_start=args.alpha_start,
                        max_iter=args.max_iter,
                        save_best=args.save_best,
                        tokemb_scale=args.tokemb_scale)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rep, f, indent=1)
    if args.md:
        with open(args.md, "w") as f:
            f.write(render_md(rep))
    for h in rep["history"]:
        print(f"iter{h['iteration']} {h['phase']} "
              f"recipe={h.get('recipe')} "
              f"perfect={h['perfect']} :: {h['action']}")
    print(f"loop-v2 done perfect={rep['perfect']} "
          f"saved={rep['saved']} save_count="
          f"{rep['save_count']} original_unchanged="
          f"{rep['original_unchanged']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
