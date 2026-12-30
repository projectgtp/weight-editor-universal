#!/usr/bin/env python3
"""Weight Editor LOOP v2: IN-MEMORY edit -> check -> fix loop.

Boss design (2026-12-28): save-check-save cycle NA.
  MEMORY te edit -> sathe sathe result check -> bhul hole
  oi jaygay direct fix (rollback snapshot + recipe adjust)
  -> abar check -> loop jotokkhon na perfect criteria pass
  -> seshe EKBAR save notun file e.

L3 upgrade (2026-12-30):
  1. Multi-target: ekadhik category target eksathe, perfect
     = SOB target pass + proti category regression floor
     (worst-category cap), sudhu mean na.
  2. Auto recipe search: grid / coordinate-descent diye
     alpha (+ tokemb_scale) nije khuje, rollback snapshot,
     best-so-far tracking, file write sudhu perfect ba
     explicit --save-best e.
  3. Frozen exam gate (optional, --exam-gate): held-out
     exam set (probe prompt theke disjoint) save er age
     check; base er tulonay floor er beshi regression hole
     save refuse / loop continue. Label honest: eta
     self-contained held-out gate, canonical frozen exam
     (kit/exam.py, file-based v1 params) na -- seta
     in-memory v2 model e file-write chara chole na, tai
     callback (exam_fn) diye baire theke jog kora jay.
  4. Per-category regression floor configurable, NaN/Inf
     refuse, iteration history strict JSON.

Original kokhono touch na (hash age-pore assert). Loop er
bhetore kono file write hoy na -- edit/check/fix sob RAM e.
Perfect na hole honest report: koto dur gelo, fake perfect
claim na. Save hoy sudhu perfect hole, ba --save-best dile
best-so-far (label shoho, perfect bola hoy na).
Promotion kokhono na: probe perfect mane frozen exam er
candidate matro, skill proof na.

Generic engine (numpy/torch jekono state):
  run_in_memory_loop(state, recipe, edit_fn, check_fn,
                     adjust_fn, perfect_fn, snapshot_fn,
                     restore_fn, save_fn=None, max_iter=...,
                     exam_fn=None, exam_gate_fn=None)
  run_recipe_search(state, recipe, edit_fn, check_fn,
                    perfect_fn, snapshot_fn, restore_fn,
                    strategy="grid"|"coordinate", ...)
  - edit_fn(state, recipe) -> state ke in-place edit kore
  - check_fn(state) -> metrics dict (file write na)
  - adjust_fn(history, metrics, recipe) -> notun recipe ba
    None (ar fix nai, loop sesh)
  - perfect_fn(metrics, base_metrics) -> (bool, reasons)
  - exam_fn(state) -> held-out metrics;
    exam_gate_fn(exam, base_exam) -> (bool, reasons)
  - snapshot_fn(state) -> snapshot; restore_fn(state, snap)
  - save_fn(state) -> ekbar seshe, perfect/save-best hole

CCAI adapter (student): model ekbar memory te load, source
weights memory te, recipe = MLP blend alpha (+ optional
tokEmb scale), probe NLL + generation exact in-memory check,
regression hole alpha komiye direct fix, gain kom hole
alpha bariye fix; ba --search grid/coordinate auto search.

Usage (CCAI student, torch venv):
  nice -n 19 ~/workspace/tools/tinyai-torch-venv/bin/python \
    weight_editor_loop_v2.py --model COPY.ccai2 \
    --source OLDER.ccai2 --out loop-v2-saved.ccai2 \
    --alpha-start 0.6 --max-iter 8 \
    --json out.json --md out.md
  # L3: multi-target + coordinate search + exam gate
  ... --search coordinate --coord-step 0.15 \
    --targets formula:-0.05,code:-0.02,math:-0.005 \
    --floors copy:0.008 --exam-gate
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


# ---------------- shared helpers ----------------
def _is_finite_number(v):
    return isinstance(v, (int, float)) \
        and not isinstance(v, bool) and math.isfinite(v)


def _has_nonfinite(obj):
    """Nested dict/list e nan/inf ache kina (exam refuse)."""
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_has_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_nonfinite(v) for v in obj)
    return False


def _json_safe(obj):
    """Strict JSON er jonno nan/inf -> None (history JSON e
    NaN/Infinity token thakbe na)."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def history_to_json(history):
    """Iteration history strict JSON string (allow_nan=False)."""
    return json.dumps(_json_safe(history), indent=1,
                      allow_nan=False)


def _recipe_key(recipe):
    return json.dumps(_json_safe(recipe), sort_keys=True,
                      default=str)


def _exam_check(exam_fn, exam_gate_fn, state, base_exam):
    """Held-out exam gate: (ok, reasons, exam_metrics).
    Non-finite exam metric = refuse, gate_fn jai boluk."""
    exam = exam_fn(state)
    if _has_nonfinite(exam):
        return False, ["exam metric non-finite (nan/inf): "
                       "save refuse"], exam
    ok, reasons = exam_gate_fn(exam, base_exam)
    return bool(ok), list(reasons), exam


def _finalize_save(state, best, perfect, save_best, save_fn,
                   restore_fn, exam_fn=None,
                   exam_gate_fn=None, base_exam=None,
                   exam_already_passed=False):
    """Seshe EKBAR save. Perfect (exam shoho pass) hole save;
    save_best hole age exam gate (thakle) -- regression hole
    save refuse. Return (saved, exam_info)."""
    exam_info = {"enabled": exam_fn is not None,
                 "passed": None, "refused_save": False,
                 "reasons": [], "metrics": None}
    restore_fn(state, best["snap"])
    want_save = perfect or (save_best
                            and best["recipe"] is not None)
    if not want_save or save_fn is None:
        if exam_fn is not None and exam_already_passed:
            exam_info["passed"] = True
        return False, exam_info
    if exam_fn is not None and not exam_already_passed:
        ok, reasons, exam = _exam_check(
            exam_fn, exam_gate_fn, state, base_exam)
        exam_info.update({"passed": ok, "reasons": reasons,
                          "metrics": exam})
        if not ok:
            exam_info["refused_save"] = True
            return False, exam_info
    elif exam_fn is not None:
        exam_info["passed"] = True
    save_fn(state)
    return True, exam_info


def _validate_max(n, name):
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"{name} kompokkhe 1 (int) lagbe")


# ---------------- generic in-memory engine ----------------
def run_in_memory_loop(state, recipe, edit_fn, check_fn,
                       adjust_fn, perfect_fn, snapshot_fn,
                       restore_fn, save_fn=None, max_iter=8,
                       save_best=False, score_fn=None,
                       exam_fn=None, exam_gate_fn=None,
                       exam_label=None):
    """Edit-check-fix loop, sob memory te. File write sudhu
    save_fn diye ekbar seshe (perfect ba save_best hole).

    score_fn(metrics) -> choto = bhalo (best tracking er
    jonno). Na dile perfect na hole best = sesh iteration.
    Rollback: check kharap hole (score ager best er cheye
    kharap) snapshot e ferot giye adjust kora recipe try hoy.
    Exam gate thakle: probe-perfect candidate save er age
    held-out exam e pass korte hobe; fail hole perfect na,
    loop continue (adjust diye fix); save_best eo exam
    regression hole save refuse.
    """
    _validate_max(max_iter, "max_iter")
    if (exam_fn is None) != (exam_gate_fn is None):
        raise ValueError("exam_fn + exam_gate_fn eksathe lagbe")
    base_metrics = check_fn(state)
    base_snap = snapshot_fn(state)
    base_exam = exam_fn(state) if exam_fn else None
    if base_exam is not None and _has_nonfinite(base_exam):
        raise ValueError("base exam metric non-finite: "
                         "gate cholbe na")
    history = [{
        "iteration": 0, "phase": "base", "recipe": None,
        "metrics": base_metrics, "perfect": False,
        "probe_perfect": False,
        "reasons": ["base check, edit ekhono hoy nai"],
        "action": "edit start",
    }]
    best = {"recipe": None, "metrics": base_metrics,
            "snap": base_snap,
            "score": score_fn(base_metrics)
            if score_fn else None}
    if best["score"] is not None and \
            not math.isfinite(best["score"]):
        best["score"] = float("inf")
    perfect = False
    probe_perfect = False
    exam_passed = False
    exam_evals = 0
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
        probe_ok, reasons = perfect_fn(metrics, base_metrics)
        reasons = list(reasons)
        ok = bool(probe_ok)
        exam_row = None
        if probe_ok and exam_fn is not None:
            # 3) save er age frozen/held-out exam gate
            exam_evals += 1
            exam_ok, exam_reasons, exam = _exam_check(
                exam_fn, exam_gate_fn, state, base_exam)
            exam_row = {"metrics": exam, "passed": exam_ok,
                        "reasons": exam_reasons,
                        "label": exam_label}
            reasons += [f"exam gate: {r}"
                        for r in exam_reasons]
            ok = exam_ok
            exam_passed = exam_ok
        probe_perfect = probe_perfect or bool(probe_ok)
        score = score_fn(metrics) if score_fn else None
        if score is not None and not math.isfinite(score):
            score = float("inf")  # nan/inf score = kharap
        improved = (score is not None and best["score"]
                    is not None and score < best["score"])
        row = {"iteration": it, "phase": "edit-check",
               "recipe": copy.deepcopy(cur_recipe),
               "metrics": metrics, "perfect": bool(ok),
               "probe_perfect": bool(probe_ok),
               "reasons": reasons, "score": score,
               "improved_vs_best": bool(improved),
               "exam": exam_row}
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
            if probe_ok and exam_fn is not None:
                row["action"] = "probe perfect kintu EXAM " \
                    "GATE fail: save na, loop continue fix"
        else:
            # kharap: rollback snapshot, tarpor fix
            restore_fn(state, best["snap"])
            row["action"] = "kharap: ROLLBACK best snapshot, " \
                            "recipe fix kore abar try"
            if probe_ok and exam_fn is not None:
                row["action"] = "probe perfect kintu EXAM " \
                    "GATE fail: ROLLBACK, save na, fix try"
        history.append(row)
        # 4) direct fix: recipe adjust, loop abar
        nxt = adjust_fn(history, metrics, cur_recipe)
        if nxt is None or _recipe_key(nxt) == \
                _recipe_key(cur_recipe):
            history.append({
                "iteration": it, "phase": "fix",
                "recipe": None, "metrics": None,
                "perfect": False, "probe_perfect": False,
                "reasons": ["adjust ar fix dite parlo na"],
                "action": "loop sesh, perfect hoy nai"})
            break
        history.append({
            "iteration": it, "phase": "fix",
            "recipe": copy.deepcopy(nxt), "metrics": None,
            "perfect": False, "probe_perfect": False,
            "reasons": [f"recipe fix: {cur_recipe} -> {nxt}"],
            "action": "memory te abar edit"})
        cur_recipe = nxt
    else:
        history.append({
            "iteration": max_iter, "phase": "fix",
            "recipe": None, "metrics": None, "perfect": False,
            "probe_perfect": False,
            "reasons": [f"max_iter {max_iter} sesh"],
            "action": "loop sesh, perfect hoy nai"})
    # seshe EKBAR save (perfect hole, ba save_best + exam ok)
    saved, exam_info = _finalize_save(
        state, best, perfect, save_best, save_fn, restore_fn,
        exam_fn, exam_gate_fn, base_exam,
        exam_already_passed=bool(perfect and exam_passed))
    exam_info.update({"label": exam_label,
                      "base_metrics": base_exam,
                      "evaluations": exam_evals})
    return {"perfect": perfect,
            "probe_perfect": probe_perfect, "saved": saved,
            "save_best": bool(save_best and not perfect
                              and saved),
            "base_metrics": base_metrics,
            "best_recipe": best["recipe"],
            "best_metrics": best["metrics"],
            "best_score": best["score"],
            "history": history,
            "iterations": sum(1 for h in history
                              if h["phase"] == "edit-check"),
            "exam_gate": exam_info,
            "promotion": False}


# ---------------- auto recipe search ----------------
def run_recipe_search(state, recipe, edit_fn, check_fn,
                      perfect_fn, snapshot_fn, restore_fn,
                      save_fn=None, max_evals=16,
                      save_best=False, score_fn=None,
                      strategy="coordinate", candidates=None,
                      param_steps=None, param_bounds=None,
                      min_step=0.01, exam_fn=None,
                      exam_gate_fn=None, exam_label=None):
    """Auto recipe search, sob memory te, rollback snapshot.

    strategy="grid": candidates list ek ek kore evaluate,
      perfect (exam shoho) pele theme jay.
    strategy="coordinate": initial recipe theke proti numeric
      param e +/- step neighbor try; score bhalo hole center
      sore, na hole step ordhek; min_step/max_evals e sesh.
      param_steps={"alpha": 0.15, "tokemb_scale": 0.01},
      param_bounds={"alpha": (0.05, 0.9), ...}.
    Proti candidate base snapshot theke edit hoy (comparable),
    best-so-far score diye track hoy. File write sudhu seshe
    ekbar: perfect hole, ba save_best + exam gate pass hole.
    Exam fail perfect candidate: save na, search continue.
    """
    _validate_max(max_evals, "max_evals")
    if strategy not in ("grid", "coordinate"):
        raise ValueError("strategy grid|coordinate lagbe")
    if (exam_fn is None) != (exam_gate_fn is None):
        raise ValueError("exam_fn + exam_gate_fn eksathe lagbe")
    if strategy == "grid" and not candidates:
        raise ValueError("grid search e candidates lagbe")
    if strategy == "coordinate":
        if not param_steps:
            raise ValueError("coordinate e param_steps lagbe")
        for k, s in param_steps.items():
            if not _is_finite_number(s) or s <= 0:
                raise ValueError(f"param step {k} positive "
                                 "finite lagbe")
            if not _is_finite_number(recipe.get(k)):
                raise ValueError(f"recipe param {k} numeric "
                                 "finite lagbe")
        if not _is_finite_number(min_step) or min_step <= 0:
            raise ValueError("min_step positive finite lagbe")
    base_metrics = check_fn(state)
    base_snap = snapshot_fn(state)
    base_exam = exam_fn(state) if exam_fn else None
    if base_exam is not None and _has_nonfinite(base_exam):
        raise ValueError("base exam metric non-finite: "
                         "gate cholbe na")
    history = [{
        "iteration": 0, "phase": "base", "recipe": None,
        "metrics": base_metrics, "perfect": False,
        "probe_perfect": False,
        "reasons": ["base check, edit ekhono hoy nai"],
        "action": f"{strategy} search start",
    }]
    best = {"recipe": None, "metrics": base_metrics,
            "snap": base_snap,
            "score": score_fn(base_metrics)
            if score_fn else None}
    if best["score"] is not None and \
            not math.isfinite(best["score"]):
        best["score"] = float("inf")
    evaluated = {}
    perfect = False
    probe_perfect = False
    exam_passed = False
    exam_evals = 0
    evals = 0

    def evaluate(cand, note):
        nonlocal perfect, probe_perfect, exam_passed
        nonlocal exam_evals, evals, best
        key = _recipe_key(cand)
        if key in evaluated or evals >= max_evals:
            return evaluated.get(key)
        evals += 1
        restore_fn(state, base_snap)  # rollback: base theke
        try:
            edit_fn(state, copy.deepcopy(cand))
            metrics = check_fn(state)
        except Exception:
            restore_fn(state, best["snap"])
            raise
        probe_ok, reasons = perfect_fn(metrics, base_metrics)
        reasons = list(reasons)
        ok = bool(probe_ok)
        exam_row = None
        if probe_ok and exam_fn is not None:
            exam_evals += 1
            exam_ok, exam_reasons, exam = _exam_check(
                exam_fn, exam_gate_fn, state, base_exam)
            exam_row = {"metrics": exam, "passed": exam_ok,
                        "reasons": exam_reasons,
                        "label": exam_label}
            reasons += [f"exam gate: {r}"
                        for r in exam_reasons]
            ok = exam_ok
            exam_passed = exam_ok
        probe_perfect = probe_perfect or bool(probe_ok)
        score = score_fn(metrics) if score_fn else None
        if score is not None and not math.isfinite(score):
            score = float("inf")
        improved = (score is not None and best["score"]
                    is not None and score < best["score"])
        row = {"iteration": evals, "phase": "edit-check",
               "recipe": copy.deepcopy(cand),
               "metrics": metrics, "perfect": bool(ok),
               "probe_perfect": bool(probe_ok),
               "reasons": reasons, "score": score,
               "improved_vs_best": bool(improved),
               "exam": exam_row}
        if ok:
            row["action"] = "PERFECT: search sesh, ekbar save"
            perfect = True
            best = {"recipe": copy.deepcopy(cand),
                    "metrics": metrics,
                    "snap": snapshot_fn(state), "score": score}
        elif improved or score is None:
            best = {"recipe": copy.deepcopy(cand),
                    "metrics": metrics,
                    "snap": snapshot_fn(state), "score": score}
            row["action"] = f"{note}: best update, search " \
                            "continue"
            if probe_ok and exam_fn is not None:
                row["action"] = "probe perfect kintu EXAM " \
                    "GATE fail: save na, search continue"
        else:
            restore_fn(state, best["snap"])  # rollback
            row["action"] = f"{note}: kharap, ROLLBACK best " \
                            "snapshot, search continue"
            if probe_ok and exam_fn is not None:
                row["action"] = "probe perfect kintu EXAM " \
                    "GATE fail: ROLLBACK, save na, continue"
        history.append(row)
        result = {"recipe": copy.deepcopy(cand),
                  "metrics": metrics, "score": score,
                  "perfect": ok, "probe_perfect": bool(probe_ok)}
        evaluated[key] = result
        return result

    if strategy == "grid":
        for cand in candidates:
            if perfect or evals >= max_evals:
                break
            evaluate(cand, "grid candidate")
    else:
        steps = dict(param_steps)
        center = evaluate(recipe, "coordinate start")
        while not perfect and evals < max_evals:
            neighbors = []
            for k, step in steps.items():
                for sign in (-1, 1):
                    cand = copy.deepcopy(center["recipe"])
                    val = round(cand[k] + sign * step, 6)
                    lo_hi = (param_bounds or {}).get(k)
                    if lo_hi and not (lo_hi[0] <= val
                                      <= lo_hi[1]):
                        continue
                    cand[k] = val
                    if _recipe_key(cand) not in evaluated:
                        neighbors.append(cand)
            if not neighbors:
                steps = {k: s / 2 for k, s in steps.items()}
                if all(s < min_step for s in steps.values()):
                    break
                continue
            round_best = None
            for cand in neighbors:
                if perfect or evals >= max_evals:
                    break
                r = evaluate(cand, "coordinate neighbor")
                if r is not None and r["score"] is not None \
                        and (round_best is None
                             or r["score"]
                             < round_best["score"]):
                    round_best = r
            if perfect or evals >= max_evals:
                break
            if round_best is not None and center["score"] \
                    is not None and round_best["score"] \
                    < center["score"]:
                center = round_best  # center sore, step same
                history.append({
                    "iteration": evals, "phase": "fix",
                    "recipe": copy.deepcopy(center["recipe"]),
                    "metrics": None, "perfect": False,
                    "probe_perfect": False,
                    "reasons": ["coordinate center sore: "
                                f"{center['recipe']}"],
                    "action": "neighbor try continue"})
            else:
                steps = {k: round(s / 2, 6)
                         for k, s in steps.items()}
                history.append({
                    "iteration": evals, "phase": "fix",
                    "recipe": None, "metrics": None,
                    "perfect": False, "probe_perfect": False,
                    "reasons": [f"step ordhek: {steps}"],
                    "action": "fine neighbor try"})
                if all(s < min_step for s in steps.values()):
                    break
    if not perfect:
        history.append({
            "iteration": evals, "phase": "fix", "recipe": None,
            "metrics": None, "perfect": False,
            "probe_perfect": probe_perfect,
            "reasons": [f"{strategy} search sesh "
                        f"({evals} eval), perfect hoy nai"],
            "action": "search sesh, honest report"})
    saved, exam_info = _finalize_save(
        state, best, perfect, save_best, save_fn, restore_fn,
        exam_fn, exam_gate_fn, base_exam,
        exam_already_passed=bool(perfect and exam_passed))
    exam_info.update({"label": exam_label,
                      "base_metrics": base_exam,
                      "evaluations": exam_evals})
    return {"perfect": perfect,
            "probe_perfect": probe_perfect, "saved": saved,
            "save_best": bool(save_best and not perfect
                              and saved),
            "base_metrics": base_metrics,
            "best_recipe": best["recipe"],
            "best_metrics": best["metrics"],
            "best_score": best["score"],
            "history": history, "iterations": evals,
            "evaluations": evals, "strategy": strategy,
            "exam_gate": exam_info, "promotion": False}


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

# Held-out exam set (L3): probe prompt theke DISJOINT (runtime
# e WE.PROBES er sathe assert hoy), alada operand/shobdo.
# Label honest: self-contained held-out regression gate,
# canonical frozen exam (kit/exam.py) NA.
EXAM_LABEL = "held-out disjoint probe-split gate " \
    "(self-contained, canonical frozen exam na)"
EXAM_PROBES = {
    "chat": [
        ("chat:hello",
         "Hello! What shall we draw today?"),
        ("chat:tomar nam ki",
         "Ami ChromaCode Agent, tomar offline drawing "
         "assistant."),
    ],
    "code": [
        ("code:orange canvas only, nothing else",
         "canvas 512 512 #FB8C00"),
        ("code:purple canvas only, nothing else",
         "canvas 512 512 #8E24AA"),
    ],
    "math": [
        ("chat:58+47?",
         "58+47: ones 8+7=15, write 5 carry 1; tens "
         "5+4+1=10, write 0 carry 1; hundreds 0+0+1=1; "
         "= 105; answer 105"),
        ("chat:74x6?",
         "74x6: ones 4x6=24, write 4 carry 2; tens "
         "7x6+2=44; = 444; answer 444"),
    ],
    "formula": [
        ("learn:formula apply: lomba 31, chowra 27 "
         "rectangle er area koto, steps shoho bolo",
         "lomba 31, chowra 27; area = 31x27 = 31x20 + "
         "31x7 = 620 + 217; area = 837; answer 837"),
        ("learn:formula apply: 18 squared koto, steps "
         "shoho bolo",
         "18 squared = 18x18 = 18x10 + 18x8 = 180 + 144; "
         "= 324; answer 324"),
    ],
    "copy": [
        ("learn:digit copy: 41, 96", "41, 96"),
        ("learn:copy \"mango\"", "mango"),
    ],
}


def validate_targets(targets):
    """targets: {category: delta_max} -- proti target
    category NLL delta <= delta_max hote hobe. None dile
    legacy formula target. Bhul hole ValueError."""
    if targets is None:
        return {"formula": PERFECT_RULE["formula_delta_max"]}
    if not isinstance(targets, dict) or not targets:
        raise ValueError("targets non-empty dict lagbe")
    out = {}
    for cat, val in targets.items():
        if cat not in CATS:
            raise ValueError(f"target category ajana: {cat} "
                             f"(CATS {CATS})")
        if not _is_finite_number(val):
            raise ValueError(f"target {cat} finite number "
                             "lagbe (nan/inf refuse)")
        out[cat] = float(val)
    return out


def validate_floors(floors):
    """floors: {category|"*": max_worsening} -- proti
    category delta <= floor, na hole regression. None dile
    legacy sob category +0.010. Per-cat override + "*"
    default eksathe chole. Return full {cat: floor}."""
    default = PERFECT_RULE["worst_category_delta_max"]
    if floors is None:
        return {c: default for c in CATS}
    if not isinstance(floors, dict) or not floors:
        raise ValueError("floors non-empty dict lagbe")
    for cat, val in floors.items():
        if cat != "*" and cat not in CATS:
            raise ValueError(f"floor category ajana: {cat}")
        if not _is_finite_number(val):
            raise ValueError(f"floor {cat} finite number "
                             "lagbe (nan/inf refuse)")
    base = float(floors.get("*", default))
    return {c: float(floors.get(c, base)) for c in CATS}


def parse_targets(text):
    """CLI: 'formula:-0.05,code:-0.02' -> dict."""
    if text is None:
        return None
    out = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"target format bhul: {part} "
                             "(cat:delta lagbe)")
        cat, val = part.split(":", 1)
        try:
            out[cat.strip()] = float(val)
        except ValueError:
            raise ValueError(f"target number bhul: {part}")
    return validate_targets(out)


def parse_floors(text):
    """CLI: 'copy:0.008,*:0.01' -> full floor dict."""
    if text is None:
        return None
    out = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"floor format bhul: {part} "
                             "(cat:max_worsening lagbe)")
        cat, val = part.split(":", 1)
        try:
            out[cat.strip()] = float(val)
        except ValueError:
            raise ValueError(f"floor number bhul: {part}")
    return validate_floors(out)


def _deltas(metrics, base):
    delta = {c: round(metrics["nll"][c] - base["nll"][c], 4)
             for c in CATS}
    mean_d = round(metrics["nll"]["mean"]
                   - base["nll"]["mean"], 4)
    return delta, mean_d


def ccai_perfect(metrics, base, targets=None, floors=None,
                 mean_delta_max=None,
                 gen_exact_drop_max=None):
    """Multi-target perfect: SOB target pass + proti
    category regression floor + mean + gen drop. Default
    (targets/floors None) = legacy rule exact same.
    mean_delta_max=None dile legacy -0.02; False dile mean
    check off. NaN/Inf NLL = perfect na."""
    targets = validate_targets(targets)
    floors = validate_floors(floors)
    if mean_delta_max is None:
        mean_delta_max = PERFECT_RULE["mean_delta_max"]
    elif mean_delta_max is not False and \
            not _is_finite_number(mean_delta_max):
        raise ValueError("mean_delta_max finite/False lagbe")
    if gen_exact_drop_max is None:
        gen_exact_drop_max = PERFECT_RULE["gen_exact_drop_max"]
    vals = [metrics["nll"][c] for c in CATS] + \
        [metrics["nll"]["mean"]] + \
        [base["nll"][c] for c in CATS] + [base["nll"]["mean"]]
    if not all(_is_finite_number(v) for v in vals):
        return False, ["non-finite NLL (nan/inf): perfect na"]
    delta, mean_d = _deltas(metrics, base)
    worst_cat = max(delta, key=delta.get)
    worst = delta[worst_cat]
    gen_drop = base["gen_exact"] - metrics["gen_exact"]
    reasons = []
    ok = True
    for cat, cap in targets.items():
        if delta[cat] > cap:
            ok = False
            reasons.append(
                f"target miss: {cat} delta {delta[cat]} > "
                f"{cap}")
    for cat in CATS:
        if delta[cat] > floors[cat]:
            ok = False
            reasons.append(
                f"regression floor: {cat} delta "
                f"+{delta[cat]} > +{floors[cat]}")
    if mean_delta_max is not False and \
            mean_d > mean_delta_max:
        ok = False
        reasons.append(f"mean delta {mean_d} > "
                       f"{mean_delta_max}")
    if gen_drop > gen_exact_drop_max:
        ok = False
        reasons.append(f"generation exact drop {gen_drop}")
    if ok:
        tgt = ", ".join(f"{c} {delta[c]}<={cap}"
                        for c, cap in targets.items())
        reasons.append(
            f"sob target pass ({tgt}), mean {mean_d}, "
            f"worst {worst_cat} +{worst} floor er bhetore, "
            f"gen drop {gen_drop}")
    return ok, reasons


def ccai_score(metrics, targets=None, floors=None):
    """Choto = bhalo. Mean NLL + constraint penalty:
    floor violation 10x excess, target shortfall 5x --
    feasible candidate infeasible er cheye age, mean
    ektu kharap holeo. delta na thakle sudhu mean
    (legacy base score). Non-finite = inf."""
    mean = metrics["nll"]["mean"]
    if not _is_finite_number(mean):
        return float("inf")
    delta = metrics.get("delta")
    if not delta:
        return mean
    if not all(_is_finite_number(v) for v in delta.values()):
        return float("inf")
    targets = validate_targets(targets)
    floors = validate_floors(floors)
    penalty = 0.0
    for cat in CATS:
        if cat in delta:
            penalty += 10.0 * max(0.0, delta[cat]
                                  - floors[cat])
    for cat, cap in targets.items():
        if cat in delta:
            penalty += 5.0 * max(0.0, delta[cat] - cap)
    return round(mean + penalty, 6)


def ccai_exam_gate(exam, base_exam, mean_floor=0.02,
                   cat_floor=0.05, gen_drop_max=0):
    """Held-out exam regression gate: exam mean delta <=
    mean_floor, proti category delta <= cat_floor, gen
    exact drop <= gen_drop_max. Eta skill pass na,
    regression refuse matro. NaN/Inf = fail."""
    for name, val in (("mean_floor", mean_floor),
                      ("cat_floor", cat_floor)):
        if not _is_finite_number(val):
            raise ValueError(f"exam {name} finite lagbe")
    vals = [exam["nll"][c] for c in CATS] + \
        [exam["nll"]["mean"]] + \
        [base_exam["nll"][c] for c in CATS] + \
        [base_exam["nll"]["mean"]]
    if not all(_is_finite_number(v) for v in vals):
        return False, ["exam NLL non-finite: gate fail"]
    delta, mean_d = _deltas(exam, base_exam)
    gen_drop = base_exam["gen_exact"] - exam["gen_exact"]
    reasons = []
    ok = True
    if mean_d > mean_floor:
        ok = False
        reasons.append(f"exam mean delta {mean_d} > "
                       f"floor {mean_floor}")
    for cat in CATS:
        if delta[cat] > cat_floor:
            ok = False
            reasons.append(
                f"exam regression: {cat} delta "
                f"+{delta[cat]} > +{cat_floor}")
    if gen_drop > gen_drop_max:
        ok = False
        reasons.append(f"exam gen exact drop {gen_drop} > "
                       f"{gen_drop_max}")
    if ok:
        worst_cat = max(delta, key=delta.get)
        reasons.append(
            f"exam pass (regression gate): mean delta "
            f"{mean_d}, worst {worst_cat} "
            f"+{delta[worst_cat]}, gen drop {gen_drop}")
    return ok, reasons


def make_adjust(step=0.15, alpha_min=0.05, alpha_max=0.9,
                targets=None, floors=None):
    """Direct fix rule: regression (kono category floor
    bhangse) hole alpha komao, target gain kom hole alpha
    barao, duitai hole majhamajhi step ordhek. Alpha range
    er baire gele fix sesh (None)."""
    targets = validate_targets(targets)
    floors = validate_floors(floors)
    state = {"step": step}

    def adjust(history, metrics, recipe):
        alpha = recipe["alpha"]
        delta = metrics.get("delta") or {}
        if not all(math.isfinite(v) for v in delta.values()):
            return None  # nan/inf delta: fix guess na
        if not math.isfinite(alpha):
            return None
        regression = any(delta.get(c, 0.0) > floors[c]
                         for c in CATS)
        gain_kom = any(delta.get(c, 0.0) > cap
                       for c, cap in targets.items())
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
            # criteria pray pass (ba exam gate fail), choto
            # step e fine-tune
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


def _probe_set_metrics(model, WE, torch, probes):
    """Jekono probe/exam set er NLL + generation, memory te.
    WE.probe_nll/probe_generate er same hisab, set alada."""
    tok = WE.tokenizer()
    nll = {}
    generation = {}
    exact = 0
    tot = 0
    with torch.no_grad():
        for cat, items in probes.items():
            losses = []
            rows = []
            for prompt, target in items:
                p_ids = WE.encode(prompt, tokenizer=tok)
                ids = WE.encode(prompt, dsl=target,
                                tokenizer=tok)
                seq = torch.tensor([ids], dtype=torch.long)
                logits = model(seq)[0]
                lp = torch.log_softmax(logits.float(), dim=-1)
                start = len(p_ids) - 1
                losses.append(float(
                    -lp[start:-1].gather(
                        -1, seq[0, start + 1:]
                        .unsqueeze(-1)).mean()))
                text, _, _ = WE.generate_v2(
                    model, prompt, tokenizer=tok, max_new=90)
                hit = text.startswith(
                    target.split("\n")[0][:24])
                exact += int(hit)
                tot += 1
                rows.append({"prompt": prompt,
                             "output": text,
                             "exact_prefix": bool(hit)})
            nll[cat] = round(sum(losses) / len(losses), 4)
            generation[cat] = rows
    nll["mean"] = round(sum(nll.values()) / len(nll), 4)
    return {"nll": nll, "gen_exact": exact,
            "gen_total": tot, "generation": generation}


def run_ccai_loop(model_path, source_path, out_path,
                  alpha_start=0.6, max_iter=8,
                  save_best=False, tokemb_scale=None,
                  targets=None, floors=None,
                  mean_delta_max=None, search="adjust",
                  alpha_grid=None, tokemb_grid=None,
                  coord_step=0.15, exam_gate=False,
                  exam_mean_floor=0.02, exam_cat_floor=0.05,
                  exam_gen_drop_max=0):
    """Student backup copy: memory te load, loop/search,
    ekbar save. Loop er bhetore file write nai.
    search: "adjust" (legacy direct-fix loop) | "grid" |
    "coordinate" (auto recipe search, max_iter = max eval).
    exam_gate True hole held-out disjoint set save er age
    gate; regression hole save refuse / loop continue."""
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
    if search not in ("adjust", "grid", "coordinate"):
        raise ValueError("search adjust|grid|coordinate lagbe")
    targets = validate_targets(targets)
    floors = validate_floors(floors)
    if not _is_finite_number(coord_step) or coord_step <= 0:
        raise ValueError("coord_step positive finite lagbe")
    for _name, _grid in (("alpha_grid", alpha_grid),
                         ("tokemb_grid", tokemb_grid)):
        if _grid is not None:
            if not _grid or not all(
                    _is_finite_number(v) and v > 0
                    for v in _grid):
                raise ValueError(f"{_name} positive finite "
                                 "number list lagbe")
    if alpha_grid and any(v > 0.9 for v in alpha_grid):
        raise ValueError("alpha_grid 0.9 er beshi na")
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
    if exam_gate:
        probe_prompts = {p for items in WE.PROBES.values()
                         for p, _ in items}
        exam_prompts = {p for items in EXAM_PROBES.values()
                        for p, _ in items}
        overlap = probe_prompts & exam_prompts
        assert not overlap, \
            f"exam/probe prompt overlap: {overlap}"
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
        return _probe_set_metrics(model, WE, torch,
                                  WE.PROBES)

    def exam_fn(_state):
        return _probe_set_metrics(model, WE, torch,
                                  EXAM_PROBES)

    def exam_gate_fn(exam, base_exam):
        ok, reasons = ccai_exam_gate(
            exam, base_exam, mean_floor=exam_mean_floor,
            cat_floor=exam_cat_floor,
            gen_drop_max=exam_gen_drop_max)
        delta, mean_d = _deltas(exam, base_exam)
        exam["delta"] = delta
        exam["mean_delta"] = mean_d
        return ok, reasons

    def perfect_fn(metrics, base):
        ok, reasons = ccai_perfect(
            metrics, base, targets=targets, floors=floors,
            mean_delta_max=mean_delta_max)
        # delta history/score er jonno metrics e bosao
        delta, mean_d = _deltas(metrics, base)
        metrics["delta"] = delta
        metrics["mean_delta"] = mean_d
        return ok, reasons

    def score_fn(metrics):
        return ccai_score(metrics, targets=targets,
                          floors=floors)

    saves = {"count": 0}

    def save_fn(_state):
        model.save_ccai2(out_path)
        saves["count"] += 1

    recipe = {"op": "blend_toward", "select": list(MLP_SELECTS),
              "alpha": alpha_start,
              "tokemb_scale": tokemb_scale}
    gate_kw = {}
    if exam_gate:
        gate_kw = {"exam_fn": exam_fn,
                   "exam_gate_fn": exam_gate_fn,
                   "exam_label": EXAM_LABEL}
    if search == "adjust":
        rep = run_in_memory_loop(
            model, recipe, edit_fn, check_fn,
            make_adjust(targets=targets, floors=floors),
            perfect_fn, snapshot_fn, restore_fn,
            save_fn=save_fn, max_iter=max_iter,
            save_best=save_best, score_fn=score_fn, **gate_kw)
    else:
        candidates = None
        param_steps = None
        param_bounds = {"alpha": (0.05, 0.9)}
        if search == "grid":
            alphas = alpha_grid or [alpha_start, 0.5, 0.45,
                                    0.4, 0.3, 0.2]
            tokembs = tokemb_grid or [tokemb_scale]
            candidates = []
            seen = set()
            for a in alphas:
                for t in tokembs:
                    cand = dict(recipe, alpha=a,
                                tokemb_scale=t)
                    key = _recipe_key(cand)
                    if key not in seen:
                        seen.add(key)
                        candidates.append(cand)
        else:
            param_steps = {"alpha": coord_step}
            if tokemb_scale is not None:
                param_steps["tokemb_scale"] = 0.01
                param_bounds["tokemb_scale"] = (0.9, 1.1)
        rep = run_recipe_search(
            model, recipe, edit_fn, check_fn, perfect_fn,
            snapshot_fn, restore_fn, save_fn=save_fn,
            max_evals=max_iter, save_best=save_best,
            score_fn=score_fn, strategy=search,
            candidates=candidates, param_steps=param_steps,
            param_bounds=param_bounds, **gate_kw)
    after = sha256(model_path)
    src_after = sha256(source_path)
    assert before == after, "ORIGINAL BODLE GECHE"
    assert src_before == src_after, "SOURCE BODLE GECHE"
    formula_rows = (rep["best_metrics"].get("generation")
                    or {}).get("formula") or []
    formula_exact = sum(r["exact_prefix"]
                        for r in formula_rows)
    rep.update({
        "schema": "chromamind.weight-editor-loop-v2/2",
        "ts": datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        "model": model_path, "source": source_path,
        "out": out_path if rep["saved"] else None,
        "model_sha256": before, "source_sha256": src_before,
        "original_unchanged": True,
        "file_writes_during_loop": 0,
        "save_count": saves["count"],
        "perfect_rule": PERFECT_RULE,
        "targets": targets, "floors": floors,
        "mean_delta_max": mean_delta_max,
        "search": search,
        "formula_gen_exact": f"{formula_exact}/"
                             f"{len(formula_rows)}",
        "honest_label": "probe perfect != skill; formula "
                        "generation alada check, promotion na",
    })
    return rep


def render_md(rep):
    L = ["# Weight Editor Loop v2 — in-memory edit/check/fix",
         "",
         f"- Model (backup copy): `{rep['model']}`",
         f"- Source (older): `{rep['source']}`",
         f"- Perfect: **{rep['perfect']}** (probe perfect: "
         f"{rep.get('probe_perfect')}) · saved: "
         f"**{rep['saved']}** (save count "
         f"{rep['save_count']}, loop er bhetore file write "
         f"{rep['file_writes_during_loop']})",
         f"- Original unchanged: "
         f"**{rep['original_unchanged']}** · promotion: na",
         f"- Perfect rule: {rep['perfect_rule']['text']}",
         f"- Targets: {rep.get('targets')} · floors: "
         f"{rep.get('floors')} · search: "
         f"{rep.get('search', 'adjust')}",
         f"- Formula generation exact: "
         f"{rep.get('formula_gen_exact')} "
         f"(probe perfect != skill)"]
    gate = rep.get("exam_gate") or {}
    if gate.get("enabled"):
        L.append(
            f"- Exam gate: {gate.get('label')} · passed: "
            f"{gate.get('passed')} · refused save: "
            f"{gate.get('refused_save')} · evaluations: "
            f"{gate.get('evaluations')}")
    L += ["", "## Iteration history (memory te)", "",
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
        m = h.get("metrics") or {}
        if m.get("delta"):
            L.append(f"  - delta {m['delta']} mean_delta "
                     f"{m.get('mean_delta')} score "
                     f"{h.get('score')}")
        if h.get("exam"):
            em = h["exam"]["metrics"]
            L.append(f"  - exam passed={h['exam']['passed']} "
                     f"nll {em['nll']} delta "
                     f"{em.get('delta')} gen "
                     f"{em['gen_exact']}/{em['gen_total']}")
    if gate.get("enabled") and gate.get("base_metrics"):
        bm = gate["base_metrics"]
        L.append(f"- Exam base NLL {bm['nll']} gen "
                 f"{bm['gen_exact']}/{bm['gen_total']}")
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


def _parse_float_list(text):
    if text is None:
        return None
    try:
        return [float(p) for p in text.split(",")
                if p.strip()]
    except ValueError:
        raise ValueError(f"number list bhul: {text}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha-start", type=float, default=0.6)
    ap.add_argument("--max-iter", type=int, default=8,
                    help="adjust loop iteration / search "
                         "max evaluation")
    ap.add_argument("--save-best", action="store_true",
                    help="perfect na holeo best-so-far save "
                         "(label shoho, perfect bola hobe na; "
                         "exam gate thakle regression e "
                         "refuse)")
    ap.add_argument("--tokemb-scale", type=float, default=None)
    ap.add_argument("--targets", default=None,
                    help="multi-target 'formula:-0.05,"
                         "code:-0.02,math:-0.005'")
    ap.add_argument("--floors", default=None,
                    help="per-category regression floor "
                         "'copy:0.008,*:0.01'")
    ap.add_argument("--mean-delta-max", type=float,
                    default=None)
    ap.add_argument("--search", default="adjust",
                    choices=("adjust", "grid", "coordinate"),
                    help="adjust=legacy fix loop, grid/"
                         "coordinate=auto recipe search")
    ap.add_argument("--alpha-grid", default=None,
                    help="grid search alpha list "
                         "'0.6,0.5,0.45,0.4'")
    ap.add_argument("--tokemb-grid", default=None,
                    help="grid search tokemb scale list "
                         "'1.0,0.99'")
    ap.add_argument("--coord-step", type=float, default=0.15)
    ap.add_argument("--exam-gate", action="store_true",
                    help="held-out disjoint exam gate save "
                         "er age (canonical frozen exam na)")
    ap.add_argument("--exam-mean-floor", type=float,
                    default=0.02)
    ap.add_argument("--exam-cat-floor", type=float,
                    default=0.05)
    ap.add_argument("--exam-gen-drop-max", type=int, default=0)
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
    rep = run_ccai_loop(
        args.model, args.source, args.out,
        alpha_start=args.alpha_start, max_iter=args.max_iter,
        save_best=args.save_best,
        tokemb_scale=args.tokemb_scale,
        targets=parse_targets(args.targets),
        floors=parse_floors(args.floors),
        mean_delta_max=args.mean_delta_max,
        search=args.search,
        alpha_grid=_parse_float_list(args.alpha_grid),
        tokemb_grid=_parse_float_list(args.tokemb_grid),
        coord_step=args.coord_step, exam_gate=args.exam_gate,
        exam_mean_floor=args.exam_mean_floor,
        exam_cat_floor=args.exam_cat_floor,
        exam_gen_drop_max=args.exam_gen_drop_max)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(_json_safe(rep), f, indent=1,
                      allow_nan=False)
    if args.md:
        with open(args.md, "w") as f:
            f.write(render_md(rep))
    for h in rep["history"]:
        print(f"iter{h['iteration']} {h['phase']} "
              f"recipe={h.get('recipe')} "
              f"perfect={h['perfect']} :: {h['action']}")
    gate = rep.get("exam_gate") or {}
    print(f"loop-v2 done perfect={rep['perfect']} "
          f"probe_perfect={rep.get('probe_perfect')} "
          f"saved={rep['saved']} save_count="
          f"{rep['save_count']} original_unchanged="
          f"{rep['original_unchanged']} search="
          f"{rep['search']} exam_gate="
          f"{gate.get('enabled')}/{gate.get('passed')} "
          f"formula_gen_exact={rep['formula_gen_exact']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
