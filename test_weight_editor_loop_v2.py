#!/usr/bin/env python3
"""loop v2 test: in-memory edit/check/fix/rollback/save-once.
Torch chara generic engine + CCAI criteria/adjust logic."""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_editor_loop_v2 as L2

PASS = 0


def ok(cond, name):
    global PASS
    assert cond, f"FAIL {name}"
    PASS += 1
    print("PASS", name)


# --- generic: target x=0.45, start alpha 0.6 overshoot,
# check fail -> rollback -> fix alpha-0.15 -> perfect,
# save ekbar matro, loop er bhetore file write nai
saves = []
state = {"x": 0.0}


def edit_fn(st, recipe):
    st["x"] = recipe["alpha"]


def check_fn(st):
    return {"err": abs(st["x"] - 0.45), "x": st["x"]}


def perfect_fn(m, base):
    return (m["err"] < 1e-9,
            ["exact"] if m["err"] < 1e-9
            else [f"err {m['err']}"])


def adjust(history, metrics, recipe):
    if metrics["x"] > 0.45:
        return {"alpha": round(recipe["alpha"] - 0.15, 4)}
    return None


rep = L2.run_in_memory_loop(
    state, {"alpha": 0.9}, edit_fn, check_fn, adjust,
    perfect_fn, lambda st: dict(st),
    lambda st, snap: st.update(snap),
    save_fn=lambda st: saves.append(dict(st)),
    max_iter=8, score_fn=lambda m: m["err"])
ok(rep["perfect"] and rep["saved"] and len(saves) == 1,
   "perfect + save ekbar")
ok(saves[0]["x"] == 0.45 and rep["iterations"] == 4,
   "fix kore target exact, 4 iteration")
ok(any("ROLLBACK" in h["action"] for h in rep["history"]),
   "kharap check e rollback hoise")
ok(not rep["promotion"], "promotion na")

# --- perfect na hole save na (save_best chara)
saves2 = []
state2 = {"x": 0.0}
rep2 = L2.run_in_memory_loop(
    state2, {"alpha": 0.6}, edit_fn, check_fn,
    lambda h, m, r: None, perfect_fn,
    lambda st: dict(st), lambda st, snap: st.update(snap),
    save_fn=lambda st: saves2.append(dict(st)),
    max_iter=4, score_fn=lambda m: m["err"])
ok(not rep2["perfect"] and not rep2["saved"]
   and saves2 == [], "perfect na hole save na, honest")

# --- save_best dile best save, perfect label na
saves3 = []
state3 = {"x": 0.0}
rep3 = L2.run_in_memory_loop(
    state3, {"alpha": 0.5}, edit_fn, check_fn,
    lambda h, m, r: None, perfect_fn,
    lambda st: dict(st), lambda st, snap: st.update(snap),
    save_fn=lambda st: saves3.append(dict(st)),
    max_iter=4, save_best=True, score_fn=lambda m: m["err"])
ok(not rep3["perfect"] and rep3["saved"]
   and rep3["save_best"] and len(saves3) == 1,
   "save-best label shoho, perfect na")

# --- max_iter sesh hole loop theme jay
rep4 = L2.run_in_memory_loop(
    {"x": 0.0}, {"alpha": 0.9}, edit_fn, check_fn,
    lambda h, m, r: {"alpha": round(r["alpha"] - 0.01, 4)},
    perfect_fn, lambda st: dict(st),
    lambda st, snap: st.update(snap),
    max_iter=3, score_fn=lambda m: m["err"])
ok(rep4["iterations"] == 3 and not rep4["perfect"],
   "max_iter e theme jay")

# --- CCAI perfect criteria: alpha0.6 type regression fail,
# alpha0.45 type pass (probe numbers v943 backup theke)
base = {"nll": {"chat": 0.0004, "code": 2.0628,
                "math": 0.1177, "formula": 2.3943,
                "copy": 0.7158, "mean": 1.0582},
        "gen_exact": 11, "gen_total": 15}
bad = {"nll": {"chat": 0.0003, "code": 2.0152,
               "math": 0.1056, "formula": 2.2958,
               "copy": 0.7279, "mean": 1.029},
       "gen_exact": 11, "gen_total": 15}
good = {"nll": {"chat": 0.0003, "code": 2.0272,
                "math": 0.1061, "formula": 2.3112,
                "copy": 0.7222, "mean": 1.0334},
        "gen_exact": 11, "gen_total": 15}
ok(not L2.ccai_perfect(copy.deepcopy(bad), base)[0],
   "copy regression +0.0121 perfect na")
ok(L2.ccai_perfect(copy.deepcopy(good), base)[0],
   "alpha0.45 numbers perfect pass")

# --- adjust: regression hole alpha kome, gain kom hole bare
adj = L2.make_adjust()
m_bad = dict(bad)
m_bad["delta"] = {c: round(bad["nll"][c] - base["nll"][c], 4)
                  for c in L2.CATS}
nxt = adj([], m_bad, {"alpha": 0.6})
ok(nxt["alpha"] == 0.45, "regression fix alpha 0.6->0.45")
adj2 = L2.make_adjust()
m_kom = {"delta": {"chat": 0.0, "code": -0.01,
                   "math": -0.01, "formula": -0.02,
                   "copy": 0.0}}
ok(adj2([], m_kom, {"alpha": 0.2})["alpha"] == 0.35,
   "gain kom hole alpha bare")


# --- bug-check round: nan/inf perfect na, rollback, guards
import math as _math
_nan = {"nll": {c: float("nan") for c in L2.CATS} | {"mean": float("nan")},
        "gen_exact": 11, "gen_total": 15}
ok(not L2.ccai_perfect(copy.deepcopy(_nan), base)[0],
   "nan NLL perfect na")
_inf = {"nll": {c: float("-inf") for c in L2.CATS} | {"mean": float("-inf")},
        "gen_exact": 11, "gen_total": 15}
ok(not L2.ccai_perfect(copy.deepcopy(_inf), base)[0],
   "-inf NLL perfect na")
_st = {"x": 5.0}
try:
    L2.run_in_memory_loop(
        _st, {"alpha": 0.6},
        lambda st, r: st.update(x=99) or (_ for _ in ()).throw(RuntimeError("boom")),
        check_fn, lambda h, m, r: None, perfect_fn,
        lambda st: dict(st), lambda st, snap: st.update(snap))
    ok(False, "edit exception raise")
except RuntimeError:
    ok(_st["x"] == 5.0, "edit exception e rollback")
try:
    L2.run_in_memory_loop({"x": 0.0}, {"alpha": 0.6}, edit_fn,
        check_fn, lambda h, m, r: None, perfect_fn,
        lambda st: dict(st), lambda st, snap: st.update(snap),
        max_iter=2.5)
    ok(False, "max_iter float refuse")
except ValueError:
    ok(True, "max_iter float refuse")
ok(L2.make_adjust()([], {"delta": {"formula": float("nan")}},
                    {"alpha": 0.5}) is None,
   "nan delta adjust None")
for _kw, _name in [
        (dict(out_path="src.ccai2"), "out==source refuse"),
        (dict(tokemb_scale=float("inf")), "tokemb inf refuse"),
        (dict(alpha_start=float("nan")), "alpha nan refuse")]:
    try:
        L2.run_ccai_loop("model.ccai2", "src.ccai2",
                         _kw.pop("out_path", "out.ccai2"), **_kw)
        ok(False, _name)
    except AssertionError:
        ok(True, _name)

# --- L3 multi-target: sob target pass lagbe, sudhu formula na
_mt = {"formula": -0.05, "code": -0.02, "math": -0.005}
ok(L2.ccai_perfect(copy.deepcopy(good), base,
                   targets=_mt)[0],
   "multi-target sob pass perfect")
ok(not L2.ccai_perfect(
    copy.deepcopy(good), base,
    targets={"formula": -0.05, "code": -0.04})[0],
   "multi-target code miss perfect na (formula pass holeo)")
ok(not L2.ccai_perfect(copy.deepcopy(good), base,
                       floors={"copy": 0.005})[0],
   "per-cat floor copy 0.005 strict: good-o fail")
ok(L2.ccai_perfect(copy.deepcopy(bad), base,
                   floors={"copy": 0.02})[0],
   "per-cat floor copy 0.02 loose: bad pass (configurable)")
ok(L2.validate_floors({"copy": 0.008})["chat"] == 0.01
   and L2.validate_floors({"*": 0.02,
                           "copy": 0.008})["code"] == 0.02,
   "floor default + star override")
for _fn, _name in [
        (lambda: L2.validate_targets({"formula": float("nan")}),
         "target nan refuse"),
        (lambda: L2.validate_targets({"ajana": -0.1}),
         "target ajana category refuse"),
        (lambda: L2.validate_floors({"copy": float("inf")}),
         "floor inf refuse"),
        (lambda: L2.parse_targets("formula-0.05"),
         "parse targets format bhul refuse")]:
    try:
        _fn()
        ok(False, _name)
    except ValueError:
        ok(True, _name)
ok(L2.parse_targets("formula:-0.05,code:-0.02")
   == {"formula": -0.05, "code": -0.02},
   "parse targets CLI")
ok(L2.parse_floors("copy:0.008")["copy"] == 0.008,
   "parse floors CLI")

# --- L3 score: floor violation penalty, feasible age
_sbad = dict(bad)
_sbad["delta"] = {c: round(bad["nll"][c] - base["nll"][c], 4)
                  for c in L2.CATS}
_sgood = dict(good)
_sgood["delta"] = {c: round(good["nll"][c]
                            - base["nll"][c], 4)
                   for c in L2.CATS}
ok(L2.ccai_score(_sbad, targets=_mt)
   > L2.ccai_score(_sgood, targets=_mt),
   "score penalty: infeasible bad > feasible good "
   "(mean kom holeo)")
ok(L2.ccai_score({"nll": {"mean": float("nan")}})
   == float("inf"), "score nan inf")

# --- L3 adjust multi-target: code target miss -> alpha bare
_adj_mt = L2.make_adjust(targets={"formula": -0.05,
                                  "code": -0.04})
_m_mt = {"delta": {"chat": 0.0, "code": -0.0356,
                   "math": -0.01, "formula": -0.0831,
                   "copy": 0.0}}
ok(_adj_mt([], _m_mt, {"alpha": 0.45})["alpha"] == 0.6,
   "multi-target gain kom adjust alpha bare")

# --- L3 grid search: candidate nije khuje, perfect e save 1
_gsaves = []
_grep = L2.run_recipe_search(
    {"x": 0.0}, {"alpha": 0.6}, edit_fn, check_fn,
    perfect_fn, lambda st: dict(st),
    lambda st, snap: st.update(snap),
    save_fn=lambda st: _gsaves.append(dict(st)),
    max_evals=8, strategy="grid",
    candidates=[{"alpha": a}
                for a in (0.6, 0.5, 0.45, 0.4)],
    score_fn=lambda m: m["err"])
ok(_grep["perfect"] and _grep["saved"] and len(_gsaves) == 1
   and _gsaves[0]["x"] == 0.45 and _grep["evaluations"] == 3,
   "grid search perfect candidate e theme save ekbar")
_gsaves2 = []
_grep2 = L2.run_recipe_search(
    {"x": 0.0}, {"alpha": 0.6}, edit_fn, check_fn,
    perfect_fn, lambda st: dict(st),
    lambda st, snap: st.update(snap),
    save_fn=lambda st: _gsaves2.append(dict(st)),
    max_evals=8, strategy="grid",
    candidates=[{"alpha": 0.6}, {"alpha": 0.5}],
    score_fn=lambda m: m["err"])
ok(not _grep2["perfect"] and not _grep2["saved"]
   and _gsaves2 == [] and _grep2["best_recipe"]["alpha"] == 0.5,
   "grid perfect na hole save na, best track thik")

# --- L3 coordinate search: 2-param (alpha + tokemb_scale)
_cstate = {"x": 0.0, "y": 1.0}


def _cedit(st, recipe):
    st["x"] = recipe["alpha"]
    st["y"] = recipe["tokemb_scale"]


def _ccheck(st):
    return {"err": abs(st["x"] - 0.45)
            + abs(st["y"] - 0.99)}


_csaves = []
_crep = L2.run_recipe_search(
    _cstate, {"alpha": 0.6, "tokemb_scale": 1.0},
    _cedit, _ccheck, perfect_fn, lambda st: dict(st),
    lambda st, snap: st.update(snap),
    save_fn=lambda st: _csaves.append(dict(st)),
    max_evals=16, strategy="coordinate",
    param_steps={"alpha": 0.15, "tokemb_scale": 0.01},
    param_bounds={"alpha": (0.05, 0.9),
                  "tokemb_scale": (0.9, 1.1)},
    score_fn=lambda m: m["err"])
ok(_crep["perfect"] and len(_csaves) == 1
   and _csaves[0] == {"x": 0.45, "y": 0.99},
   "coordinate search 2-param perfect khuje pay")

# --- L3 exam gate loop: probe perfect, exam fail -> continue
_exam_calls = {"n": 0}


def _exam_fn(st):
    _exam_calls["n"] += 1
    # base exam + prothom candidate fail, porer ta pass
    return {"bad": 1 if _exam_calls["n"] == 2 else 0}


def _exam_gate(exam, base_exam):
    return (exam["bad"] == 0,
            ["exam regression"] if exam["bad"]
            else ["exam pass"])


_esaves = []
_erep = L2.run_in_memory_loop(
    {"x": 0.0}, {"alpha": 0.45}, edit_fn, check_fn,
    lambda h, m, r: {"alpha": 0.45}, perfect_fn,
    lambda st: dict(st), lambda st, snap: st.update(snap),
    save_fn=lambda st: _esaves.append(dict(st)),
    max_iter=4, score_fn=lambda m: m["err"],
    exam_fn=_exam_fn, exam_gate_fn=_exam_gate,
    exam_label="test held-out")
# adjust same recipe dile loop theme jay: exam fail candidate
# save hoy nai, perfect-o na -- honest refuse
ok(not _erep["perfect"] and _erep["probe_perfect"]
   and not _erep["saved"] and _esaves == []
   and _erep["exam_gate"]["evaluations"] == 1,
   "exam gate fail: probe perfect holeo save refuse")

# loop e exam fail -> adjust fix -> exam pass -> save
_exam_loop = {"n": 0}


def _exam_fn_loop(st):
    _exam_loop["n"] += 1
    return {"bad": 1 if _exam_loop["n"] == 2 else 0}


_lsaves = []
_lrep = L2.run_in_memory_loop(
    {"x": 0.0}, {"alpha": 0.45}, edit_fn, check_fn,
    lambda h, m, r: {"alpha": 0.3},
    lambda m, b: (m["x"] in (0.45, 0.3), ["probe"]),
    lambda st: dict(st), lambda st, snap: st.update(snap),
    save_fn=lambda st: _lsaves.append(dict(st)),
    max_iter=4, score_fn=lambda m: m["err"],
    exam_fn=_exam_fn_loop, exam_gate_fn=_exam_gate,
    exam_label="test held-out")
ok(_lrep["perfect"] and _lrep["saved"]
   and len(_lsaves) == 1 and _lsaves[0]["x"] == 0.3
   and _lrep["iterations"] == 2,
   "loop exam fail -> fix -> pass -> save ekbar")

# exam fail er por alada candidate e pass -> save
_seq = {"alphas": [0.45, 0.45]}
_exam2 = {"n": 0}


def _exam_fn2(st):
    _exam2["n"] += 1
    return {"bad": 1 if _exam2["n"] == 2 else 0}


def _perfect2(m, base_m):
    return (m["x"] in (0.45, 0.3), ["probe"])


_esaves2 = []
_erep2 = L2.run_recipe_search(
    {"x": 0.0}, {"alpha": 0.45}, edit_fn, check_fn,
    _perfect2, lambda st: dict(st),
    lambda st, snap: st.update(snap),
    save_fn=lambda st: _esaves2.append(dict(st)),
    max_evals=8, strategy="grid",
    candidates=[{"alpha": 0.45}, {"alpha": 0.3}],
    score_fn=lambda m: m["err"],
    exam_fn=_exam_fn2, exam_gate_fn=_exam_gate,
    exam_label="test held-out")
ok(_erep2["perfect"] and _erep2["saved"]
   and len(_esaves2) == 1 and _esaves2[0]["x"] == 0.3
   and _erep2["evaluations"] == 2,
   "exam fail candidate skip, porer candidate save")

# save_best + exam regression -> save refuse
_esaves3 = []
_erep3 = L2.run_recipe_search(
    {"x": 0.0}, {"alpha": 0.5}, edit_fn, check_fn,
    perfect_fn, lambda st: dict(st),
    lambda st, snap: st.update(snap),
    save_fn=lambda st: _esaves3.append(dict(st)),
    max_evals=4, strategy="grid",
    candidates=[{"alpha": 0.5}], save_best=True,
    score_fn=lambda m: m["err"],
    exam_fn=lambda st: {"bad": 0 if st["x"] == 0.0 else 1},
    exam_gate_fn=_exam_gate, exam_label="test held-out")
ok(not _erep3["saved"] and _esaves3 == []
   and _erep3["exam_gate"]["refused_save"],
   "save-best exam regression e refuse")

# --- L3 ccai exam gate hisab + disjoint set structure
_exam_base = {"nll": {c: 1.0 for c in L2.CATS}
              | {"mean": 1.0}, "gen_exact": 8,
              "gen_total": 10}
_exam_ok_m = {"nll": {c: 1.01 for c in L2.CATS}
              | {"mean": 1.01}, "gen_exact": 8,
              "gen_total": 10}
_exam_bad_m = {"nll": {c: 1.0 for c in L2.CATS}
               | {"mean": 1.0, "copy": 1.09},
               "gen_exact": 8, "gen_total": 10}
ok(L2.ccai_exam_gate(_exam_ok_m, _exam_base)[0],
   "exam gate choto regression pass")
ok(not L2.ccai_exam_gate(_exam_bad_m, _exam_base)[0],
   "exam gate category regression fail")
_prompts = [p for items in L2.EXAM_PROBES.values()
            for p, _ in items]
ok(set(L2.EXAM_PROBES) == set(L2.CATS)
   and len(_prompts) == len(set(_prompts)) == 10,
   "exam set 5 category 10 unique prompt")

# --- L3 history strict JSON: nan metric eo parse hoy
import json as _json
_jrep = L2.run_recipe_search(
    {"x": 0.0}, {"alpha": 0.6}, edit_fn,
    lambda st: {"err": float("nan"), "x": st["x"]},
    perfect_fn, lambda st: dict(st),
    lambda st, snap: st.update(snap),
    max_evals=2, strategy="grid",
    candidates=[{"alpha": 0.6}],
    score_fn=lambda m: m["err"])
_jtext = L2.history_to_json(_jrep["history"])
ok("NaN" not in _jtext and "Infinity" not in _jtext
   and _json.loads(_jtext)[1]["score"] is None,
   "history strict JSON nan/inf chara")

print(f"ALL PASS ({PASS})")
