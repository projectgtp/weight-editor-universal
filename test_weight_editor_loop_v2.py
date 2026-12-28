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

print(f"ALL PASS ({PASS})")
