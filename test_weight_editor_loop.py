#!/usr/bin/env python3
"""weight_editor_loop test: rank/verdict/recipe/ledger, torch chara."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_editor_loop as L

PASS = 0


def ok(cond, name):
    global PASS
    assert cond, f"FAIL {name}"
    PASS += 1
    print("PASS", name)


def gen(n_exact, tot=15):
    rows = [{"exact_prefix": i < n_exact} for i in range(tot)]
    return {"chat": rows}


BASE = {"chat": 0.0, "code": 2.0, "math": 0.1,
        "formula": 2.4, "copy": 0.7, "mean": 1.04}

# verdict: keep (2+ category gain, floor pass, gen same)
v = L.verdict(BASE, {"chat": 0.0, "code": 1.98, "math": 0.09,
                     "formula": 2.38, "copy": 0.7,
                     "mean": 1.03}, gen(8), gen(8))
ok(v["verdict"] == "keep" and not v["promotion"], "keep")

# single category flip -> keep na, keep-for-study
v = L.verdict(BASE, {"chat": 0.0, "code": 2.0, "math": 0.1,
                     "formula": 2.30, "copy": 0.7,
                     "mean": 1.02}, gen(8), gen(9))
ok(v["verdict"] == "keep-for-study", "single flip study")

# regression floor bhanghle gain thakleo reject
v = L.verdict(BASE, {"chat": 0.05, "code": 1.9, "math": 0.1,
                     "formula": 2.3, "copy": 0.7,
                     "mean": 1.01}, gen(8), gen(8))
ok(v["verdict"] == "reject", "floor reject")

# generation drop 2 -> reject
v = L.verdict(BASE, {"chat": 0.0, "code": 1.98, "math": 0.09,
                     "formula": 2.38, "copy": 0.7,
                     "mean": 1.03}, gen(8), gen(6))
ok(v["verdict"] == "reject", "gen drop reject")

# no gain -> reject
v = L.verdict(BASE, dict(BASE), gen(8), gen(8))
ok(v["verdict"] == "reject", "no gain reject")

# rank: master hint boost + L0 runtime boost, score formula
master = {"meaning": {"editor_hints": [
              {"where": "tokEmb"}, {"where": "layers.5.projw"},
              {"where": "layer5"}]},
          "runtime": {"layers": [
              {"residual_cos_in_out_mean": 0.336}]}}
cands = L.rank_candidates(master, "old.ccai2")
ok(len(cands) == 6, "6 candidate")
ok(cands[0]["id"] == "early-mlp-blend10", "early-mlp rank1")
ok(all(cands[i]["score"] >= cands[i + 1]["score"]
       for i in range(5)), "score sorted")
by = {c["id"]: c for c in cands}
ok(by["tokemb-scale099"]["master_boost"] == 0.5, "hint boost")
ok(by["early-mlp-blend10"]["master_boost"] == 0.5, "L0 boost")
ok(by["mlp-blend20"]["score"] == round(
    2 * 3 + 1.9 - 1.2, 3), "score formula")

# recipe auto-generate: ops valid shape
for c in cands:
    ok(bool(c["recipe"]["ops"]), f"recipe {c['id']}")
ok(by["rankone-rome-a03"]["recipe"]["ops"][0]["op"]
   == "rank_one_contrast", "rankone recipe")

# run_loop fake probe/apply: ledger + hash + verdict record
with tempfile.TemporaryDirectory() as td:
    model = os.path.join(td, "model.ccai2")
    source = os.path.join(td, "old.ccai2")
    open(model, "wb").write(b"model-bytes")
    open(source, "wb").write(b"old-bytes")
    ledger = os.path.join(td, "ledger.jsonl")

    def fake_apply(mp, cand, out):
        open(out, "wb").write(b"edited-" + cand["id"].encode())
        return {"fake": True}

    def fake_probe(path):
        if path == model:
            nll, exact = BASE, 8
        else:
            nll = {"chat": 0.0, "code": 1.98, "math": 0.09,
                   "formula": 2.38, "copy": 0.7, "mean": 1.03}
            exact = 8
        generation = {c: [{"prompt": "p", "output": "o",
                           "exact_prefix": True}]
                      for c in L.CATS}
        # exact count 8 banate extra row
        generation["chat"] += [{"prompt": "p", "output": "o",
                                "exact_prefix": True}] * 3
        return {"nll": nll, "gen_exact": exact,
                "gen_total": 15, "generation": generation}

    rep = L.run_loop(model, source, os.path.join(td, "out"),
                     ledger, master=master, max_candidates=2,
                     probe_fn=fake_probe, apply_fn=fake_apply)
    ok(rep["original_unchanged"], "original unchanged")
    ok(len(rep["candidates"]) == 2, "2 try")
    lines = open(ledger).read().strip().split("\n")
    ok(len(lines) == 2, "ledger 2 line")
    row = json.loads(lines[0])
    ok(row["verdict"] == "keep" and row["recipe"]["ops"],
       "ledger row verdict+recipe")
    ok(os.path.isfile(os.path.join(
        td, "out", "recipes", "early-mlp-blend10.json")),
        "recipe file")

# source == model refuse
try:
    L.run_loop("x.ccai2", "x.ccai2", "/tmp/nope", None)
    ok(False, "source==model refuse")
except AssertionError:
    ok(True, "source==model refuse")

print(f"ALL PASS ({PASS})")
