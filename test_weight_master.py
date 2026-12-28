#!/usr/bin/env python3
"""weight_master synthetic proof: npz ek command brief."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)
import weight_master as WM  # noqa: E402

PASS = []


def check(name, cond):
    assert cond, f"FAIL {name}"
    PASS.append(name)
    print("PASS", name)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as d:
        model = os.path.join(d, "synth.npz")
        np.savez(
            model,
            **{"tokEmb": rng.normal(0, 0.07, (64, 32)).astype("f4"),
               "layers.0.gatew": rng.normal(0, 0.06, (32, 64)).astype("f4"),
               "layers.0.downw": rng.normal(0, 0.06, (64, 32)).astype("f4"),
               "layers.1.gatew": rng.normal(0, 0.06, (32, 64)).astype("f4"),
               "layers.1.downw": rng.normal(0, 0.06, (64, 32)).astype("f4"),
               "finalRmsw": np.ones(32, dtype="f4"),
               "labels": np.array(["a", "b"])})
        before = sha(model)
        rep = WM.master_report(model)
        check("detect npz", rep["format"] == "npz")
        check("params", rep["structure"]["params"] ==
              64 * 32 + 4 * 32 * 64 + 32 + 2)
        check("layers inferred 0,1",
              rep["structure"]["layers_inferred"] == [0, 1])
        check("meaning ok", not rep["meaning"].get("skipped"))
        check("explain default 2 sample",
              len(rep["explain_samples"]) == 2 and
              rep["explain_samples"][0]["value"] == -0.041 and
              rep["explain_samples"][1]["value"] == 0.560)
        cap = rep["edit_capability"]["totals"]
        check("edit exact 6 refuse 1 (labels)",
              cap["exact"]["tensors"] == 6 and
              cap["refuse"]["tensors"] == 1 and
              cap["lossy"]["tensors"] == 0)
        check("runtime honest skip non-ccai",
              rep["runtime"].get("skipped") and
              "adapter nai" in rep["runtime"]["reason"])
        check("editor brief known/unknown/risk",
              rep["editor_brief"]["known"] and
              rep["editor_brief"]["unknown"] and
              rep["editor_brief"]["risks"])
        check("original unchanged",
              rep["original_unchanged"] and sha(model) == before)
        brief = WM.render_brief(rep)
        for needle in ("Weight Master Brief", "Meaning decode",
                       "Explain sample", "Edit capability",
                       "Runtime activation", "Ki jana",
                       "Ki ajana", "Edit candidate", "Risk"):
            check(f"brief e {needle}", needle in brief)
        # CLI ek command
        out_md, out_json = os.path.join(d, "b.md"), os.path.join(d, "b.json")
        r = subprocess.run(
            [sys.executable, os.path.join(KIT, "weight_master.py"),
             model, "--brief", out_md, "--json", out_json],
            capture_output=True, text=True, timeout=120)
        check("CLI exit 0", r.returncode == 0)
        check("CLI brief+json file",
              os.path.getsize(out_md) > 500 and
              json.load(open(out_json))["schema"] ==
              "chromamind.weight-master/1")
        check("CLI poreo original unchanged", sha(model) == before)
        # explicit explain
        rep2 = WM.master_report(
            model, explain_specs=["layers.0.gatew=0.560"],
            runtime=False)
        check("explicit explain",
              rep2["explain_samples"][0]["tensor"] ==
              "layers.0.gatew")
    print(f"ALL MASTER TESTS PASS ({len(PASS)})")


if __name__ == "__main__":
    main()
