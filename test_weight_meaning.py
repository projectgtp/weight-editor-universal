#!/usr/bin/env python3
"""weight_meaning tests: synthetic known matrix diye number proof.

- rank-1 matrix -> effective rank ~1, top1 energy ~100%
- identity -> effective rank = dim, stable rank = dim
- outlier bosano embedding row -> top row index exact
- dead row/col, norm near-zero channel detection
- same-role layer cosine: identical=1, orthogonal=0
- synthetic safetensors file decode, original hash unchanged
- boro matrix SVD honest skip

Run: nice python3 kit/test_weight_meaning.py
"""
import json
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_formats as WF  # noqa: E402
import weight_meaning as WM  # noqa: E402

TMP = tempfile.mkdtemp(prefix="weight-meaning-test-",
                       dir=os.path.expanduser("~/tmp")
                       if os.path.isdir(os.path.expanduser("~/tmp"))
                       else None)
rng = np.random.RandomState(11)


def check(cond, msg):
    assert cond, msg
    print("PASS", msg)


# --- rank-1: u v^T, effective rank 1 hote hobe ---
u = rng.randn(40, 1)
v = rng.randn(1, 24)
r1 = WM.analyze_array("layers.0.gatew", (u @ v).astype(np.float32))
check(abs(r1["svd"]["effective_rank"] - 1.0) < 0.01,
      f"rank-1 effective_rank={r1['svd']['effective_rank']} ~1")
check(r1["svd"]["top1_energy_share"] > 0.999,
      f"rank-1 top1 energy={r1['svd']['top1_energy_share']} ~1")
check(r1["svd"]["rank_99pct_energy"] == 1, "rank-1 99% rank=1")

# --- identity: sob direction soman ---
ident = WM.analyze_array("layers.0.projw",
                         np.eye(16, dtype=np.float32))
check(abs(ident["svd"]["effective_rank"] - 16.0) < 0.01,
      f"identity effective_rank={ident['svd']['effective_rank']} =16")
check(abs(ident["svd"]["stable_rank"] - 16.0) < 0.01,
      "identity stable_rank=16")

# --- random gaussian: effective rank majhari, rank-1 er cheye boro ---
gauss = WM.analyze_array("layers.1.gatew",
                         rng.randn(64, 64).astype(np.float32) * 0.1)
check(gauss["svd"]["effective_rank"] > 20,
      f"gaussian effective_rank={gauss['svd']['effective_rank']} >20")

# --- embedding outlier row: index 7 te boro row ---
emb = (rng.randn(100, 16) * 0.05).astype(np.float32)
emb[7] *= 40.0
emb[3] = 0.0
er = WM.analyze_array("tokEmb", emb)
top = er["embedding_profile"]["top_rows"][0]
check(top["index"] == 7 and top["robust_z"] > 10,
      f"embedding outlier row index={top['index']} z={top['robust_z']}")
check(er["embedding_profile"]["dead_rows"] == 1,
      "embedding dead row (index 3) dhora porlo")
check(er["row_norms"]["dead_indices"] == [3],
      "dead row index exact [3]")

# --- outlier element: ekta boro number ---
mat = (rng.randn(50, 50) * 0.01).astype(np.float32)
mat[10, 10] = 5.0
mr = WM.analyze_array("layers.0.downw", mat)
check(mr["stats"]["max_abs"] == 5.0
      and mr["stats"]["outlier_count_5mad"] >= 1
      and mr["stats"]["max_abs_over_std"] > 10,
      f"outlier element max={mr['stats']['max_abs']} "
      f"count={mr['stats']['outlier_count_5mad']}")

# --- dead col + norm profile ---
mat2 = rng.randn(20, 12).astype(np.float32)
mat2[:, 5] = 0.0
dr = WM.analyze_array("layers.2.upw", mat2)
check(dr["col_norms"]["dead_indices"] == [5],
      "dead col index exact [5]")
norm_arr = np.ones(32, dtype=np.float32)
norm_arr[:4] = 0.0
norm_arr[10] = -1.0
nr = WM.analyze_array("layers.0.rms1w", norm_arr)
check(nr["norm_profile"]["near_zero_frac"] == 0.125
      and abs(nr["norm_profile"]["negative_frac"] - 1 / 32) < 1e-3,
      f"norm profile near-zero={nr['norm_profile']['near_zero_frac']} "
      f"negative={nr['norm_profile']['negative_frac']}")

# --- same-role cosine: identical=1, orthogonal=0 ---
a = rng.randn(8, 8).astype(np.float32)
rows = [WM.analyze_array("layers.0.gatew", a),
        WM.analyze_array("layers.1.gatew", a.copy()),
        WM.analyze_array("layers.2.gatew",
                         np.roll(a, 1, axis=0) * 0
                         + np.eye(8, dtype=np.float32))]
cache = {"layers.0.gatew": a.astype(np.float64).reshape(-1),
         "layers.1.gatew": a.astype(np.float64).reshape(-1),
         "layers.2.gatew": np.eye(8).reshape(-1)}
# orthogonal pair alada kore: e1 vs e2 direction matrix
rows2 = [WM.analyze_array("layers.0.upw",
                          np.diag([1.0, 0, 0, 0]).astype(np.float32)),
         WM.analyze_array("layers.1.upw",
                          np.diag([0.0, 1, 0, 0]).astype(np.float32))]
cache2 = {"layers.0.upw": np.diag([1.0, 0, 0, 0]).reshape(-1),
          "layers.1.upw": np.diag([0.0, 1, 0, 0]).reshape(-1)}
cos = WM.cosine_roles(rows, cache)
check(cos["layers.*.gatew"]["adjacent"][0]["cosine"] == 1.0,
      "identical layer cosine=1.0")
cos2 = WM.cosine_roles(rows2, cache2)
check(cos2["layers.*.upw"]["adjacent"][0]["cosine"] == 0.0,
      "orthogonal layer cosine=0.0")

# --- SVD cap honest skip ---
big = WM.svd_summary(np.zeros((2000, 2000), dtype=np.float32),
                     cap_elems=1000)
check("skipped" in big, f"boro matrix SVD skip: {big['skipped'][:40]}")

# --- synthetic safetensors file: full decode, hash unchanged ---
def make_safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        raw = WF.encode_st(arr.astype(np.float32), "F32")
        header[name] = {"dtype": "F32", "shape": list(arr.shape),
                        "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hj = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


st_path = os.path.join(TMP, "meaning.safetensors")
make_safetensors(st_path, {
    "model.embed_tokens.weight": emb,
    "model.layers.0.mlp.gate_proj.weight": (u @ v).astype(np.float32),
    "model.layers.1.mlp.gate_proj.weight": (u @ v).astype(np.float32),
    "model.layers.0.input_layernorm.weight": norm_arr[:16],
})
h0 = WF.sha256(st_path)
rep = WM.decode_meaning(st_path)
check(WF.sha256(st_path) == h0 and rep["original_unchanged"],
      "safetensors decode original hash unchanged")
check(rep["format"] == "safetensors" and rep["tensors_decoded"] == 4,
      "safetensors 4 tensor decoded")
gate_cos = rep["same_role_cosine"][
    "model.layers.*.mlp.gate_proj.weight"]["adjacent"][0]["cosine"]
check(gate_cos == 1.0, f"file theke identical gate cosine={gate_cos}")
md = WM.render_markdown(rep)
check("Honesty" in md and "distributed" in md,
      "markdown brief e honesty block ache")
json.dumps(rep)  # JSON serializable proof
check(True, "report JSON serializable")

print("ALL PASS", TMP)

# --- explain_value: -0.041 / 0.560 type proshno ---
known = np.array([-1.0, -0.5, -0.041, 0.0, 0.041, 0.5, 1.0],
                 dtype=np.float32)
ex = WM.explain_value_in_array("layers.0.gatew", known, -0.041,
                               fmt="ccai")
# 7 ta number er 3 ta <= -0.041 -> percentile 42.857
check(abs(ex["distribution"]["percentile_of_value"] - 42.857) < 0.01,
      f"explain -0.041 percentile={ex['distribution']['percentile_of_value']}")
check(ex["sign"].startswith("negative")
      and ex["contribution_w_times_activation"]["examples"]["a=1"]
      == -0.041
      and ex["contribution_w_times_activation"]["examples"]["a=-1"]
      == 0.041,
      "explain sign+contribution w*a exact")
ex_big = WM.explain_value_in_array("layers.0.gatew",
                                   rng.randn(1000, 10).astype(
                                       np.float32) * 0.06, 0.560)
check(ex_big["distribution"]["pct_weights_abs_bigger"] < 0.01
      and "outlier" in ex_big["distribution"]["size_class"],
      f"explain 0.560 std0.06 tensor e outlier, boro ache "
      f"{ex_big['distribution']['pct_weights_abs_bigger']}%")
# same number, norm e mane alada (scale, push/pull na)
ex_norm = WM.explain_value_in_array("layers.0.rms1w",
                                    np.ones(32, dtype=np.float32),
                                    0.560)
check(ex_norm["role_kind"] == "norm"
      and "scale" in ex_norm["sign_meaning"]
      and ex["role_kind"] == "mlp_in",
      "same 0.560: norm e scale, gate e push -- mane alada")
# file theke explain, hash unchanged
ex_file = WM.explain_value(st_path, "model.layers.0.mlp.gate_proj.weight",
                           -0.041)
check(ex_file["original_unchanged"]
      and WF.sha256(st_path) == h0,
      "explain_value file read-only hash unchanged")
print("EXPLAIN PASS")
