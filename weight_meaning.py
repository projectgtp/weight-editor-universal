#!/usr/bin/env python3
"""Passive weight-meaning decoder for a big Editor AI.

weight_formats.py bole file e ki ki tensor ache (structure).
Ei module bole number gulo kemon sajano (meaning er passive ongsho):

- per-tensor / per-group / per-layer stats: mean/std/min/max,
  sparsity, near-zero, robust outlier fraction, kurtosis
- 2D matrix: row/col norm spread, dead channel hint,
  SVD spectrum -> effective rank / stable rank / energy rank
  (size cap ache, boro matrix honest skip)
- same-role layer der moddhe cosine similarity
  (layers.0.gatew vs layers.1.gatew ...)
- embedding row-norm outlier (index only, token text na)
- norm-tensor scale profile (near-zero / negative / boro channel)
- editor hints: evidence shoho, confidence shoho

HONESTY (sobcheye boro kotha):
Weight = distributed number. Ekta weight e ekta word/fact thake na.
Meaning ashe role + activation + behaviour tin ta mile.
Ei decoder passive: file pore structure+number er pattern dey,
kintu "ei neuron ei fact jane" emon label dey na -- setar jonno
runtime adapter diye activation/probe lagbe (ROME/MEMIT, activation
patching, logit lens, SAE -- report e plan ache).
Original file kokhono lekha hoy na: hash age-pore verify.

Usage:
  weight_meaning.py --ckpt X.ccai2 [--json out.json] [--md out.md]
                    [--svd-cap-elems N] [--svd-budget-elems N] [--stats-cap-bytes N]
Format auto-discover weight_formats diye (safetensors/GGUF/CCAI,
ar pore bin/ONNX jog hole parse/read_tensor thaklei cholbe).
Quantized decode na hole tensor skipped list e jay, fake number na.
"""
import argparse
import json
import math
import os
import re
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import weight_formats as WF  # noqa: E402

LAYER_RE = re.compile(r"(?:layers?|blk|blocks?|h)\.(\d+)\.")
NEAR_ZERO = 1e-4


def _r(x, nd=6):
    """JSON-safe rounded float (nan/inf -> None)."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return round(x, nd)


def layer_index(name):
    m = LAYER_RE.search(name.lower())
    return int(m.group(1)) if m else None


def canonical_role(name):
    """layers.3.gatew -> layers.*.gatew (same-role grouping)."""
    return LAYER_RE.sub(lambda m: m.group(0).split(".")[0] + ".*.",
                        name, count=1)


def _robust_outliers(flat):
    """Median/MAD diye outlier: |x-med| > 5 * 1.4826 * MAD."""
    med = float(np.median(flat))
    mad = float(np.median(np.abs(flat - med)))
    scale = 1.4826 * mad
    if scale <= 0:
        return med, mad, 0.0, 0
    dev = np.abs(flat - med)
    count = int((dev > 5.0 * scale).sum())
    return med, mad, count / flat.size, count


def _norm_spread(norms):
    norms = np.asarray(norms, dtype=np.float64)
    med = float(np.median(norms)) if norms.size else 0.0
    mean = float(norms.mean()) if norms.size else 0.0
    order = np.argsort(norms)
    dead = np.where(norms < 0.01 * med)[0] if med > 0 else \
        np.where(norms == 0)[0]
    near_dead = int((norms < 0.1 * med).sum()) if med > 0 else 0
    return {
        "count": int(norms.size),
        "mean": _r(mean, 4), "median": _r(med, 4),
        "min": _r(norms.min(), 4) if norms.size else None,
        "max": _r(norms.max(), 4) if norms.size else None,
        "cv": _r(norms.std() / mean, 4) if mean > 0 else None,
        "max_over_median": _r(norms.max() / med, 3)
        if med > 0 and norms.size else None,
        "dead_count": int(dead.size),
        "dead_indices": [int(i) for i in dead[:20]],
        "near_dead_count": near_dead,
        "top_indices": [int(i) for i in order[-5:][::-1]],
        "top_norms": [_r(norms[i], 4) for i in order[-5:][::-1]],
        "bottom_indices": [int(i) for i in order[:5]],
        "bottom_norms": [_r(norms[i], 4) for i in order[:5]],
    }


def svd_summary(arr, cap_elems=2_000_000, cap_min_dim=1024):
    """SVD spectrum summary. Boro hole honest skip, fake na."""
    if arr.ndim != 2 or min(arr.shape) < 2:
        return {"skipped": "2D matrix na"}
    if arr.size > cap_elems or min(arr.shape) > cap_min_dim:
        return {"skipped": f"size cap: {arr.shape} elems={arr.size} "
                           f"> cap {cap_elems} ba min_dim > "
                           f"{cap_min_dim}; randomized SVD adapter "
                           f"lagbe"}
    a = arr.astype(np.float64) if arr.size <= 500_000 \
        else arr.astype(np.float32)
    try:
        s = np.linalg.svd(a, compute_uv=False).astype(np.float64)
    except np.linalg.LinAlgError as e:
        return {"skipped": f"SVD converge hoy nai: {e}"}
    energy = s ** 2
    total = float(energy.sum())
    if total <= 0:
        return {"skipped": "zero matrix, spectrum nai"}
    p = energy / total
    nz = p[p > 0]
    erank = float(np.exp(-(nz * np.log(nz)).sum()))
    cum = np.cumsum(p)

    def rank_at(frac):
        return int(np.searchsorted(cum, frac) + 1)

    pos = s[s > s[0] * 1e-12] if s[0] > 0 else s[:0]
    return {
        "shape": list(arr.shape),
        "spectral_norm": _r(s[0], 4),
        "stable_rank": _r(total / float(s[0] ** 2), 3),
        "effective_rank": _r(erank, 3),
        "effective_rank_ratio": _r(erank / min(arr.shape), 4),
        "rank_90pct_energy": rank_at(0.90),
        "rank_95pct_energy": rank_at(0.95),
        "rank_99pct_energy": rank_at(0.99),
        "top1_energy_share": _r(p[0], 4),
        "top5_energy_share": _r(p[:5].sum(), 4),
        "top10_energy_share": _r(p[:10].sum(), 4),
        "condition_estimate": _r(s[0] / pos[-1], 2)
        if pos.size else None,
        "singular_values_head": [_r(v, 4) for v in s[:10]],
        "note": "effective rank choto = koyekta direction e beshi "
                "shokti; boro = chorano. Konta bhalo seta behaviour "
                "chara bola jay na.",
    }


def tensor_stats(arr):
    flat = arr.astype(np.float64).reshape(-1)
    n = flat.size
    mean = float(flat.mean()) if n else 0.0
    std = float(flat.std()) if n else 0.0
    med, mad, out_frac, out_count = _robust_outliers(flat) \
        if n else (0.0, 0.0, 0.0, 0)
    centered = flat - mean
    kurt = float((centered ** 4).mean() / std ** 4) \
        if std > 0 else None
    skew = float((centered ** 3).mean() / std ** 3) \
        if std > 0 else None
    return {
        "mean": _r(mean), "std": _r(std), "median": _r(med),
        "mad": _r(mad), "min": _r(flat.min(), 4) if n else None,
        "max": _r(flat.max(), 4) if n else None,
        "p1": _r(np.percentile(flat, 1), 4) if n else None,
        "p99": _r(np.percentile(flat, 99), 4) if n else None,
        "norm": _r(np.linalg.norm(flat), 3),
        "rms": _r(math.sqrt(float((flat ** 2).mean())), 6)
        if n else None,
        "zero_frac": _r(float((flat == 0).mean()), 6) if n else None,
        "near_zero_frac": _r(float((np.abs(flat) < NEAR_ZERO).mean()),
                             6) if n else None,
        "outlier_frac_5mad": _r(out_frac, 6),
        "outlier_count_5mad": out_count,
        "max_abs": _r(np.abs(flat).max(), 4) if n else None,
        "max_abs_over_std": _r(np.abs(flat).max() / std, 2)
        if std > 0 else None,
        "kurtosis": _r(kurt, 3), "skew": _r(skew, 3),
        "nonfinite_count": int((~np.isfinite(flat)).sum())
        if n else 0,
        "_sum": float(flat.sum()), "_sumsq": float((flat ** 2).sum()),
        "_zero": int((flat == 0).sum()),
        "_near_zero": int((np.abs(flat) < NEAR_ZERO).sum()),
        "_outlier": out_count,
    }


def _is_embedding(name, group):
    n = name.lower()
    return group in ("embedding", "tokEmb") or any(
        k in n for k in ("embed_tokens", "token_embd", "wte",
                         "tokemb", "word_embeddings"))


def _is_norm(name, role):
    n = name.lower()
    return "normalization" in role or any(
        k in n for k in ("rms", "norm", "ln_", "layernorm"))


def analyze_array(name, arr, group=None, role=None,
                  svd_cap_elems=2_000_000):
    """Ekta array er full passive decode (synthetic test eo chole)."""
    if group is None or role is None:
        g, r = WF.infer_group_role(name)
        group = group or g
        role = role or r
    arr = np.asarray(arr)
    row = {
        "name": name, "shape": list(arr.shape),
        "params": int(arr.size), "group": group, "role": role,
        "layer": layer_index(name),
        "canonical_role": canonical_role(name),
        "stats": tensor_stats(arr),
    }
    if arr.ndim == 2:
        a64 = arr.astype(np.float64)
        row["row_norms"] = _norm_spread(np.linalg.norm(a64, axis=1))
        row["col_norms"] = _norm_spread(np.linalg.norm(a64, axis=0))
        if svd_cap_elems <= 0:
            row["svd"] = {"skipped": "SVD total budget sesh "
                          "(boro model e sob tensor SVD CPU khay; "
                          "--svd-budget-elems barale cholbe)"}
        else:
            row["svd"] = svd_summary(arr, cap_elems=svd_cap_elems)
        row["channel_hints"] = {
            "dead_rows": row["row_norms"]["dead_count"],
            "dead_cols": row["col_norms"]["dead_count"],
            "near_dead_rows": row["row_norms"]["near_dead_count"],
            "near_dead_cols": row["col_norms"]["near_dead_count"],
            "note": "dead = norm median er 1% er niche. Activation "
                    "chara 'ei channel kaj kore na' confirm na -- "
                    "input scale boro hole choto weight o kaj "
                    "korte pare. Hint matro, probe lagbe.",
        }
    if _is_embedding(name, group) and arr.ndim == 2 \
            and arr.size:
        norms = np.linalg.norm(arr.astype(np.float64), axis=1)
        med = float(np.median(norms))
        mad = float(np.median(np.abs(norms - med)))
        scale = 1.4826 * mad
        z = (norms - med) / scale if scale > 0 else np.zeros_like(norms)
        order = np.argsort(norms)
        row["embedding_profile"] = {
            "rows": int(norms.size), "dim": int(arr.shape[1]),
            "row_norm_median": _r(med, 4),
            "row_norm_max": _r(norms.max(), 4),
            "top_rows": [{"index": int(i), "norm": _r(norms[i], 4),
                          "robust_z": _r(z[i], 2)}
                         for i in order[-10:][::-1]],
            "bottom_rows": [{"index": int(i), "norm": _r(norms[i], 4),
                             "robust_z": _r(z[i], 2)}
                            for i in order[:10]],
            "rows_z_over_10": int((z > 10).sum()),
            "dead_rows": int((norms < 0.01 * med).sum())
            if med > 0 else int((norms == 0).sum()),
            "note": "index matro -- tokenizer chara kon token seta "
                    "bola jay na, fake label deya hoy nai. Boro norm "
                    "row = oi token er signal shokto hote pare, "
                    "ba training e beshi chap peyeche.",
        }
    if _is_norm(name, role) and arr.ndim == 1 and arr.size:
        flat = arr.astype(np.float64)
        row["norm_profile"] = {
            "channels": int(flat.size),
            "mean": _r(flat.mean(), 4), "min": _r(flat.min(), 4),
            "max": _r(flat.max(), 4),
            "negative_frac": _r(float((flat < 0).mean()), 4),
            "near_zero_frac": _r(float((np.abs(flat) < 0.01).mean()),
                                 4),
            "over_2_frac": _r(float((np.abs(flat) > 2).mean()), 4),
            "cv": _r(flat.std() / abs(flat.mean()), 4)
            if flat.mean() != 0 else None,
            "top_channels": [int(i) for i in
                             np.argsort(np.abs(flat))[-5:][::-1]],
            "top_values": [_r(flat[i], 4) for i in
                           np.argsort(np.abs(flat))[-5:][::-1]],
            "note": "norm scale channel onujayi signal size thik "
                    "kore. Near-zero channel = oi dimension chapa "
                    "porte pare; boro channel = oi dimension "
                    "dominant hote pare. Activation diye verify "
                    "lagbe.",
        }
    return row


def _aggregate(rows):
    """Pooled stats: tensor row gulo theke group/layer/role hisab."""
    n = sum(r["params"] for r in rows)
    if not n:
        return {"params": 0, "tensors": 0}
    s = sum(r["stats"]["_sum"] for r in rows)
    sq = sum(r["stats"]["_sumsq"] for r in rows)
    mean = s / n
    var = max(sq / n - mean ** 2, 0.0)
    return {
        "params": n, "tensors": len(rows),
        "mean": _r(mean), "std": _r(math.sqrt(var)),
        "norm": _r(math.sqrt(sq), 3),
        # sob tensor NaN hole min/max None (age min() empty
        # crash korto, meaning puro fail)
        "min": min((r["stats"]["min"] for r in rows
                    if r["stats"]["min"] is not None),
                   default=None),
        "max": max((r["stats"]["max"] for r in rows
                    if r["stats"]["max"] is not None),
                   default=None),
        "nonfinite_count": sum(
            r["stats"].get("nonfinite_count", 0) for r in rows),
        "zero_frac": _r(sum(r["stats"]["_zero"] for r in rows) / n, 6),
        "near_zero_frac": _r(
            sum(r["stats"]["_near_zero"] for r in rows) / n, 6),
        "outlier_frac_5mad": _r(
            sum(r["stats"]["_outlier"] for r in rows) / n, 6),
        "tensor_names": [r["name"] for r in rows],
    }


def cosine_roles(rows, cache):
    """Same canonical role, alada layer: cosine + norm ratio."""
    by_role = {}
    for r in rows:
        if r["layer"] is not None and r["name"] in cache:
            by_role.setdefault(r["canonical_role"], []).append(r)
    out = {}
    for role_name, items in sorted(by_role.items()):
        items = sorted(items, key=lambda r: r["layer"])
        if len(items) < 2:
            continue
        pairs, adjacent = [], []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = cache[items[i]["name"]], cache[items[j]["name"]]
                if a.shape != b.shape:
                    continue
                na, nb = np.linalg.norm(a), np.linalg.norm(b)
                if na == 0 or nb == 0:
                    continue
                cos = float(np.dot(a, b) / (na * nb))
                rec = {"layers": [items[i]["layer"],
                                  items[j]["layer"]],
                       "cosine": _r(cos, 4),
                       "norm_ratio": _r(nb / na, 4)}
                pairs.append(rec)
                if items[j]["layer"] == items[i]["layer"] + 1:
                    adjacent.append(rec)
        if not pairs:
            continue
        cosines = [p["cosine"] for p in pairs]
        out[role_name] = {
            "layers": [r["layer"] for r in items],
            "shape": items[0]["shape"],
            "cosine_mean": _r(np.mean(cosines), 4),
            "cosine_min": _r(min(cosines), 4),
            "cosine_max": _r(max(cosines), 4),
            "adjacent": adjacent,
            "pairs": pairs,
            "note": "cosine beshi = layer gulo ek-i dike takano "
                    "(redundant ba ek-i kajer dharabahikota hote "
                    "pare); kom/negative = alada kaj ba direction "
                    "bodol. Konta, seta probe chara na.",
        }
    return out


def editor_hints(rows, cosines, layers=None):
    hints = []

    def add(kind, where, evidence, probe, severity):
        hints.append({"kind": kind, "where": where,
                      "evidence": evidence,
                      "suggested_probe": probe,
                      "severity": severity,
                      "confidence": "passive-hint, activation "
                                    "diye verify lagbe"})

    for r in rows:
        st = r["stats"]
        if st.get("nonfinite_count"):
            add("nonfinite-weights", r["name"],
                f"{st['nonfinite_count']} ta NaN/Inf weight "
                f"({r['params']} er moddhe) -- stats oi tensor "
                f"e bishwasjoggo na, model corrupt/training "
                f"diverge hote pare",
                "age checkpoint/source verify; edit lagle zero "
                "op diye porishkar kore frozen exam",
                3)
        # choto 1D bias/norm e % noisy (192 te 2 ta = 1%),
        # tai boro tensor + jothesto count chara hint na
        if (st["outlier_frac_5mad"] or 0) > 0.01 \
                and r["params"] >= 1024 \
                and st["outlier_count_5mad"] >= 20:
            add("outlier-heavy", r["name"],
                f"outlier {st['outlier_frac_5mad']*100:.2f}% "
                f"(5-MAD), max|w|/std={st['max_abs_over_std']}, "
                f"kurtosis={st['kurtosis']}",
                "oi tensor ablation + outlier clip kore exam "
                "compare (backup copy te)",
                min(3, int(st["outlier_frac_5mad"] * 100)))
        svd = r.get("svd") or {}
        ratio = svd.get("effective_rank_ratio")
        if ratio is not None and ratio < 0.30 \
                and (svd.get("top1_energy_share") or 0) > 0.10 \
                and min(r["shape"]) >= 16:
            add("low-effective-rank", r["name"],
                f"effective rank {svd['effective_rank']} / "
                f"{min(r['shape'])} (ratio {ratio}), top1 energy "
                f"{svd['top1_energy_share']}",
                "top singular direction ablate kore probe NLL "
                "dekho; kom direction ei kaj chole kina",
                2)
        ch = r.get("channel_hints") or {}
        if ch.get("dead_rows") or ch.get("dead_cols"):
            add("dead-channel", r["name"],
                f"dead rows={ch['dead_rows']} cols="
                f"{ch['dead_cols']} near-dead rows="
                f"{ch['near_dead_rows']} cols={ch['near_dead_cols']}",
                "activation e oi channel er mean/max dekho; "
                "sotti chup thakle prune/edit candidate",
                2)
        npf = r.get("norm_profile") or {}
        if (npf.get("near_zero_frac") or 0) > 0.05 or \
                (npf.get("negative_frac") or 0) > 0.10:
            add("norm-anomaly", r["name"],
                f"near-zero {npf['near_zero_frac']}, negative "
                f"{npf['negative_frac']}, cv {npf['cv']}, "
                f"range [{npf['min']}, {npf['max']}]",
                "oi channel gulo activation e chapa kina dekho; "
                "norm scale 1.0 kore backup e exam compare",
                2)
        emb = r.get("embedding_profile") or {}
        if emb.get("rows_z_over_10"):
            top = emb["top_rows"][0]
            add("embedding-outlier-row", r["name"],
                f"{emb['rows_z_over_10']} row robust-z>10, top "
                f"index {top['index']} norm {top['norm']} "
                f"z={top['robust_z']} (median "
                f"{emb['row_norm_median']})",
                "tokenizer diye index->token ber kore oi token "
                "probe prompt e behaviour dekho",
                1)
    for role_name, c in cosines.items():
        if len(c["shape"]) < 2:
            continue  # 1D norm/bias positive vector, cosine
            # emnitei beshi -- redundant layer er proman na
        for adj in c["adjacent"]:
            if adj["cosine"] is not None and adj["cosine"] > 0.95:
                add("adjacent-layers-very-similar", role_name,
                    f"layer {adj['layers']} cosine "
                    f"{adj['cosine']}",
                    "ekta layer skip/ablate kore exam; redundant "
                    "hole edit er jayga hote pare", 1)
            # cosine ~0 mane orthogonal/alada direction (normal),
            # opposite bolte -0.2 er niche lagbe
            if adj["cosine"] is not None and adj["cosine"] < -0.2:
                add("adjacent-layers-opposite", role_name,
                    f"layer {adj['layers']} cosine "
                    f"{adj['cosine']}",
                    "direction ultano icchakrito kina probe diye "
                    "dekho; blend edit e sabdhan", 1)
    if layers and len(layers) >= 3:
        norms = {k: v["norm"] for k, v in layers.items()
                 if v.get("norm")}
        med = float(np.median(list(norms.values())))
        for name, nrm in norms.items():
            if med > 0 and (nrm / med < 0.8 or nrm / med > 1.25):
                add("layer-scale-imbalance", name,
                    f"layer norm {nrm} vs median {med:.3f} "
                    f"(ratio {nrm/med:.3f})",
                    "oi layer ablate/scale kore probe; sesh layer "
                    "choto howa normal o hote pare, behaviour "
                    "diye jachai", 1)
    hints.sort(key=lambda h: -h["severity"])
    return hints[:50]


def decode_meaning(path, svd_cap_elems=2_000_000,
                   svd_budget_elems=24_000_000,
                   stats_cap_bytes=128 << 20,
                   cosine_cache_params=16_000_000):
    """File -> structured meaning report. Read-only, hash verify."""
    before = WF.sha256(path)
    info = WF.parse(path)
    tensors_meta = info["tensors"]
    # cosine cache er jonno repeated canonical role age jano
    role_counts = {}
    for t in tensors_meta:
        if layer_index(t["name"]) is not None:
            cr = canonical_role(t["name"])
            role_counts[cr] = role_counts.get(cr, 0) + 1
    rows, skipped, cache = [], [], {}
    cache_used = 0
    svd_spent = 0
    for t in tensors_meta:
        if t["bytes"] > stats_cap_bytes:
            skipped.append({"name": t["name"], "dtype": t["dtype"],
                            "shape": t["shape"],
                            "reason": f"stats cap {stats_cap_bytes} "
                                      f"byte er boro, chunked "
                                      f"adapter lagbe"})
            continue
        try:
            arr = WF.read_tensor(path, info, t)
        except Exception as e:  # format adapter er sima, fake na
            skipped.append({"name": t["name"], "dtype": t["dtype"],
                            "shape": t["shape"],
                            "reason": f"decode hoy nai: {e}"})
            continue
        if arr is None:
            skipped.append({"name": t["name"], "dtype": t["dtype"],
                            "shape": t["shape"],
                            "reason": "quantized dtype decode "
                                      "supported na (dequant "
                                      "adapter lagbe)"})
            continue
        arr = np.asarray(arr, dtype=np.float32)
        _cap = svd_cap_elems
        if arr.ndim == 2 and arr.size <= svd_cap_elems:
            if svd_spent + arr.size > svd_budget_elems:
                _cap = 0
            else:
                svd_spent += int(arr.size)
        row = analyze_array(t["name"], arr, group=t.get("group"),
                            role=t.get("role"),
                            svd_cap_elems=_cap)
        row["dtype"] = t["dtype"]
        rows.append(row)
        cr = row["canonical_role"]
        if row["layer"] is not None and role_counts.get(cr, 0) >= 2 \
                and cache_used + arr.size <= cosine_cache_params:
            cache[t["name"]] = arr.astype(np.float64).reshape(-1)
            cache_used += int(arr.size)
    cosines = cosine_roles(rows, cache)
    groups, layers, roles = {}, {}, {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
        if r["layer"] is not None:
            layers.setdefault(f"layer{r['layer']}", []).append(r)
        roles.setdefault(r["canonical_role"], []).append(r)
    group_agg = {k: _aggregate(v) for k, v in sorted(groups.items())}
    layer_agg = {k: _aggregate(v) for k, v in
                 sorted(layers.items(), key=lambda kv: int(kv[0][5:]))}
    role_agg = {k: _aggregate(v) for k, v in sorted(roles.items())}
    hints = editor_hints(rows, cosines, layers=layer_agg)
    # internal pooled-sum field JSON e rakha jay na (boro+noise)
    for r in rows:
        for k in list(r["stats"]):
            if k.startswith("_"):
                del r["stats"][k]
    after = WF.sha256(path)
    assert after == before, "ORIGINAL BODLE GECHE (decode read-only)"
    meta = info.get("metadata", {})
    meta_small = {k: v for k, v in meta.items()
                  if not (isinstance(v, dict) and "array_len" in v)
                  and not (isinstance(v, list) and len(v) > 16)}
    return {
        "schema": "chromamind.weight-meaning/1",
        "checkpoint": path, "format": info["format"],
        "sha256": before, "original_unchanged": True,
        "bytes": os.path.getsize(path), "metadata": meta_small,
        "params_total": sum(t["params"] for t in tensors_meta),
        "params_decoded": sum(r["params"] for r in rows),
        "tensor_count": len(tensors_meta),
        "tensors_decoded": len(rows),
        "skipped": skipped,
        "method": {
            "svd_cap_elems": svd_cap_elems,
            "svd_budget_elems": svd_budget_elems,
            "svd_spent_elems": svd_spent,
            "stats_cap_bytes": stats_cap_bytes,
            "near_zero_threshold": NEAR_ZERO,
            "outlier_rule": "|x-median| > 5*1.4826*MAD",
            "dead_channel_rule": "row/col norm < 1% of median norm",
            "effective_rank": "exp(entropy of s^2/sum(s^2))",
        },
        "honesty": (
            "Weight distributed number; ekta weight e word/fact "
            "thake na. Meaning = role + activation + behaviour. "
            "Ei report passive pattern dey, semantic label dey na. "
            "Hint gulo probe/ablation diye verify na kore edit "
            "kora jabe na."),
        "groups": group_agg,
        "layers": layer_agg,
        "roles": role_agg,
        "tensors": rows,
        "same_role_cosine": cosines,
        "editor_hints": hints,
    }


def render_markdown(rep, max_tensor_rows=200):
    lines = []
    lines.append(f"# Weight Meaning Brief — "
                 f"{os.path.basename(rep['checkpoint'])}")
    lines.append("")
    lines.append(f"- Format: **{rep['format']}** (auto-discovered) · "
                 f"params **{rep['params_total']:,}** · decoded "
                 f"{rep['params_decoded']:,} · tensors "
                 f"{rep['tensors_decoded']}/{rep['tensor_count']}")
    lines.append(f"- sha256 `{rep['sha256'][:16]}…` · original "
                 f"unchanged: {rep['original_unchanged']}")
    if rep["metadata"]:
        lines.append(f"- Metadata: `{rep['metadata']}`")
    lines.append("")
    lines.append("> **Honesty:** " + rep["honesty"])
    lines.append("")
    lines.append("## Group / layer hisab")
    lines.append("")
    lines.append("| Group | Params | Std | Norm | Near-zero% | "
                 "Outlier% |")
    lines.append("|---|---|---|---|---|---|")
    for name, g in rep["groups"].items():
        lines.append(
            f"| {name} | {g['params']:,} | {g['std']} | {g['norm']} "
            f"| {(g['near_zero_frac'] or 0)*100:.2f} "
            f"| {(g['outlier_frac_5mad'] or 0)*100:.3f} |")
    if rep["layers"]:
        lines.append("")
        lines.append("| Layer | Params | Std | Norm | Near-zero% | "
                     "Outlier% |")
        lines.append("|---|---|---|---|---|---|")
        for name, g in rep["layers"].items():
            lines.append(
                f"| {name} | {g['params']:,} | {g['std']} | "
                f"{g['norm']} | {(g['near_zero_frac'] or 0)*100:.2f} "
                f"| {(g['outlier_frac_5mad'] or 0)*100:.3f} |")
    lines.append("")
    lines.append("## Editor hints (evidence shoho, probe chara edit na)")
    lines.append("")
    if not rep["editor_hints"]:
        lines.append("- Kono boro passive anomaly nai. Mane ei na "
                     "je model bhalo -- behaviour probe lagbei.")
    for h in rep["editor_hints"][:25]:
        lines.append(f"- **[{h['kind']}]** `{h['where']}` — "
                     f"{h['evidence']}. Probe: {h['suggested_probe']}")
    if rep["same_role_cosine"]:
        lines.append("")
        lines.append("## Same-role layer cosine")
        lines.append("")
        lines.append("| Role | Layers | Mean | Min | Max | Adjacent |")
        lines.append("|---|---|---|---|---|---|")
        for role_name, c in rep["same_role_cosine"].items():
            adj = ", ".join(f"{a['layers'][0]}-{a['layers'][1]}:"
                            f"{a['cosine']}" for a in c["adjacent"])
            lines.append(f"| `{role_name}` | {c['layers']} | "
                         f"{c['cosine_mean']} | {c['cosine_min']} | "
                         f"{c['cosine_max']} | {adj} |")
    lines.append("")
    lines.append("## Tensor decode (boro theke choto)")
    lines.append("")
    lines.append("| Tensor | Shape | Std | Near-zero% | Outlier% | "
                 "Eff.rank | Dead r/c |")
    lines.append("|---|---|---|---|---|---|---|")
    rows = sorted(rep["tensors"], key=lambda r: -r["params"])
    for r in rows[:max_tensor_rows]:
        st, svd = r["stats"], r.get("svd") or {}
        ch = r.get("channel_hints") or {}
        er = svd.get("effective_rank", "skip")
        lines.append(
            f"| `{r['name']}` | {r['shape']} | {st['std']} "
            f"| {(st['near_zero_frac'] or 0)*100:.2f} "
            f"| {(st['outlier_frac_5mad'] or 0)*100:.3f} | {er} "
            f"| {ch.get('dead_rows', '-')}/{ch.get('dead_cols', '-')} |")
    if len(rows) > max_tensor_rows:
        lines.append(f"\n… aro {len(rows)-max_tensor_rows} tensor "
                     f"JSON e ache.")
    for r in rows:
        emb = r.get("embedding_profile")
        if emb:
            lines.append("")
            lines.append(f"## Embedding profile — `{r['name']}`")
            lines.append(f"- Rows {emb['rows']} x dim {emb['dim']} · "
                         f"row-norm median {emb['row_norm_median']} · "
                         f"max {emb['row_norm_max']} · z>10 row "
                         f"{emb['rows_z_over_10']} · dead "
                         f"{emb['dead_rows']}")
            lines.append("- Top rows (index, norm, z): " + ", ".join(
                f"{t['index']} ({t['norm']}, {t['robust_z']})"
                for t in emb["top_rows"][:5]))
            lines.append(f"- {emb['note']}")
        npf = r.get("norm_profile")
        if npf:
            lines.append(f"- Norm `{r['name']}`: range "
                         f"[{npf['min']}, {npf['max']}] mean "
                         f"{npf['mean']} cv {npf['cv']} near-zero "
                         f"{npf['near_zero_frac']} negative "
                         f"{npf['negative_frac']}")
    if rep["skipped"]:
        lines.append("")
        lines.append("## Skipped (fake number deya hoy nai)")
        lines.append("")
        for s in rep["skipped"]:
            lines.append(f"- `{s['name']}` {s['dtype']} {s['shape']} "
                         f"— {s['reason']}")
    lines.append("")
    lines.append("Next: hint -> runtime probe/ablation -> backup "
                 "copy te edit recipe -> frozen exam. Passive "
                 "decode ekai edit er permission na.")
    return "\n".join(lines) + "\n"

# ---------------- single value explain (-0.041 mane ki?) ----------------

def _role_kind(name, group, role):
    n = name.lower()
    if _is_embedding(name, group):
        return "embedding"
    if _is_norm(name, role):
        return "norm"
    if "headb" in n or n.endswith("lm_head.bias"):
        return "head_bias"
    if n.endswith("b") or "bias" in n:
        return "bias"
    if any(k in n for k in ("gate", "upw", "up_proj", "c_fc", "fc1")):
        return "mlp_in"
    if any(k in n for k in ("downw", "down_proj", "fc2")):
        return "mlp_down"
    if any(k in n for k in ("qkvw", "q_proj", "k_proj", "v_proj",
                            "c_attn", "wq", "wk", "wv")):
        return "attn_qkv"
    if any(k in n for k in ("projw", "o_proj", "c_proj", "wo")):
        return "attn_out"
    return "other"


_SIGN_MEANING = {
    "embedding":
        "row = ekta token er vector er ekta dimension. Positive "
        "mane oi token oi dimension e + dike, negative mane - dike. "
        "Eka dimension er naam nai; puro row mile token er mane, "
        "ar tied head hole logit eo eki row kaj kore.",
    "attn_qkv":
        "input feature theke Q/K/V channel e push/pull. Positive: "
        "input barle oi Q/K/V channel bare; negative: input barle "
        "channel kome (ultay). QK dot product e sign mile attention "
        "score bare/kome, V te sign value er direction thik kore.",
    "attn_out":
        "attention head er output feature theke residual dimension "
        "e push/pull. Positive: head feature barle residual "
        "dimension bare; negative: ulta dike tane.",
    "mlp_in":
        "residual feature theke MLP feature (gate/up) e push/pull. "
        "Gate e sign thik kore feature khulbe naki bondho thakbe "
        "(SwiGLU silu(gate)*up); up e sign feature er direction.",
    "mlp_down":
        "MLP feature theke residual dimension e push/pull -- "
        "knowledge lekhar jayga. Positive: feature active hole "
        "residual dimension bare; negative: kome. Feature active "
        "na hole weight jotoi boro hok, contribution 0.",
    "norm":
        "eta push/pull weight na, scale. 1 = jemon ache temon, "
        "0.5 = ordhek chapa, 2 = double jore, 0 = channel bondho, "
        "negative = sign ultay diye scale (aswabhabik, jachai lagbe).",
    "head_bias":
        "token er prior: input jai hok, logit e sorasori jog hoy. "
        "Positive mane oi token emnitei beshi ashte chay, negative "
        "boro mane token chapa (model khub dorkar na hole bolbe na).",
    "bias":
        "channel er baseline: input 0 holeo output e jog hoy. "
        "Positive channel ke kholar dike, negative bondho/chapa "
        "dike thele rakhe.",
    "other":
        "positive mane input barle output bare, negative mane "
        "input barle output kome -- kintu kon input/output seta "
        "tensor er position (row/col) na janle bola jay na.",
}


def explain_value_in_array(name, arr, value, group=None, role=None,
                           fmt=None):
    """Ekta number er mane: sign, distribution e jayga, contribution.

    -0.041 / 0.560 type proshner direct answer. Number eka kichu
    na: tensor, position, activation chara mane ordhek.
    """
    if group is None or role is None:
        g, r = WF.infer_group_role(name)
        group = group or g
        role = role or r
    arr = np.asarray(arr, dtype=np.float64)
    flat = arr.reshape(-1)
    if not flat.size:
        raise ValueError(
            f"{name} khali tensor (0 element), distribution "
            f"nai -- explain refuse")
    v = float(value)
    if not np.isfinite(v):
        raise ValueError(
            f"value {value} finite na: inf/nan weight er "
            f"mane nai, explain refuse")
    mean, std = float(flat.mean()), float(flat.std())
    med = float(np.median(flat))
    mad = float(np.median(np.abs(flat - med)))
    scale = 1.4826 * mad
    kind = _role_kind(name, group, role)
    # distribution e jayga
    pct = float((flat <= v).mean() * 100)
    abs_pct = float((np.abs(flat) <= abs(v)).mean() * 100)
    frac_abs_gt = float((np.abs(flat) > abs(v)).mean() * 100)
    z = (v - mean) / std if std > 0 else None
    robust_z = (v - med) / scale if scale > 0 else None
    if abs(v) < NEAR_ZERO:
        size_class = "near-zero: pray bondho, contribution pray 0"
    elif robust_z is not None and abs(robust_z) <= 1:
        size_class = "normal: tensor er sadharon number der moddhe"
    elif robust_z is not None and abs(robust_z) <= 3:
        size_class = "boro/choto dike, kintu aswabhabik na"
    elif robust_z is not None and abs(robust_z) <= 5:
        size_class = "outlier dike: tensor er sadharon range er baire (boro ba choto dike)"
    else:
        size_class = "extreme outlier: ei tensor e emon number " \
                     "pray nai bollei chole (range er onek baire)"
    # row/col mane: convention format onujayi ulta hote pare
    if fmt == "ccai":
        position = ("CCAI layout: gatew/upw/qkvw/projw [in, out] "
                    "(row=input feature, col=output channel), "
                    "downw [mlp_feature, residual_dim], tokEmb "
                    "[token, dim]. Exact row/col jana thakle: "
                    "oi input feature -> oi output feature er "
                    "connection er jor+direction ei number.")
    else:
        position = ("Row/col mane runtime convention er upor: HF "
                    "Linear weight sadharonoto [out, in] (row=output, "
                    "col=input), ChromaMind CCAI [in, out]. Format/"
                    "runtime na janle row/col ulta pora hobe -- "
                    "age convention confirm, tarpor position er mane.")
    return {
        "tensor": name, "value": v, "shape": list(arr.shape),
        "group": group, "role": role, "role_kind": kind,
        "layer": layer_index(name),
        "sign": ("positive scale" if kind == "norm" and v > 0 else
                 "negative scale (sign ultay)" if kind == "norm"
                 and v < 0 else
                 "positive (push)" if v > 0 else
                 "negative (pull/ulta)" if v < 0
                 else "zero (bondho)"),
        "sign_meaning": _SIGN_MEANING[kind],
        "distribution": {
            "tensor_mean": _r(mean), "tensor_std": _r(std),
            "tensor_median": _r(med), "tensor_mad": _r(mad),
            "tensor_min": _r(flat.min(), 4),
            "tensor_max": _r(flat.max(), 4),
            "nonfinite_count": int((~np.isfinite(flat)).sum()),
            "percentile_of_value": _r(pct, 3),
            "abs_percentile": _r(abs_pct, 3),
            "pct_weights_abs_bigger": _r(frac_abs_gt, 4),
            "count_abs_bigger": int((np.abs(flat) > abs(v)).sum()),
            "z_score": _r(z, 3), "robust_z_mad": _r(robust_z, 3),
            "value_over_std": _r(abs(v) / std, 3) if std > 0 else None,
            "size_class": size_class,
        },
        "contribution_w_times_activation": {
            "formula": "contribution = w * activation(input feature)",
            "examples": {f"a={a}": _r(v * a, 4)
                         for a in (-2, -1, -0.5, 0.5, 1, 2)},
            "note": "activation 0 hole contribution 0, weight "
                    "boro holeo. Activation boro hole choto weight "
                    "o boro kaj kore. Tai w eka diye gurutto na: "
                    "w * typical activation + output e kar upor "
                    "pore, setai asol.",
        },
        "position_meaning": position,
        "honesty": "Ei number eka kono word/fact na. Mane = sign "
                   "(direction) + magnitude (distribution er tulonay "
                   "jor) + position (kon feature -> kon feature) + "
                   "activation (kokhon jole). Charta chara answer "
                   "ordhek.",
    }


def explain_value(path, tensor_name, value):
    """File theke tensor pore ekta value explain. Read-only."""
    before = WF.sha256(path)
    info = WF.parse(path)
    by_name = {t["name"]: t for t in info["tensors"]}
    if tensor_name not in by_name:
        raise ValueError(
            f"tensor {tensor_name!r} nai; ache: "
            f"{sorted(by_name)[:10]}...")
    t = by_name[tensor_name]
    arr = WF.read_tensor(path, info, t)
    if arr is None:
        raise ValueError(f"{tensor_name} dtype {t['dtype']} decode "
                         f"hoy na, fake explain hobe na")
    out = explain_value_in_array(tensor_name, arr, value,
                                 group=t.get("group"),
                                 role=t.get("role"),
                                 fmt=info["format"])
    out["format"] = info["format"]
    out["dtype"] = t["dtype"]
    assert WF.sha256(path) == before, "ORIGINAL BODLE GECHE"
    out["original_unchanged"] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--svd-cap-elems", type=int, default=2_000_000)
    ap.add_argument("--svd-budget-elems", type=int, default=24_000_000)
    ap.add_argument("--stats-cap-bytes", type=int,
                    default=128 << 20)
    ap.add_argument("--explain", action="append", default=[],
                    metavar="TENSOR=VALUE",
                    help="ekta number er mane, jemon "
                         "layers.0.gatew=-0.041 (repeatable)")
    args = ap.parse_args()
    WF.guard_report_paths([args.json, args.md], [args.ckpt])
    try:
        os.nice(10)  # training line age, ei kaj halka
    except OSError:
        pass
    explanations = []
    for spec in args.explain:
        tname, _, val = spec.rpartition("=")
        explanations.append(explain_value(args.ckpt, tname,
                                          float(val)))
        e = explanations[-1]
        d = e["distribution"]
        print(f"explain {tname}={val}: {e['sign']}, percentile "
              f"{d['percentile_of_value']}, |w| boro ache "
              f"{d['pct_weights_abs_bigger']}%, robust-z "
              f"{d['robust_z_mad']} -> {d['size_class']}")
    if explanations and not args.json and not args.md:
        print(json.dumps(WF.json_safe(explanations), indent=1,
                           ensure_ascii=False, allow_nan=False))
        return
    rep = decode_meaning(args.ckpt,
                         svd_cap_elems=args.svd_cap_elems,
                         svd_budget_elems=args.svd_budget_elems,
                         stats_cap_bytes=args.stats_cap_bytes)
    if explanations:
        rep["value_explanations"] = explanations
    print(f"format {rep['format']} params {rep['params_total']:,} "
          f"decoded {rep['params_decoded']:,} tensors "
          f"{rep['tensors_decoded']}/{rep['tensor_count']} "
          f"skipped {len(rep['skipped'])} "
          f"hints {len(rep['editor_hints'])} "
          f"original_unchanged {rep['original_unchanged']}")
    for h in rep["editor_hints"][:10]:
        print(f"hint [{h['kind']}] {h['where']}: {h['evidence']}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(WF.json_safe(rep), f, indent=1,
                          ensure_ascii=False, allow_nan=False)
        print("json", args.json)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write(render_markdown(rep))
        print("md", args.md)


if __name__ == "__main__":
    main()
