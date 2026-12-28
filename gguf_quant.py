#!/usr/bin/env python3
"""GGUF quantized block dequantize/requantize (ggml layout).

Block layout + dequant formula workspace llama.cpp
ggml/src/ggml-common.h (struct) ar ggml/src/ggml-quants.c
(dequantize_row_*) theke neya, 2026-12-28. IQ grid table
gguf_quant_tables.py te (ggml authors, MIT).

Decode exact (block er number hubohu float e): legacy
Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, K Q2_K/Q3_K/Q4_K/Q5_K/
Q6_K/Q8_K, IQ4_NL/IQ4_XS, IQ grid IQ2_XXS/IQ2_XS/IQ2_S/
IQ3_XXS/IQ3_S/IQ1_S/IQ1_M, ternary TQ1_0/TQ2_0/PTQ1_0
(2026-12-28 fix: workspace llama.cpp ggml-common.h +
ggml-quants.c dequantize_row_tq* theke exact).

Edit/requant LOSSY sob type ei (scale/min notun kore hisab):
legacy/K/IQ4 weighted scale search (ggml make_qx/make_qp
dhach: w=sqrt(sigma2+x^2), scale factor search + weighted
least-squares refit), IQ grid nearest-grid search (sign
pattern + grid entry + sub-scale multiplier + global scale
multi-start LS refit), TQ trit threshold/scale search.
Requant error edit result e max/mean/rmse diye report hoy
(weight_formats.edit_universal), fake exact claim na.
Unknown type decode/edit refuse (guess na).
"""
import numpy as np

try:
    from gguf_quant_tables import (IQ1S_GRID, IQ2S_GRID,
                                   IQ2XS_GRID, IQ2XXS_GRID,
                                   IQ3S_GRID, IQ3XXS_GRID,
                                   KSIGNS_IQ2XS)
except ImportError:  # package hishebe import hole
    from .gguf_quant_tables import (IQ1S_GRID, IQ2S_GRID,
                                    IQ2XS_GRID, IQ2XXS_GRID,
                                    IQ3S_GRID, IQ3XXS_GRID,
                                    KSIGNS_IQ2XS)

# dtype -> (block_elems, block_bytes)
BLOCKS = {
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22),
    "Q5_1": (32, 24), "Q8_0": (32, 34), "Q8_1": (32, 36),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
    "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74),
    "IQ3_XXS": (256, 98), "IQ1_S": (256, 50),
    "IQ4_NL": (32, 18), "IQ3_S": (256, 110),
    "IQ2_S": (256, 82), "IQ4_XS": (256, 136),
    "IQ1_M": (256, 56),
    "TQ1_0": (256, 54), "TQ2_0": (256, 66),
    "PTQ1_0": (128, 28),
}
DECODE_ONLY = set()  # 2026-12-28: IQ grid + TQ edit o chole
EDITABLE_QUANT = set(BLOCKS) - DECODE_ONLY
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10,
     1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
KSIGNS = np.frombuffer(KSIGNS_IQ2XS, dtype=np.uint8)
IQ1S_DELTA = 0.125


def _grid(raw, entry_bytes, signed=False):
    g = np.frombuffer(raw, dtype=np.uint8).reshape(-1, entry_bytes)
    return g.view(np.int8) if signed else g


GRID_IQ2XXS = _grid(IQ2XXS_GRID, 8)
GRID_IQ2XS = _grid(IQ2XS_GRID, 8)
GRID_IQ2S = _grid(IQ2S_GRID, 8)
GRID_IQ3XXS = _grid(IQ3XXS_GRID, 4)
GRID_IQ3S = _grid(IQ3S_GRID, 4)
GRID_IQ1S = _grid(IQ1S_GRID, 8, signed=True)


def _f16(blocks, off):
    return blocks[:, off:off + 2].copy().view("<f2") \
        .astype(np.float32).reshape(-1)


def _put_f16(out, off, vals):
    out[:, off:off + 2] = np.asarray(vals, dtype=np.float32) \
        .astype("<f2").view(np.uint8).reshape(-1, 2)


def _signs(sign_bytes):
    """(...,) sign byte -> (...,8) +-1, kmask bit j."""
    bits = (sign_bytes[..., None] >> np.arange(8)) & 1
    return np.where(bits == 1, -1.0, 1.0).astype(np.float32)


# ---------------- weighted scale search ----------------
# ggml make_qx_quants/make_qp_quants dhach (ggml-quants.c):
# weight w = sqrt(sigma2 + x^2) (boro |x| beshi gurutto),
# scale factor ghure ghure try, prottek candidate e weighted
# least-squares scale refit, weighted MSE diye best bachai.
# Baseline min/max candidate o search e thake, tai weighted
# objective e age theke kharap hobe na.

def _weights(x):
    sigma2 = (x.astype(np.float64) ** 2).mean(axis=-1,
                                               keepdims=True)
    return np.sqrt(sigma2 + x.astype(np.float64) ** 2) + 1e-12


def _opt_symmetric(x, qmin, qmax):
    """x (...,n) -> d (...,), q (...,n) int, value=d*q.
    d>0. Weighted scale search + LS refit."""
    x = x.astype(np.float64)
    d0 = np.maximum(x.max(axis=-1) / max(qmax, 1),
                    -x.min(axis=-1) / max(-qmin, 1))
    d0 = np.where(d0 > 0, d0, 1.0)
    w = _weights(x)
    best_d, best_q, best_err = None, None, None
    # ggml is=-9..9: iscale=(nmax+0.1*is)/max dhach er factor
    nmax = max(qmax, -qmin)
    for is_ in range(-9, 10):
        f = nmax / (nmax + 0.1 * is_) if nmax + 0.1 * is_ > 0 \
            else 1.0
        dc = d0 * f
        q = np.round(x / dc[..., None]).clip(qmin, qmax)
        # weighted LS refit d, ar plain dc duitai candidate
        denom = (w * q * q).sum(axis=-1)
        d_ls = np.where(denom > 0,
                        (w * x * q).sum(axis=-1)
                        / np.where(denom == 0, 1, denom), dc)
        for d_cand in (dc, np.maximum(d_ls, 1e-12)):
            err = (w * (x - d_cand[..., None] * q) ** 2) \
                .sum(axis=-1)
            if best_err is None:
                best_d, best_q, best_err = d_cand, q, err
            else:
                better = err < best_err
                best_d = np.where(better, d_cand, best_d)
                best_q = np.where(better[..., None], q, best_q)
                best_err = np.where(better, err, best_err)
    return best_d.astype(np.float32), best_q.astype(np.int32)


def _opt_affine(x, nmax, offset_le_zero=False):
    """x (...,n) -> d, offset, q 0..nmax, value=d*q+offset.
    Range shrink factor search + weighted LS (d,offset) refit.
    offset_le_zero hole offset=-min<=0 (K type er ml)."""
    x = x.astype(np.float64)
    lo = np.minimum(x.min(axis=-1), 0.0) \
        if offset_le_zero else x.min(axis=-1)
    hi = x.max(axis=-1)
    d0 = np.where(hi > lo, (hi - lo) / nmax, 1.0)
    off0 = lo
    w = _weights(x)
    best = None
    for f in (1.0, 0.97, 0.94, 0.90, 0.85, 0.80, 0.75, 0.70):
        # range center dhore shrink: outlier clip kore baki
        # ghono jaygay resolution bare
        center = (lo + hi) / 2
        dc = d0 * f
        offc = center + (off0 - center) * f \
            if not offset_le_zero else off0 * f
        if offset_le_zero:
            offc = np.minimum(offc, 0.0)
        q = np.round((x - offc[..., None]) / dc[..., None]) \
            .clip(0, nmax)
        # weighted LS: x ~ d*q + offset
        sw = w.sum(axis=-1)
        sq = (w * q).sum(axis=-1)
        sqq = (w * q * q).sum(axis=-1)
        sx = (w * x).sum(axis=-1)
        sqx = (w * q * x).sum(axis=-1)
        det = sw * sqq - sq * sq
        d_ls = np.where(det > 0, (sw * sqx - sq * sx)
                        / np.where(det == 0, 1, det), dc)
        off_ls = np.where(det > 0, (sx - d_ls * sq) / sw, offc)
        for d_cand, off_cand in ((dc, offc), (d_ls, off_ls)):
            d_cand = np.maximum(d_cand, 1e-12)
            if offset_le_zero:
                off_cand = np.minimum(off_cand, 0.0)
            err = (w * (x - d_cand[..., None] * q
                        - off_cand[..., None]) ** 2).sum(axis=-1)
            if best is None:
                best = (d_cand, off_cand, q, err)
            else:
                better = err < best[3]
                best = (np.where(better, d_cand, best[0]),
                        np.where(better, off_cand, best[1]),
                        np.where(better[..., None], q, best[2]),
                        np.where(better, err, best[3]))
    d, off, q, _ = best
    return d.astype(np.float32), off.astype(np.float32), \
        q.astype(np.int32)


def _quantize_positive(vals, nmax, weights):
    """vals (nb,nsub) >=0 -> d_block (nb,), code (nb,nsub)
    0..nmax, value=d_block*code. make_qp dhach search+LS."""
    v = np.maximum(vals.astype(np.float64), 0.0)
    w = np.maximum(weights.astype(np.float64), 1e-12)
    vmax = v.max(axis=-1)
    d0 = np.where(vmax > 0, vmax / nmax, 1.0)
    best = None
    for is_ in range(-4, 5):
        f = nmax / (nmax + 0.1 * is_) if nmax + 0.1 * is_ > 0 \
            else 1.0
        dc = d0 * f
        code = np.round(v / dc[..., None]).clip(0, nmax)
        denom = (w * code * code).sum(axis=-1)
        d_ls = np.where(denom > 0,
                        (w * v * code).sum(axis=-1)
                        / np.where(denom == 0, 1, denom), dc)
        for d_cand in (dc, np.maximum(d_ls, 1e-12)):
            err = (w * (v - d_cand[..., None] * code) ** 2) \
                .sum(axis=-1)
            if best is None:
                best = (d_cand, code, err)
            else:
                better = err < best[2]
                best = (np.where(better, d_cand, best[0]),
                        np.where(better[..., None], code, best[1]),
                        np.where(better, err, best[2]))
    d, code, _ = best
    d = np.where(vmax > 0, d, 0.0)
    return d.astype(np.float32), code.astype(np.int32)


# ---------------- decode ----------------

def _dec_legacy(b, dtype):
    nb = b.shape[0]
    d = _f16(b, 0)[:, None]
    if dtype in ("Q4_0", "Q4_1", "IQ4_NL"):
        qs = b[:, 2 if dtype != "Q4_1" else 4:]
        lo, hi = qs & 0xF, qs >> 4
        if dtype == "IQ4_NL":
            vals = np.concatenate(
                [KVALUES_IQ4NL[lo], KVALUES_IQ4NL[hi]], axis=1)
            return vals * d
        q = np.concatenate([lo, hi], axis=1).astype(np.float32)
        if dtype == "Q4_0":
            return (q - 8) * d
        return q * d + _f16(b, 2)[:, None]
    if dtype in ("Q5_0", "Q5_1"):
        off = 2 if dtype == "Q5_0" else 4
        qh = b[:, off:off + 4].copy().view("<u4").reshape(-1)
        qs = b[:, off + 4:]
        j = np.arange(16)
        xh0 = ((qh[:, None] >> j) & 1) << 4
        xh1 = ((qh[:, None] >> (j + 16)) & 1) << 4
        q = np.concatenate([(qs & 0xF) | xh0,
                            (qs >> 4) | xh1], axis=1) \
            .astype(np.float32)
        if dtype == "Q5_0":
            return (q - 16) * d
        return q * d + _f16(b, 2)[:, None]
    if dtype in ("Q8_0", "Q8_1"):
        off = 2 if dtype == "Q8_0" else 4
        qs = b[:, off:off + 32].view(np.int8).astype(np.float32)
        return qs * d
    raise ValueError(dtype)


def _scale_min_k4(scales):
    """scales (nb,12) -> (nb,8) scale, (nb,8) min (6-bit)."""
    nb = scales.shape[0]
    sc = np.empty((nb, 8), dtype=np.int32)
    mn = np.empty((nb, 8), dtype=np.int32)
    for j in range(8):
        if j < 4:
            sc[:, j] = scales[:, j] & 63
            mn[:, j] = scales[:, j + 4] & 63
        else:
            sc[:, j] = (scales[:, j + 4] & 0xF) | \
                ((scales[:, j - 4] >> 6) << 4)
            mn[:, j] = (scales[:, j + 4] >> 4) | \
                ((scales[:, j] >> 6) << 4)
    return sc, mn


def _pack_scale_min_k4(sc, mn):
    """sc/mn (nb,8) 0..63 -> scales (nb,12)."""
    out = np.zeros((sc.shape[0], 12), dtype=np.uint8)
    for j in range(8):
        if j < 4:
            out[:, j] |= (sc[:, j] & 63).astype(np.uint8)
            out[:, j + 4] |= (mn[:, j] & 63).astype(np.uint8)
        else:
            out[:, j + 4] |= (sc[:, j] & 0xF).astype(np.uint8)
            out[:, j - 4] |= ((sc[:, j] >> 4) << 6).astype(np.uint8)
            out[:, j + 4] |= ((mn[:, j] & 0xF) << 4).astype(np.uint8)
            out[:, j] |= ((mn[:, j] >> 4) << 6).astype(np.uint8)
    return out


def _dec_q2k(b):
    scales, qs = b[:, :16], b[:, 16:80]
    d, dmin = _f16(b, 80), _f16(b, 82)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    is_ = 0
    for n in (0, 128):
        q = qs[:, n // 4:n // 4 + 32]
        for j in range(4):
            for half in (0, 16):
                sc = scales[:, is_]
                dl = d * (sc & 0xF)
                ml = dmin * (sc >> 4)
                vals = ((q[:, half:half + 16] >> (2 * j)) & 3) \
                    .astype(np.float32)
                pos = n + j * 32 + half
                out[:, pos:pos + 16] = dl[:, None] * vals \
                    - ml[:, None]
                is_ += 1
    return out


def _q3k_scales(raw12):
    """12 byte packed -> 16 ta 6-bit scale (ggml aux trick)."""
    aux = raw12.copy().view("<u4").reshape(-1, 3).astype(np.uint64)
    km1, km2 = 0x03030303, 0x0F0F0F0F
    tmp = aux[:, 2].copy()
    out = np.empty((raw12.shape[0], 4), dtype=np.uint64)
    out[:, 2] = ((aux[:, 0] >> 4) & km2) | (((tmp >> 4) & km1) << 4)
    out[:, 3] = ((aux[:, 1] >> 4) & km2) | (((tmp >> 6) & km1) << 4)
    out[:, 0] = (aux[:, 0] & km2) | ((tmp & km1) << 4)
    out[:, 1] = (aux[:, 1] & km2) | (((tmp >> 2) & km1) << 4)
    return out.astype("<u4").view(np.uint8).reshape(-1, 16) \
        .astype(np.int32)


def _pack_q3k_scales(s):
    """s (nb,16) 0..63 -> 12 byte (inverse aux trick)."""
    nb = s.shape[0]
    raw = np.empty((nb, 12), dtype=np.uint8)
    for i in range(4):
        raw[:, i] = (s[:, i] & 0xF) | ((s[:, i + 8] & 0xF) << 4)
        raw[:, i + 4] = (s[:, i + 4] & 0xF) | \
            ((s[:, i + 12] & 0xF) << 4)
        raw[:, i + 8] = ((s[:, i] >> 4) & 3) | \
            (((s[:, i + 4] >> 4) & 3) << 2) | \
            (((s[:, i + 8] >> 4) & 3) << 4) | \
            (((s[:, i + 12] >> 4) & 3) << 6)
    return raw


def _dec_q3k(b):
    hm, qs = b[:, :32], b[:, 32:96]
    scales = _q3k_scales(b[:, 96:108])
    d = _f16(b, 108)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    is_ = 0
    for ni, n in enumerate((0, 128)):
        q = qs[:, n // 4:n // 4 + 32]
        for j in range(4):
            m = 1 << (j + 4 * ni)
            for half in (0, 16):
                dl = d * (scales[:, is_] - 32)
                low = ((q[:, half:half + 16] >> (2 * j)) & 3) \
                    .astype(np.int32)
                sub = np.where((hm[:, half:half + 16] & m) != 0,
                               0, 4)
                pos = n + j * 32 + half
                out[:, pos:pos + 16] = dl[:, None] * (low - sub)
                is_ += 1
    return out


def _dec_q4k_q5k(b, dtype):
    d, dmin = _f16(b, 0), _f16(b, 2)
    sc, mn = _scale_min_k4(b[:, 4:16])
    if dtype == "Q4_K":
        qs = b[:, 16:144]
        qh = None
    else:
        qh, qs = b[:, 16:48], b[:, 48:176]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for chunk in range(4):
        q = qs[:, chunk * 32:(chunk + 1) * 32]
        for half in (0, 1):
            sub = chunk * 2 + half
            nib = (q & 0xF) if half == 0 else (q >> 4)
            vals = nib.astype(np.float32)
            if qh is not None:
                bit = 1 << (2 * chunk + half)
                vals = vals + np.where((qh & bit) != 0, 16, 0)
            pos = chunk * 64 + half * 32
            out[:, pos:pos + 32] = (d * sc[:, sub])[:, None] \
                * vals - (dmin * mn[:, sub])[:, None]
    return out


def _dec_q6k(b):
    ql, qh = b[:, :128], b[:, 128:192]
    sc = b[:, 192:208].view(np.int8).astype(np.float32)
    d = _f16(b, 208)
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for ni, n in enumerate((0, 128)):
        qln = ql[:, ni * 64:(ni + 1) * 64]
        qhn = qh[:, ni * 32:(ni + 1) * 32]
        scn = sc[:, ni * 8:(ni + 1) * 8]
        is_ = np.arange(32) // 16
        qln = qln.astype(np.int32)
        qhn = qhn.astype(np.int32)
        parts = [
            ((qln[:, :32] & 0xF) | ((qhn & 3) << 4)) - 32,
            ((qln[:, 32:] & 0xF) | (((qhn >> 2) & 3) << 4)) - 32,
            ((qln[:, :32] >> 4) | (((qhn >> 4) & 3) << 4)) - 32,
            ((qln[:, 32:] >> 4) | (((qhn >> 6) & 3) << 4)) - 32,
        ]
        for pi, q in enumerate(parts):
            out[:, n + pi * 32:n + (pi + 1) * 32] = \
                d[:, None] * scn[:, is_ + 2 * pi] \
                * q.astype(np.float32)
    return out


def _dec_iq4xs(b):
    d = _f16(b, 0)
    scales_h = b[:, 2:4].copy().view("<u2").reshape(-1) \
        .astype(np.int32)
    scales_l, qs = b[:, 4:8], b[:, 8:136]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for ib in range(8):
        ls = ((scales_l[:, ib // 2] >> (4 * (ib % 2))) & 0xF) | \
            (((scales_h >> (2 * ib)) & 3) << 4)
        dl = d * (ls - 32)
        q = qs[:, ib * 16:(ib + 1) * 16]
        out[:, ib * 32:ib * 32 + 16] = dl[:, None] \
            * KVALUES_IQ4NL[q & 0xF]
        out[:, ib * 32 + 16:(ib + 1) * 32] = dl[:, None] \
            * KVALUES_IQ4NL[q >> 4]
    return out


def _dec_iq_grid(b, dtype):
    nb = b.shape[0]
    out = np.empty((nb, 256), dtype=np.float32)
    if dtype == "IQ1_M":
        sc = b[:, 48:56].copy().view("<u2").reshape(nb, 4) \
            .astype(np.int32)
        scale_u16 = ((sc[:, 0] >> 12) | ((sc[:, 1] >> 8) & 0xF0)
                     | ((sc[:, 2] >> 4) & 0xF00)
                     | (sc[:, 3] & 0xF000)).astype("<u2")
        d = scale_u16.view("<f2").astype(np.float32)
    else:
        d = _f16(b, 0)
    for ib in range(8):  # 32-element sub-block
        y = out[:, ib * 32:(ib + 1) * 32].reshape(nb, 4, 8)
        if dtype == "IQ2_XXS":
            aux = b[:, 2 + ib * 8:2 + (ib + 1) * 8].copy() \
                .view("<u4").reshape(nb, 2)
            db = d * (0.5 + (aux[:, 1] >> 28)) * 0.25
            aux8 = aux[:, 0].astype("<u4").view(np.uint8) \
                .reshape(nb, 4)
            for l in range(4):
                signs = KSIGNS[(aux[:, 1] >> (7 * l)) & 127]
                y[:, l] = db[:, None] * GRID_IQ2XXS[aux8[:, l]] \
                    * _signs(signs)
        elif dtype == "IQ2_XS":
            qs = b[:, 2:66].copy().view("<u2").reshape(nb, 32)
            scales = b[:, 66:74]
            db = [d * (0.5 + (scales[:, ib] & 0xF)) * 0.25,
                  d * (0.5 + (scales[:, ib] >> 4)) * 0.25]
            for l in range(4):
                code = qs[:, ib * 4 + l].astype(np.int32)
                y[:, l] = db[l // 2][:, None] \
                    * GRID_IQ2XS[code & 511] \
                    * _signs(KSIGNS[code >> 9])
        elif dtype == "IQ2_S":
            qs, qh = b[:, 2:66], b[:, 66:74]
            signs_b, scales = qs[:, 32:], b[:, 74:82]
            db = [d * (0.5 + (scales[:, ib] & 0xF)) * 0.25,
                  d * (0.5 + (scales[:, ib] >> 4)) * 0.25]
            for l in range(4):
                idx = qs[:, ib * 4 + l].astype(np.int32) | \
                    ((qh[:, ib].astype(np.int32) << (8 - 2 * l))
                     & 0x300)
                y[:, l] = db[l // 2][:, None] * GRID_IQ2S[idx] \
                    * _signs(signs_b[:, ib * 4 + l])
        elif dtype == "IQ3_XXS":
            qs = b[:, 2:98]
            aux = qs[:, 64 + ib * 4:64 + (ib + 1) * 4].copy() \
                .view("<u4").reshape(-1)
            db = d * (0.5 + (aux >> 28)) * 0.5
            for l in range(4):
                signs = KSIGNS[(aux >> (7 * l)) & 127]
                g1 = GRID_IQ3XXS[qs[:, ib * 8 + 2 * l]]
                g2 = GRID_IQ3XXS[qs[:, ib * 8 + 2 * l + 1]]
                grid = np.concatenate([g1, g2], axis=1) \
                    .astype(np.float32)
                y[:, l] = db[:, None] * grid * _signs(signs)
        elif dtype == "IQ3_S":
            qs, qh = b[:, 2:66], b[:, 66:74]
            signs_b, scales = b[:, 74:106], b[:, 106:110]
            # ib jora jora: scale nibble proti 64 element
            nib = (scales[:, ib // 2] >> (4 * (ib % 2))) & 0xF
            db = d * (1 + 2 * nib)
            qhb = qh[:, ib]
            for l in range(4):
                i1 = qs[:, ib * 8 + 2 * l].astype(np.int32) | \
                    ((qhb.astype(np.int32) << (8 - 2 * l)) & 256)
                i2 = qs[:, ib * 8 + 2 * l + 1].astype(np.int32) | \
                    ((qhb.astype(np.int32) << (7 - 2 * l)) & 256)
                grid = np.concatenate(
                    [GRID_IQ3S[i1], GRID_IQ3S[i2]], axis=1) \
                    .astype(np.float32)
                y[:, l] = db[:, None] * grid \
                    * _signs(signs_b[:, ib * 4 + l])
        elif dtype == "IQ1_S":
            qs = b[:, 2:34]
            qh = b[:, 34:50].copy().view("<u2").reshape(nb, 8) \
                .astype(np.int32)
            dl = d * (2 * ((qh[:, ib] >> 12) & 7) + 1)
            delta = np.where(qh[:, ib] & 0x8000,
                             -IQ1S_DELTA, IQ1S_DELTA)
            for l in range(4):
                idx = qs[:, ib * 4 + l].astype(np.int32) | \
                    (((qh[:, ib] >> (3 * l)) & 7) << 8)
                y[:, l] = dl[:, None] * (
                    GRID_IQ1S[idx].astype(np.float32)
                    + delta[:, None])
        elif dtype == "IQ1_M":
            qs, qh = b[:, :32], b[:, 32:48]
            dl = [d * (2 * ((sc[:, ib // 2]
                             >> (6 * (ib % 2))) & 7) + 1),
                  d * (2 * ((sc[:, ib // 2]
                             >> (6 * (ib % 2) + 3)) & 7) + 1)]
            q0, q1 = qh[:, ib * 2], qh[:, ib * 2 + 1]
            idx = [qs[:, ib * 4].astype(np.int32)
                   | ((q0.astype(np.int32) << 8) & 0x700),
                   qs[:, ib * 4 + 1].astype(np.int32)
                   | ((q0.astype(np.int32) << 4) & 0x700),
                   qs[:, ib * 4 + 2].astype(np.int32)
                   | ((q1.astype(np.int32) << 8) & 0x700),
                   qs[:, ib * 4 + 3].astype(np.int32)
                   | ((q1.astype(np.int32) << 4) & 0x700)]
            delta = [np.where(q0 & 0x08, -IQ1S_DELTA, IQ1S_DELTA),
                     np.where(q0 & 0x80, -IQ1S_DELTA, IQ1S_DELTA),
                     np.where(q1 & 0x08, -IQ1S_DELTA, IQ1S_DELTA),
                     np.where(q1 & 0x80, -IQ1S_DELTA, IQ1S_DELTA)]
            for l in range(4):
                y[:, l] = dl[l // 2][:, None] * (
                    GRID_IQ1S[idx[l]].astype(np.float32)
                    + delta[l][:, None])
        out[:, ib * 32:(ib + 1) * 32] = y.reshape(nb, 32)
    return out


def _dec_ternary(b, dtype):
    """TQ1_0/TQ2_0/PTQ1_0 exact decode (ggml-quants.c
    dequantize_row_tq1_0/tq2_0/ptq1_0). Block: qs..., qh...,
    d f16 seshe. Trit -1/0/1, value=trit*d."""
    nb = b.shape[0]
    if dtype == "TQ2_0":
        d = _f16(b, 64)
        out = np.empty((nb, 256), dtype=np.float32)
        for j in range(0, 64, 32):
            for l in range(4):
                q = (b[:, j:j + 32] >> (2 * l)) & 3
                pos = (j // 32) * 128 + l * 32
                out[:, pos:pos + 32] = \
                    (q.astype(np.float32) - 1) * d[:, None]
        return out
    # TQ1_0: qs48 qh4 d@52, stages 32,16; PTQ1_0: qs24 qh2
    # d@26, stages 16,8 (32 stage qs24 e dhore na)
    if dtype == "TQ1_0":
        qs, qh, d = b[:, :48], b[:, 48:52], _f16(b, 52)
        stages, total = (32, 16), 256
    else:
        qs, qh, d = b[:, :24], b[:, 24:26], _f16(b, 26)
        stages, total = (16, 8), 128
    pow3 = np.array([1, 3, 9, 27, 81], dtype=np.int32)
    out = np.empty((nb, total), dtype=np.float32)
    pos, j = 0, 0
    for c in stages:
        while j + c <= qs.shape[1]:
            seg = qs[:, j:j + c].astype(np.int32)
            for n in range(5):
                q = (seg * pow3[n]) & 0xFF
                xi = (q * 3) >> 8
                out[:, pos:pos + c] = \
                    (xi.astype(np.float32) - 1) * d[:, None]
                pos += c
            j += c
    for n in range(4):
        q = (qh.astype(np.int32) * pow3[n]) & 0xFF
        xi = (q * 3) >> 8
        out[:, pos:pos + qh.shape[1]] = \
            (xi.astype(np.float32) - 1) * d[:, None]
        pos += qh.shape[1]
    return out


def gguf_quant_decode(raw, dtype, shape):
    """Raw block bytes -> float32 array, ba None (refuse)."""
    if dtype not in BLOCKS:
        return None
    elems, nbytes = BLOCKS[dtype]
    total = int(np.prod(shape)) if shape else 1
    if total % elems or len(raw) != total // elems * nbytes:
        return None
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, nbytes)
    if dtype in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
                 "Q8_1", "IQ4_NL"):
        out = _dec_legacy(b, dtype)
    elif dtype == "Q2_K":
        out = _dec_q2k(b)
    elif dtype == "Q3_K":
        out = _dec_q3k(b)
    elif dtype in ("Q4_K", "Q5_K"):
        out = _dec_q4k_q5k(b, dtype)
    elif dtype == "Q6_K":
        out = _dec_q6k(b)
    elif dtype == "Q8_K":
        d = b[:, :4].copy().view("<f4").reshape(-1, 1)
        out = d * b[:, 4:260].view(np.int8).astype(np.float32)
    elif dtype == "IQ4_XS":
        out = _dec_iq4xs(b)
    elif dtype in ("TQ1_0", "TQ2_0", "PTQ1_0"):
        out = _dec_ternary(b, dtype)
    else:
        out = _dec_iq_grid(b, dtype)
    return out.reshape(shape).astype(np.float32)


# ---------------- encode (lossy requant) ----------------

def _opt_kvalue(x):
    """x (...,n) -> d, idx, value=d*KVALUES[idx]. Scale
    factor search + weighted LS refit (IQ4_NL/XS)."""
    x = x.astype(np.float64)
    d0 = np.maximum(x.max(axis=-1) / 113.0,
                    -x.min(axis=-1) / 127.0)
    d0 = np.where(d0 > 0, d0, 1.0)
    w = _weights(x)
    best = None
    for f in (1.0, 0.97, 0.94, 0.90, 0.85, 0.80, 0.75, 0.70):
        dc = d0 * f
        idx = _nearest_kvalue(x / dc[..., None])
        kv = KVALUES_IQ4NL[idx].astype(np.float64)
        denom = (w * kv * kv).sum(axis=-1)
        d_ls = np.where(denom > 0,
                        (w * x * kv).sum(axis=-1)
                        / np.where(denom == 0, 1, denom), dc)
        for d_cand in (dc, np.maximum(d_ls, 1e-12)):
            err = (w * (x - d_cand[..., None] * kv) ** 2) \
                .sum(axis=-1)
            if best is None:
                best = (d_cand, idx, err)
            else:
                better = err < best[2]
                best = (np.where(better, d_cand, best[0]),
                        np.where(better[..., None], idx, best[1]),
                        np.where(better, err, best[2]))
    return best[0].astype(np.float32), best[1].astype(np.uint8)


def _enc_legacy(x, dtype):
    nb = x.shape[0]
    if dtype in ("Q8_0", "Q8_1"):
        d, q = _opt_symmetric(x, -127, 127)
        q = q.astype(np.int8)
        out = np.empty((nb, 34 if dtype == "Q8_0" else 36),
                       dtype=np.uint8)
        _put_f16(out, 0, d)
        if dtype == "Q8_1":
            _put_f16(out, 2, d * q.astype(np.float32).sum(axis=1))
            out[:, 4:] = q.view(np.uint8)
        else:
            out[:, 2:] = q.view(np.uint8)
        return out
    if dtype == "IQ4_NL":
        d, idx = _opt_kvalue(x)
        out = np.empty((nb, 18), dtype=np.uint8)
        _put_f16(out, 0, d)
        out[:, 2:] = idx[:, :16] | (idx[:, 16:] << 4)
        return out
    nmax = 15 if dtype.startswith("Q4") else 31
    if dtype.endswith("_1"):
        d, m, q = _opt_affine(x, nmax)
        q = q.astype(np.uint8)
    else:
        half = (nmax + 1) // 2
        d, qs = _opt_symmetric(x, -half, half - 1)
        q = (qs + half).astype(np.uint8)
    nib = (q[:, :16] & 0xF) | ((q[:, 16:] & 0xF) << 4)
    if dtype == "Q4_0":
        out = np.empty((nb, 18), dtype=np.uint8)
        _put_f16(out, 0, d)
        out[:, 2:] = nib
    elif dtype == "Q4_1":
        out = np.empty((nb, 20), dtype=np.uint8)
        _put_f16(out, 0, d)
        _put_f16(out, 2, m)
        out[:, 4:] = nib
    else:
        off = 2 if dtype == "Q5_0" else 4
        out = np.empty((nb, 22 if dtype == "Q5_0" else 24),
                       dtype=np.uint8)
        _put_f16(out, 0, d)
        if dtype == "Q5_1":
            _put_f16(out, 2, m)
        qh = np.zeros(nb, dtype=np.uint32)
        for j in range(16):
            qh |= ((q[:, j] >> 4) & 1).astype(np.uint32) << j
            qh |= ((q[:, j + 16] >> 4) & 1).astype(np.uint32) \
                << (j + 16)
        out[:, off:off + 4] = qh.astype("<u4").view(np.uint8) \
            .reshape(nb, 4)
        out[:, off + 4:] = nib
    return out


def _nearest_kvalue(v):
    """v (...,) -> kvalues_iq4nl nearest index."""
    mid = (KVALUES_IQ4NL[:-1] + KVALUES_IQ4NL[1:]) / 2
    return np.searchsorted(mid, v).astype(np.uint8)


def _affine_sub(x, nsub, sub_len, nmax):
    """x (nb,256) -> xs, per-sub weighted-opt scale, ml=-offset
    (offset<=0). Age min/max chilo, ekhon weighted search."""
    xs = x.reshape(x.shape[0], nsub, sub_len)
    scale, offset, _q = _opt_affine(xs, nmax,
                                    offset_le_zero=True)
    # zero sub: scale 0 rakho jate code 0 hoy
    scale = np.where(np.abs(xs).max(axis=2) > 0, scale, 0.0)
    return xs, scale, -offset


def _enc_q2k(x):
    nb = x.shape[0]
    xs, scale, ml = _affine_sub(x, 16, 16, 3)
    sw = _weights(xs).sum(axis=2)
    d, sc_i = _quantize_positive(scale, 15, sw)
    dmin, mn_i = _quantize_positive(ml, 15, sw)
    sc, mn = sc_i.astype(np.uint8), mn_i.astype(np.uint8)
    dl = d[:, None] * sc
    mlq = dmin[:, None] * mn
    q = np.where(dl[:, :, None] > 0,
                 np.round((xs + mlq[:, :, None])
                          / np.where(dl == 0, 1, dl)[:, :, None]),
                 0).clip(0, 3).astype(np.uint8).reshape(nb, 256)
    out = np.zeros((nb, 84), dtype=np.uint8)
    out[:, :16] = sc | (mn << 4)
    for n in (0, 128):
        for l in range(32):
            out[:, 16 + n // 4 + l] = \
                q[:, n + l] | (q[:, n + l + 32] << 2) \
                | (q[:, n + l + 64] << 4) | (q[:, n + l + 96] << 6)
    _put_f16(out, 80, d)
    _put_f16(out, 82, dmin)
    return out


def _enc_q3k(x):
    nb = x.shape[0]
    xs = x.reshape(nb, 16, 16)
    dl_want, _q = _opt_symmetric(xs, -4, 3)
    dl_want = np.where(np.abs(xs).max(axis=2) > 0, dl_want, 0.0)
    d, code = _quantize_positive(dl_want, 31,
                                 _weights(xs).sum(axis=2))
    raw = (code + 32).astype(np.int32)
    dl = d[:, None] * (raw - 32)
    q = np.where(dl[:, :, None] > 0,
                 np.round(xs / np.where(dl == 0, 1, dl)[:, :, None]),
                 0).clip(-4, 3).astype(np.int32).reshape(nb, 256)
    out = np.zeros((nb, 110), dtype=np.uint8)
    # qs + hmask packing (decode mapping ulta)
    for ni, n in enumerate((0, 128)):
        for j in range(4):
            m = 1 << (j + 4 * ni)
            for half in (0, 16):
                pos = n + j * 32 + half
                seg = q[:, pos:pos + 16]
                out[:, 32 + n // 4 + half:32 + n // 4 + half + 16] \
                    |= (seg & 3).astype(np.uint8) << (2 * j)
                out[:, half:half + 16] |= np.where(seg >= 0, m, 0) \
                    .astype(np.uint8)
    out[:, 96:108] = _pack_q3k_scales(raw)
    _put_f16(out, 108, d)
    return out


def _enc_q4k_q5k(x, dtype):
    nb = x.shape[0]
    nmax = 15 if dtype == "Q4_K" else 31
    xs, scale, ml = _affine_sub(x, 8, 32, nmax)
    sw = _weights(xs).sum(axis=2)
    d, sc = _quantize_positive(scale, 63, sw)
    dmin, mn = _quantize_positive(ml, 63, sw)
    dl = d[:, None] * sc
    mlq = dmin[:, None] * mn
    q = np.where(dl[:, :, None] > 0,
                 np.round((xs + mlq[:, :, None])
                          / np.where(dl == 0, 1, dl)[:, :, None]),
                 0).clip(0, nmax).astype(np.uint8).reshape(nb, 256)
    size = 144 if dtype == "Q4_K" else 176
    out = np.zeros((nb, size), dtype=np.uint8)
    _put_f16(out, 0, d)
    _put_f16(out, 2, dmin)
    out[:, 4:16] = _pack_scale_min_k4(sc, mn)
    qs_off = 16 if dtype == "Q4_K" else 48
    for chunk in range(4):
        lo = q[:, chunk * 64:chunk * 64 + 32] & 0xF
        hi = q[:, chunk * 64 + 32:(chunk + 1) * 64] & 0xF
        out[:, qs_off + chunk * 32:qs_off + (chunk + 1) * 32] = \
            lo | (hi << 4)
        if dtype == "Q5_K":
            bit_lo = (q[:, chunk * 64:chunk * 64 + 32] >> 4) & 1
            bit_hi = (q[:, chunk * 64 + 32:(chunk + 1) * 64]
                      >> 4) & 1
            out[:, 16:48] |= (bit_lo << (2 * chunk)) \
                | (bit_hi << (2 * chunk + 1))
    return out


def _enc_q6k(x):
    nb = x.shape[0]
    xs = x.reshape(nb, 16, 16)
    dl_want, _q = _opt_symmetric(xs, -32, 31)
    dl_want = np.where(np.abs(xs).max(axis=2) > 0, dl_want, 0.0)
    d, sc = _quantize_positive(dl_want, 127,
                               _weights(xs).sum(axis=2))
    dl = d[:, None] * sc
    q = np.where(dl[:, :, None] > 0,
                 np.round(xs / np.where(dl == 0, 1, dl)[:, :, None]),
                 0).clip(-32, 31).astype(np.int32)
    # decode order e sajao: chunk128, part32, l
    out = np.zeros((nb, 210), dtype=np.uint8)
    # sub index per output position
    pos_sub = np.arange(256) // 16
    qflat = (q.reshape(nb, 256) + 32).astype(np.uint8)
    for ni, n in enumerate((0, 128)):
        parts = [qflat[:, n:n + 32], qflat[:, n + 32:n + 64],
                 qflat[:, n + 64:n + 96], qflat[:, n + 96:n + 128]]
        ql = out[:, ni * 64:(ni + 1) * 64]
        ql[:, :32] = (parts[0] & 0xF) | ((parts[2] & 0xF) << 4)
        ql[:, 32:] = (parts[1] & 0xF) | ((parts[3] & 0xF) << 4)
        qh = np.zeros((nb, 32), dtype=np.uint8)
        for pi, p in enumerate(parts):
            qh |= ((p >> 4) & 3) << (2 * pi)
        out[:, 128 + ni * 32:128 + (ni + 1) * 32] = qh
    out[:, 192:208] = sc.astype(np.int8).view(np.uint8)
    _put_f16(out, 208, d)
    return out


def _enc_iq4xs(x):
    nb = x.shape[0]
    xs = x.reshape(nb, 8, 32)
    dl_want, _idx = _opt_kvalue(xs)
    dl_want = np.where(np.abs(xs).max(axis=2) > 0, dl_want, 0.0)
    d, code = _quantize_positive(dl_want, 31,
                                 _weights(xs).sum(axis=2))
    ls = (code + 32).astype(np.int32)
    dl = d[:, None] * (ls - 32)
    idx = _nearest_kvalue(np.where(
        dl[:, :, None] > 0,
        xs / np.where(dl == 0, 1, dl)[:, :, None], 0)) \
        .reshape(nb, 256)
    out = np.zeros((nb, 136), dtype=np.uint8)
    _put_f16(out, 0, d)
    scales_h = np.zeros(nb, dtype=np.uint16)
    for ib in range(8):
        out[:, 4 + ib // 2] |= (ls[:, ib] & 0xF).astype(np.uint8) \
            << (4 * (ib % 2))
        scales_h |= ((ls[:, ib] >> 4) & 3).astype(np.uint16) \
            << (2 * ib)
        seg = idx[:, ib * 32:(ib + 1) * 32]
        out[:, 8 + ib * 16:8 + (ib + 1) * 16] = \
            seg[:, :16] | (seg[:, 16:] << 4)
    out[:, 2:4] = scales_h.astype("<u2").view(np.uint8) \
        .reshape(nb, 2)
    return out


# ---------------- IQ grid encode (nearest-grid) ----------------
# Sign pattern exact optimum: unrestricted hole sign=sign(t);
# KSIGNS even-parity hole sign(t) ba ekta flip (grid entry
# fixed thakle er beshi flip kokhono bhalo na). Grid entry
# dot-product nearest. Sub-scale multiplier k candidate
# db_star er kachakachi 3 ta, global d multi-start + LS refit.

_KSIGN_INDEX = np.full(256, -1, dtype=np.int32)
_KSIGN_INDEX[KSIGNS] = np.arange(128)


def _iq_assign(t, db, grid, halves, restricted):
    """t (N,8) float64, db (N,) -> cand (N,8), idx (N,) ba
    (N,2) halves hole, sign_byte (N,), err (N,) original scale.
    grid (C,8) ba halves hole (C,4), positive magnitude."""
    N = t.shape[0]
    cand = np.empty((N, 8), dtype=np.float64)
    sign_byte = np.zeros(N, dtype=np.uint8)
    err = np.empty(N, dtype=np.float64)
    idx_out = np.empty((N, 2) if halves else (N,),
                       dtype=np.int32)
    grid64 = grid.astype(np.float32)
    gnorm = (grid64 ** 2).sum(axis=1)
    for s in range(0, N, 256):
        tc, dbc = t[s:s + 256], db[s:s + 256]
        a = (tc / dbc[:, None]).astype(np.float32)
        s_star = np.where(a < 0, -1.0, 1.0)
        parity_odd = (a < 0).sum(axis=1) % 2 == 1
        if restricted:
            pats = np.repeat(s_star[:, None, :], 9, axis=1)
            for j in range(8):
                pats[:, 1 + j, j] *= -1
            valid = np.ones((len(tc), 9), dtype=bool)
            valid[:, 0] = ~parity_odd
            valid[:, 1:] = parity_odd[:, None]
        else:
            pats = s_star[:, None, :]
            valid = np.ones((len(tc), 1), dtype=bool)
        u = a[:, None, :] * pats  # (n,P,8)
        if halves:
            best_err_h, best_idx_h = [], []
            for h in range(2):
                uh = u[:, :, h * 4:(h + 1) * 4]
                dots = uh @ grid64.T
                e = (uh ** 2).sum(axis=2)[:, :, None] \
                    + gnorm[None, None, :] - 2 * dots
                bi = e.argmin(axis=2)
                best_idx_h.append(bi)
                best_err_h.append(
                    np.take_along_axis(e, bi[:, :, None], 2)
                    [:, :, 0])
            e_pat = best_err_h[0] + best_err_h[1]
        else:
            dots = u @ grid64.T
            e = (u ** 2).sum(axis=2)[:, :, None] \
                + gnorm[None, None, :] - 2 * dots
            bi = e.argmin(axis=2)
            e_pat = np.take_along_axis(e, bi[:, :, None], 2) \
                [:, :, 0]
        e_pat = np.where(valid, e_pat, np.inf)
        bp = e_pat.argmin(axis=1)
        rows = np.arange(len(tc))
        pat = pats[rows, bp]
        if halves:
            i1 = best_idx_h[0][rows, bp]
            i2 = best_idx_h[1][rows, bp]
            mag = np.concatenate([grid64[i1], grid64[i2]],
                                 axis=1)
            idx_out[s:s + 256] = np.stack([i1, i2], axis=1)
        else:
            ii = bi[rows, bp]
            mag = grid64[ii]
            idx_out[s:s + 256] = ii
        cand[s:s + 256] = mag * pat
        sign_byte[s:s + 256] = \
            ((pat < 0) << np.arange(8)).sum(axis=1) \
            .astype(np.uint8)
        err[s:s + 256] = e_pat[rows, bp] * dbc ** 2
    return cand, idx_out, sign_byte, err


def _iq1_assign(t, db, force_delta=None):
    """t (N,8), db (N,) -> cand, idx, delta_sign(+1/-1), err.
    Dui delta option-i try, nearest grid dot diye."""
    grid = GRID_IQ1S.astype(np.float32)
    gnorm = (grid ** 2).sum(axis=1)
    gsum = grid.sum(axis=1)
    cand = np.empty_like(t)
    idx_out = np.empty(t.shape[0], dtype=np.int32)
    delta_sign = np.ones(t.shape[0], dtype=np.int32)
    err = np.empty(t.shape[0], dtype=np.float64)
    for s in range(0, t.shape[0], 512):
        tc, dbc = t[s:s + 512], db[s:s + 512]
        a = (tc / dbc[:, None]).astype(np.float32)
        dots = a @ grid.T
        base = (a ** 2).sum(axis=1)[:, None] + gnorm[None, :] \
            - 2 * dots
        best_e, best_i, best_ds = None, None, None
        for ds in ((force_delta,) if force_delta else (1, -1)):
            delta = ds * IQ1S_DELTA
            e = base + 2 * delta * (gsum[None, :]
                                     - a.sum(axis=1)[:, None]) \
                + 8 * delta ** 2
            bi = e.argmin(axis=1)
            be = e[np.arange(len(tc)), bi]
            if best_e is None:
                best_e, best_i, best_ds = be, bi, \
                    np.full(len(tc), ds)
            else:
                better = be < best_e
                best_e = np.where(better, be, best_e)
                best_i = np.where(better, bi, best_i)
                best_ds = np.where(better, ds, best_ds)
        idx_out[s:s + 512] = best_i
        delta_sign[s:s + 512] = best_ds
        cand[s:s + 512] = grid[best_i] \
            + best_ds[:, None] * IQ1S_DELTA
        err[s:s + 512] = best_e * dbc ** 2
    return cand, idx_out, delta_sign, err


_IQ_SPEC = {
    # dtype: (grid, halves, restricted, unit_groups, mults)
    "IQ2_XXS": (GRID_IQ2XXS, False, True, 4,
                (0.5 + np.arange(16)) * 0.25),
    "IQ2_XS": (GRID_IQ2XS, False, True, 2,
               (0.5 + np.arange(16)) * 0.25),
    "IQ2_S": (GRID_IQ2S, False, False, 2,
              (0.5 + np.arange(16)) * 0.25),
    "IQ3_XXS": (GRID_IQ3XXS, True, True, 4,
                (0.5 + np.arange(16)) * 0.5),
    "IQ3_S": (GRID_IQ3S, True, False, 4,
              1.0 + 2.0 * np.arange(16)),
    "IQ1_S": (None, False, False, 4, 2.0 * np.arange(8) + 1),
    "IQ1_M": (None, False, False, 2, 2.0 * np.arange(8) + 1),
}


def _enc_iq_grid(x, dtype):
    nb = x.shape[0]
    grid, halves, restricted, unit_groups, mults = \
        _IQ_SPEC[dtype]
    t = x.reshape(nb, 32, 8).astype(np.float64)
    nunits = 32 // unit_groups
    tu = t.reshape(nb, nunits, unit_groups, 8)
    if grid is not None:
        grid_rms = float(np.sqrt((grid.astype(np.float64)
                                  ** 2).mean()))
    else:
        grid_rms = float(np.sqrt((GRID_IQ1S.astype(np.float64)
                                  ** 2).mean()))
    db_star = np.sqrt((tu ** 2).mean(axis=(2, 3))) \
        / max(grid_rms, 1e-9)  # (nb,nunits)
    d_init = np.median(db_star, axis=1) \
        / mults[len(mults) // 2]
    d_init = np.where(d_init > 0, d_init, 1.0)

    def solve(d):
        """d (nb,) -> k (nb,nunits), cand (nb,32,8), meta, err"""
        # k candidate: db_star/(d) er log-kachakachi +-1
        ratio = db_star / np.maximum(d, 1e-12)[:, None]
        k_est = np.abs(np.log(np.maximum(ratio, 1e-9))[:, :, None]
                       - np.log(mults)[None, None, :]) \
            .argmin(axis=2)
        best = None
        for dk in (-1, 0, 1):
            k = np.clip(k_est + dk, 0, len(mults) - 1)
            m = mults[k]  # (nb,nunits)
            db_g = (d[:, None] * m)[:, :, None] \
                .repeat(unit_groups, axis=2).reshape(nb, 32)
            tf = t.reshape(-1, 8)
            dbf = db_g.reshape(-1)
            if grid is not None:
                cand, idx, sign_b, err_g = _iq_assign(
                    tf, dbf, grid, halves, restricted)
                meta = (idx, sign_b, None)
            elif dtype == "IQ1_S":
                # delta unit-e ekta: dui option-i assign kore
                # unit err diye bachai
                cp, ip, dp, ep = _iq1_assign(tf, dbf, 1)
                cm, im, dm, em = _iq1_assign(tf, dbf, -1)
                ep_u = ep.reshape(nb, nunits, unit_groups) \
                    .sum(axis=2)
                em_u = em.reshape(nb, nunits, unit_groups) \
                    .sum(axis=2)
                use_m = np.repeat(em_u < ep_u, unit_groups,
                                  axis=1).reshape(-1)
                cand = np.where(use_m[:, None], cm, cp)
                idx = np.where(use_m, im, ip)
                delta_sign = np.where(use_m, dm, dp)
                err_g = np.where(use_m, em, ep)
                meta = (idx, None, delta_sign)
            else:
                cand, idx, delta_sign, err_g = _iq1_assign(
                    tf, dbf)
                meta = (idx, None, delta_sign)
            err_u = err_g.reshape(nb, nunits, unit_groups) \
                .sum(axis=2)
            if best is None:
                best = (k, cand.reshape(nb, 32, 8), meta, err_u,
                        m)
            else:
                better = err_u < best[3]
                # group level e better unit er cand/meta nao
                bg = np.repeat(better, unit_groups, axis=1)
                cand_r = cand.reshape(nb, 32, 8)
                cand_new = np.where(bg[:, :, None], cand_r,
                                    best[1])
                idx_new = np.where(
                    bg[:, :, None] if halves else bg,
                    meta[0].reshape(nb, 32, 2) if halves
                    else meta[0].reshape(nb, 32),
                    best[2][0].reshape(nb, 32, 2) if halves
                    else best[2][0].reshape(nb, 32))
                sign_new = delta_new = None
                if meta[1] is not None:
                    sign_new = np.where(
                        bg, meta[1].reshape(nb, 32),
                        best[2][1].reshape(nb, 32))
                if meta[2] is not None:
                    delta_new = np.where(
                        bg, meta[2].reshape(nb, 32),
                        best[2][2].reshape(nb, 32))
                best = (np.where(better, k, best[0]), cand_new,
                        (idx_new.reshape(-1, 2) if halves
                         else idx_new.reshape(-1),
                         sign_new.reshape(-1)
                         if sign_new is not None else None,
                         delta_new.reshape(-1)
                         if delta_new is not None else None),
                        np.where(better, err_u, best[3]),
                        np.where(better, m, best[4]))
        return best

    best_overall = None
    for factor in (0.85, 1.0, 1.18):
        d = d_init * factor
        sol = None
        for _ in range(2):
            sol = solve(d)
            k, cand, meta, err_u, m = sol
            # LS refit d: t ~ d * (m*cand)
            mc = (m[:, :, None].repeat(unit_groups, axis=2)
                  .reshape(nb, 32, 1) * cand)
            denom = (mc ** 2).sum(axis=(1, 2))
            d_new = np.where(denom > 0,
                             (t * mc).sum(axis=(1, 2))
                             / np.where(denom == 0, 1, denom), d)
            d_new = np.maximum(d_new, 1e-12)
            if np.allclose(d_new, d, rtol=1e-4):
                d = d_new
                break
            d = d_new
        sol = solve(d)
        total_err = sol[3].sum(axis=1)
        if best_overall is None:
            best_overall = (d, sol, total_err)
        else:
            better = total_err < best_overall[2]
            if better.any():
                # block onujayi best rakho
                d_b, sol_b, err_b = best_overall
                k = np.where(better[:, None], sol[0], sol_b[0])
                cand = np.where(better[:, None, None], sol[1],
                                sol_b[1])
                idx = np.where(
                    better[:, None, None] if halves
                    else better[:, None],
                    sol[2][0].reshape(nb, 32, 2) if halves
                    else sol[2][0].reshape(nb, 32),
                    sol_b[2][0].reshape(nb, 32, 2) if halves
                    else sol_b[2][0].reshape(nb, 32))
                sign_b = delta_s = None
                if sol[2][1] is not None:
                    sign_b = np.where(
                        better[:, None],
                        sol[2][1].reshape(nb, 32),
                        sol_b[2][1].reshape(nb, 32))
                if sol[2][2] is not None:
                    delta_s = np.where(
                        better[:, None],
                        sol[2][2].reshape(nb, 32),
                        sol_b[2][2].reshape(nb, 32))
                m = np.where(better[:, None], sol[4], sol_b[4])
                best_overall = (
                    np.where(better, d, d_b),
                    (k, cand,
                     (idx.reshape(-1, 2) if halves
                      else idx.reshape(-1),
                      sign_b.reshape(-1)
                      if sign_b is not None else None,
                      delta_s.reshape(-1)
                      if delta_s is not None else None),
                     np.where(better[:, None], sol[3], sol_b[3]),
                     m),
                    np.where(better, total_err, err_b))
    d, sol, _ = best_overall
    k, cand, meta, err_u, m = sol
    idx, sign_b, delta_sign = meta
    idx = idx.reshape(nb, 32, 2) if halves \
        else idx.reshape(nb, 32)
    if sign_b is not None:
        sign_b = sign_b.reshape(nb, 32)
    if delta_sign is not None:
        delta_sign = delta_sign.reshape(nb, 32)
    # zero block: d=0, cand ja-i hok value 0
    zero = np.abs(x).max(axis=1) == 0
    d = np.where(zero, 0.0, d)
    return _pack_iq_grid(dtype, d.astype(np.float32), k, idx,
                         sign_b, delta_sign)


def _pack_iq_grid(dtype, d, k, idx, sign_b, delta_sign):
    nb = len(d)
    if dtype == "IQ2_XXS":
        out = np.zeros((nb, 66), dtype=np.uint8)
        _put_f16(out, 0, d)
        for ib in range(8):
            aux0 = np.zeros(nb, dtype=np.uint32)
            aux1 = (k[:, ib].astype(np.uint32) << 28)
            for l in range(4):
                g = ib * 4 + l
                aux0 |= idx[:, g].astype(np.uint32) << (8 * l)
                si = _KSIGN_INDEX[sign_b[:, g]]
                assert (si >= 0).all(), "sign pattern KSIGNS e nai"
                aux1 |= si.astype(np.uint32) << (7 * l)
            out[:, 2 + ib * 8:2 + ib * 8 + 4] = \
                aux0.astype("<u4").view(np.uint8).reshape(nb, 4)
            out[:, 2 + ib * 8 + 4:2 + (ib + 1) * 8] = \
                aux1.astype("<u4").view(np.uint8).reshape(nb, 4)
        return out
    if dtype == "IQ2_XS":
        out = np.zeros((nb, 74), dtype=np.uint8)
        _put_f16(out, 0, d)
        code = idx | (_KSIGN_INDEX[sign_b] << 9)
        out[:, 2:66] = code.astype("<u2").view(np.uint8) \
            .reshape(nb, 64)
        for ib in range(8):
            out[:, 66 + ib] = k[:, ib * 2] \
                | (k[:, ib * 2 + 1] << 4)
        return out
    if dtype == "IQ2_S":
        out = np.zeros((nb, 82), dtype=np.uint8)
        _put_f16(out, 0, d)
        out[:, 2:34] = (idx & 0xFF).astype(np.uint8)
        out[:, 34:66] = sign_b
        for ib in range(8):
            qh = np.zeros(nb, dtype=np.uint8)
            for l in range(4):
                qh |= ((idx[:, ib * 4 + l] >> 8) & 3) \
                    .astype(np.uint8) << (2 * l)
            out[:, 66 + ib] = qh
            out[:, 74 + ib] = k[:, ib * 2] \
                | (k[:, ib * 2 + 1] << 4)
        return out
    if dtype == "IQ3_XXS":
        out = np.zeros((nb, 98), dtype=np.uint8)
        _put_f16(out, 0, d)
        out[:, 2:66] = idx.reshape(nb, 64).astype(np.uint8)
        for ib in range(8):
            aux = (k[:, ib].astype(np.uint32) << 28)
            for l in range(4):
                si = _KSIGN_INDEX[sign_b[:, ib * 4 + l]]
                assert (si >= 0).all()
                aux |= si.astype(np.uint32) << (7 * l)
            out[:, 66 + ib * 4:66 + (ib + 1) * 4] = \
                aux.astype("<u4").view(np.uint8).reshape(nb, 4)
        return out
    if dtype == "IQ3_S":
        out = np.zeros((nb, 110), dtype=np.uint8)
        _put_f16(out, 0, d)
        out[:, 2:66] = (idx & 0xFF).reshape(nb, 64) \
            .astype(np.uint8)
        out[:, 74:106] = sign_b
        for ib in range(8):
            qh = np.zeros(nb, dtype=np.uint8)
            for l in range(4):
                g = idx[:, ib * 4 + l]
                qh |= ((g[:, 0] >> 8) & 1).astype(np.uint8) \
                    << (2 * l)
                qh |= ((g[:, 1] >> 8) & 1).astype(np.uint8) \
                    << (2 * l + 1)
            out[:, 66 + ib] = qh
        # decode: scales[ib//2] nibble ib%2 = k[ib], ib=0..7
        for u in range(4):
            out[:, 106 + u] = k[:, 2 * u] | (k[:, 2 * u + 1] << 4)
        return out
    if dtype == "IQ1_S":
        out = np.zeros((nb, 50), dtype=np.uint8)
        _put_f16(out, 0, d)
        out[:, 2:34] = (idx & 0xFF).astype(np.uint8)
        for ib in range(8):
            qh = (k[:, ib].astype(np.uint16) << 12)
            ds = delta_sign[:, ib * 4]  # unit-e sob group ek
            qh |= np.where(ds < 0, 0x8000, 0).astype(np.uint16)
            for l in range(4):
                qh |= ((idx[:, ib * 4 + l] >> 8) & 7) \
                    .astype(np.uint16) << (3 * l)
            out[:, 34 + ib * 2:34 + (ib + 1) * 2] = \
                qh.astype("<u2").view(np.uint8).reshape(nb, 2)
        return out
    if dtype == "IQ1_M":
        out = np.zeros((nb, 56), dtype=np.uint8)
        out[:, :32] = (idx & 0xFF).astype(np.uint8)
        for ib in range(8):
            for half in range(2):
                qh = np.zeros(nb, dtype=np.uint8)
                for l in range(2):
                    g = ib * 4 + half * 2 + l
                    qh |= ((idx[:, g] >> 8) & 7) \
                        .astype(np.uint8) << (4 * l)
                    qh |= np.where(delta_sign[:, g] < 0,
                                   0x08 << (4 * l), 0) \
                        .astype(np.uint8)
                out[:, 32 + ib * 2 + half] = qh
        d_bits = d.astype("<f2").view(np.uint16)
        sc = np.zeros((nb, 4), dtype=np.uint16)
        for u in range(16):
            # unit16: ib=u//2, half=u%2; sc[ib//2] bit
            # 6*(ib%2)+3*half
            ib, half = u // 2, u % 2
            sc[:, ib // 2] |= (k[:, u].astype(np.uint16)
                               << (6 * (ib % 2) + 3 * half))
        for i in range(4):
            sc[:, i] |= ((d_bits >> (4 * i)) & 0xF) << 12
        out[:, 48:56] = sc.astype("<u2").view(np.uint8) \
            .reshape(nb, 8)
        return out
    raise ValueError(dtype)


# ---------------- ternary encode ----------------

def _enc_ternary(x, dtype):
    """Trit -1/0/1, value=trit*d. ggml d=amax; ekhane
    threshold/scale search: d factor ghure weighted MSE best,
    LS refit. Pack ggml layout exact."""
    nb, total = x.shape
    xf = x.astype(np.float64)
    amax = np.abs(xf).max(axis=1)
    w = _weights(xf)
    best = None
    for f in np.linspace(0.25, 1.0, 16):
        dc = np.where(amax > 0, amax * f, 1.0)
        trit = np.round(xf / dc[:, None]).clip(-1, 1)
        denom = (w * trit * trit).sum(axis=1)
        d_ls = np.where(denom > 0,
                        (w * xf * trit).sum(axis=1)
                        / np.where(denom == 0, 1, denom), dc)
        for d_cand in (dc, np.maximum(d_ls, 1e-12)):
            err = (w * (xf - d_cand[:, None] * trit) ** 2) \
                .sum(axis=1)
            if best is None:
                best = (d_cand, trit, err)
            else:
                better = err < best[2]
                best = (np.where(better, d_cand, best[0]),
                        np.where(better[:, None], trit, best[1]),
                        np.where(better, err, best[2]))
    d, trit, _ = best
    d = np.where(amax > 0, d, 0.0).astype(np.float32)
    xi = (trit + 1).astype(np.int32)  # 0,1,2
    if dtype == "TQ2_0":
        out = np.zeros((nb, 66), dtype=np.uint8)
        for j in range(2):
            for l in range(4):
                seg = xi[:, j * 128 + l * 32:
                         j * 128 + (l + 1) * 32]
                out[:, j * 32:(j + 1) * 32] |= \
                    seg.astype(np.uint8) << (2 * l)
        _put_f16(out, 64, d)
        return out
    if dtype == "TQ1_0":
        qs_len, qh_len, stages = 48, 4, (32, 16)
    else:
        qs_len, qh_len, stages = 24, 2, (16, 8)
    out = np.zeros((nb, qs_len + qh_len + 2), dtype=np.uint8)
    pos, j = 0, 0
    for c in stages:
        while j + c <= qs_len:
            q = np.zeros((nb, c), dtype=np.int32)
            for n in range(5):
                q = q * 3 + xi[:, pos + n * c:pos + (n + 1) * c]
            q = (q * 256 + 242) // 243
            out[:, j:j + c] = q.astype(np.uint8)
            pos += c * 5
            j += c
    q = np.zeros((nb, qh_len), dtype=np.int32)
    for n in range(4):
        q = q * 3 + xi[:, pos + n * qh_len:
                        pos + (n + 1) * qh_len]
    q = q * 3
    q = (q * 256 + 242) // 243
    out[:, qs_len:qs_len + qh_len] = q.astype(np.uint8)
    _put_f16(out, qs_len + qh_len, d)
    return out


def gguf_quant_encode(arr, dtype):
    """Float array -> block bytes (lossy requant, sob type)."""
    if dtype not in BLOCKS:
        raise ValueError(f"gguf dtype {dtype} edit supported na")
    elems, _ = BLOCKS[dtype]
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    assert flat.size % elems == 0, \
        f"{dtype} block {elems} diye vag jay na: {flat.size}"
    x = flat.reshape(-1, elems)
    if dtype in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
                 "Q8_1", "IQ4_NL"):
        out = _enc_legacy(x, dtype)
    elif dtype == "Q2_K":
        out = _enc_q2k(x)
    elif dtype == "Q3_K":
        out = _enc_q3k(x)
    elif dtype in ("Q4_K", "Q5_K"):
        out = _enc_q4k_q5k(x, dtype)
    elif dtype == "Q6_K":
        out = _enc_q6k(x)
    elif dtype == "Q8_K":
        d, q_i = _opt_symmetric(x, -127, 127)
        d = np.where(np.abs(x).max(axis=1) > 0, d, 0.0)
        q = q_i.astype(np.int8)
        out = np.zeros((x.shape[0], 292), dtype=np.uint8)
        out[:, :4] = d.astype("<f4").view(np.uint8) \
            .reshape(-1, 4)
        out[:, 4:260] = q.view(np.uint8)
        bsums = q.astype(np.int32).reshape(-1, 16, 16) \
            .sum(axis=2).astype("<i2")
        out[:, 260:292] = bsums.view(np.uint8).reshape(-1, 32)
    elif dtype == "IQ4_XS":
        out = _enc_iq4xs(x)
    elif dtype in _IQ_SPEC:
        out = _enc_iq_grid(x, dtype)
    elif dtype in ("TQ1_0", "TQ2_0", "PTQ1_0"):
        out = _enc_ternary(x, dtype)
    else:  # pragma: no cover
        raise ValueError(dtype)
    return out.tobytes()


def requant_error(arr, dtype):
    """Encode->decode error bound: max/mean/rmse (lossy proof)."""
    raw = gguf_quant_encode(arr, dtype)
    back = gguf_quant_decode(raw, dtype, np.asarray(arr).shape)
    err = (back - np.asarray(arr, dtype=np.float32)) \
        .astype(np.float64)
    return {
        "dtype": dtype, "lossy": True,
        "max_abs_error": float(np.abs(err).max()) if err.size else 0.0,
        "mean_abs_error": float(np.abs(err).mean()) if err.size else 0.0,
        "rmse": float(np.sqrt((err ** 2).mean())) if err.size else 0.0,
    }
