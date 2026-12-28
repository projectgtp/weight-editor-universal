#!/usr/bin/env python3
"""Analytic custom brain v2: exact arithmetic circuits, no training.

Upgrade of v1 (2-digit add/mul, 10000/10000) to:
  - 3-digit addition and multiplication (place-value column circuit)
  - 3-digit subtraction with sign + magnitude digits
  - division quotient/remainder (a 0..999, b 1..99), exact flag
  - percent: p% of x (p 0..100, x 0..999) quotient/remainder by 100
  - area: rectangle l*w (0..999) and triangle b*h/2 (0..99)

Every weight is written by a construction formula using only the
primitives the student itself has: gated products (gate*up),
ReLU step pairs step_t(x)=ReLU(x-t+1)-ReLU(x-t) (1 iff integer
x>=t), and linear readouts. No random weights, no lessons, no
gradient step. Construction uses no data, so every tested
combination is held-out.

Also: cartridge router prototype (prompt -> circuit -> answer,
system score kept separate from student brain skill) and a
distillation lesson pack writer (perfect-teacher lessons, NOT sent
to the training line).
"""
import hashlib
import json
import os
import re

import numpy as np


# ---------- expression helpers (dict name->coef) ----------
def _add(*exprs):
    out = {}
    for e in exprs:
        for k, v in e.items():
            out[k] = out.get(k, 0.0) + v
    return {k: v for k, v in out.items() if v != 0.0}


def _scale(expr, s):
    return {k: v * s for k, v in expr.items()}


def _sub(a, b):
    return _add(a, _scale(b, -1))


class Builder:
    """Sequential analytic circuit builder over a growing state."""

    def __init__(self, input_names):
        self.names = list(input_names)
        self.layers = []
        self._n = 0

    def _fresh(self, prefix):
        while True:
            self._n += 1
            name = f"{prefix}{self._n}"
            if name not in self.names:
                return name

    def _vec(self, expr):
        return [float(expr.get(n, 0.0)) for n in self.names]

    def gated(self, left_expr, right_expr, prefix="g"):
        """One gated unit: product of two linear expressions."""
        name = self._fresh(prefix)
        self.layers.append({"type": "gated", "units": [{
            "name": name, "left": self._vec(left_expr),
            "right": self._vec(right_expr)}]})
        self.names.append(name)
        return {name: 1.0}

    def relu(self, expr, bias, prefix="r"):
        name = self._fresh(prefix)
        self.layers.append({"type": "relu", "units": [{
            "name": name, "weights": self._vec(expr),
            "bias": float(bias)}]})
        self.names.append(name)
        return {name: 1.0}

    def materialize_nonneg(self, expr, prefix="m"):
        """Collapse a known-nonnegative expression into one unit
        (ReLU is identity there). Keeps later expressions sparse."""
        if len(expr) <= 1:
            return expr
        return self.relu(expr, 0.0, prefix)

    def step_ge(self, expr, t, prefix="s"):
        """1 iff integer expr >= t, else 0. Exact ReLU pair."""
        plus = self.relu(expr, -t + 1, prefix + "p")
        minus = self.relu(expr, -t, prefix + "m")
        return _sub(plus, minus)

    def floor_div10(self, expr, max_val, prefix="c"):
        """floor(expr/10) for integer expr in [0, max_val]."""
        total = {}
        t = 10
        while t <= max_val:
            total = _add(total, self.step_ge(expr, t, prefix))
            t += 10
        return total

    def digits_of(self, expr, max_val, ndigits, prefix="d"):
        """Decimal digits (most significant first) of integer expr
        in [0, max_val], via bounded step thresholds."""
        digits = []
        rem = expr
        rem_max = max_val
        for place in range(ndigits - 1, 0, -1):
            unit = 10 ** place
            # digit = sum_{d=1..9} step_{d*unit}(rem)
            dig = {}
            for d in range(1, 10):
                if d * unit <= rem_max:
                    dig = _add(dig, self.step_ge(rem, d * unit, prefix))
            dig = self.materialize_nonneg(dig, prefix+"m")
            digits.append(dig)
            rem = _sub(rem, _scale(dig, unit))
            rem_max = unit - 1
        digits.append(rem)
        return digits

    def finish(self, name, task, input_names, out_exprs):
        return {
            "name": name, "version": 2, "task": task,
            "construction": "analytic weights, no training, no random, no data",
            "input_names": list(input_names),
            "state_names": list(self.names),
            "layers": self.layers,
            "output_names": [n for n, _ in out_exprs],
            "output_weights": [self._vec(e) for _, e in out_exprs],
            "output_bias": [0.0] * len(out_exprs),
        }


def _digits3(prefix):
    return [f"{prefix}2", f"{prefix}1", f"{prefix}0"]  # hundreds..ones


def _value(digit_names):
    return {digit_names[0]: 100.0, digit_names[1]: 10.0, digit_names[2]: 1.0}


# ---------- circuits ----------
def build_add3():
    inp = _digits3("a") + _digits3("b")
    bd = Builder(inp)
    carry = {}
    digits = []
    for i in (2, 1, 0):  # ones, tens, hundreds (index into digit lists)
        col = _add({inp[i]: 1}, {inp[3 + i]: 1}, carry)
        carry = bd.materialize_nonneg(bd.floor_div10(col, 19, "ac"), "acm")
        digits.append(_sub(col, _scale(carry, 10)))
    digits.reverse()
    out = [(f"sum_d{i}", d) for i, d in enumerate(digits)] + [("sum_carry", carry)]
    return bd.finish("add3", "3-digit addition digits+carry", inp, out)


def _mul_columns(bd, a_digits, b_digits):
    """Place-value multiplication; returns product digit exprs
    (most significant first), len = len(a)+len(b)."""
    na, nb = len(a_digits), len(b_digits)
    # digit products p[i][j], i/j from ones side
    a_ones = list(reversed(a_digits))
    b_ones = list(reversed(b_digits))
    prods = {}
    for i in range(na):
        for j in range(nb):
            prods[(i, j)] = bd.gated({a_ones[i]: 1}, {b_ones[j]: 1}, "p")
    digits = []
    carry = {}
    carry_max = 0
    for k in range(na + nb - 1):
        col = dict(carry)
        col_max = carry_max
        for i in range(na):
            j = k - i
            if 0 <= j < nb:
                col = _add(col, prods[(i, j)])
                col_max += 81
        carry = bd.materialize_nonneg(bd.floor_div10(col, col_max, "mc"), "mcm")
        carry_max = col_max // 10
        digits.append(_sub(col, _scale(carry, 10)))
    digits.append(carry)
    digits.reverse()
    return digits


def build_mul3():
    inp = _digits3("a") + _digits3("b")
    bd = Builder(inp)
    digits = _mul_columns(bd, inp[:3], inp[3:])
    out = [(f"prod_d{i}", d) for i, d in enumerate(digits)]
    return bd.finish("mul3", "3-digit multiplication digits", inp, out)


def build_sub3():
    inp = _digits3("a") + _digits3("b")
    bd = Builder(inp)
    diff = _sub(_value(inp[:3]), _value(inp[3:]))
    nonneg = bd.step_ge(diff, 0, "sg")          # 1 iff a>=b
    # abs = diff*nonneg - diff*(1-nonneg); need constant 1 input:
    # use gated(diff, nonneg) and gated(diff, diff_sign_expr) trick:
    # abs = 2*gated(diff,nonneg) - diff  (if nonneg=1: 2diff-diff=diff;
    # if nonneg=0: -diff). Exact, no constant needed.
    g = bd.gated(diff, nonneg, "ab")
    abs_expr = bd.materialize_nonneg(_sub(_scale(g, 2), diff), "absm")
    digits = bd.digits_of(abs_expr, 999, 3, "sd")
    out = [("sign_nonneg", nonneg)] + \
          [(f"mag_d{i}", d) for i, d in enumerate(digits)]
    return bd.finish("sub3", "3-digit subtraction sign+magnitude digits", inp, out)


def build_div():
    """a 0..999 (3 digits), b 1..99 (2 digits) -> q digits, r, exact."""
    inp = _digits3("a") + ["b1", "b0"]
    bd = Builder(inp)
    A = _value(inp[:3])
    B = {inp[3]: 10.0, inp[4]: 1.0}
    # q = sum_{k=1..999} step_0(A - k*B)  (1 iff A >= k*B)
    q = {}
    for k in range(1, 1000):
        q = _add(q, bd.step_ge(_sub(A, _scale(B, k)), 0, "q"))
    q = bd.materialize_nonneg(q, "qm")
    qb = bd.gated(q, B, "qb")
    rem = _sub(A, qb)
    q_digits = bd.digits_of(q, 999, 3, "qd")
    exact = _sub(bd.step_ge(_scale(rem, -1), 0, "ex"), {})  # 1 iff rem<=0
    out = [(f"q_d{i}", d) for i, d in enumerate(q_digits)] + \
          [("remainder", rem), ("exact", exact)]
    return bd.finish("div", "division a 0..999 / b 1..99 quotient digits+remainder+exact",
                     inp, out)


def build_percent():
    """p% of x: p 0..100, x 0..999 -> quotient digits + remainder/100."""
    inp = _digits3("p") + _digits3("x")
    bd = Builder(inp)
    digits = _mul_columns(bd, inp[:3], inp[3:])  # numerator, 6 digits
    # value = numerator/100: quotient digits = first 4, remainder = last 2
    q_digits = digits[:4]
    rem = _add(_scale(digits[4], 10), digits[5])
    out = [(f"pct_d{i}", d) for i, d in enumerate(q_digits)] + [("pct_rem", rem)]
    return bd.finish("percent", "p percent of x, quotient digits + remainder ( /100)",
                     inp, out)


def build_area_rect():
    inp = _digits3("l") + _digits3("w")
    bd = Builder(inp)
    digits = _mul_columns(bd, inp[:3], inp[3:])
    out = [(f"area_d{i}", d) for i, d in enumerate(digits)]
    return bd.finish("area_rect", "rectangle area l*w digits, l,w 0..999", inp, out)


def build_area_tri():
    """Triangle b*h/2, b,h 0..99 -> quotient digits + remainder (half)."""
    inp = ["b1", "b0", "h1", "h0"]
    bd = Builder(inp)
    digits = _mul_columns(bd, inp[:2], inp[2:])  # numerator 4 digits
    # long division by 2 over digits
    q_digits = []
    rem = {}
    for d in digits:
        cur = _add(_scale(rem, 10), d)           # 0..19
        qd = {}
        for t in (2, 4, 6, 8, 10, 12, 14, 16, 18):
            qd = _add(qd, bd.step_ge(cur, t, "tq"))
        q_digits.append(qd)
        rem = _sub(cur, _scale(qd, 2))
    out = [(f"tri_d{i}", d) for i, d in enumerate(q_digits)] + [("tri_rem", rem)]
    return bd.finish("area_tri", "triangle area b*h/2 quotient digits+remainder, b,h 0..99",
                     inp, out)


BUILDERS = {
    "add3": build_add3, "mul3": build_mul3, "sub3": build_sub3,
    "div": build_div, "percent": build_percent,
    "area_rect": build_area_rect, "area_tri": build_area_tri,
}


def build_all():
    return {name: fn() for name, fn in BUILDERS.items()}


# ---------- forward (batch, numpy) ----------
def _sparse(vec, dtype):
    idx = [i for i, w in enumerate(vec) if w != 0]
    return idx, np.asarray([vec[i] for i in idx], dtype=dtype)


def forward_batch(cart, inputs, dtype=np.float64):
    """inputs: (N, len(input_names)) array. Returns (N, n_outputs).
    Sparse evaluation: analytic weights are mostly zero, so each unit
    only reads its nonzero positions. Same arithmetic, exact."""
    inputs = np.asarray(inputs, dtype=dtype)
    width = len(cart["state_names"])
    state = np.zeros((len(inputs), width), dtype=dtype)
    state[:, :inputs.shape[1]] = inputs
    col = inputs.shape[1]
    for layer in cart["layers"]:
        for u in layer["units"]:
            if layer["type"] == "gated":
                li, lw = _sparse(u["left"], dtype)
                ri, rw = _sparse(u["right"], dtype)
                left = state[:, li] @ lw if li else np.zeros(len(inputs), dtype=dtype)
                right = state[:, ri] @ rw if ri else np.zeros(len(inputs), dtype=dtype)
                state[:, col] = left * right
            else:
                idx, w = _sparse(u["weights"], dtype)
                z = (state[:, idx] @ w if idx else 0) + dtype(u["bias"])
                state[:, col] = np.maximum(z, dtype(0))
            col += 1
    out = np.zeros((len(inputs), len(cart["output_weights"])), dtype=dtype)
    for r, row in enumerate(cart["output_weights"]):
        idx, w = _sparse(row, dtype)
        if idx:
            out[:, r] = state[:, idx] @ w
    return out


def forward_one(cart, values):
    return forward_batch(cart, [values])[0]


def weight_stats(cart):
    units = sum(len(l["units"]) for l in cart["layers"])
    nonzero = 0
    for layer in cart["layers"]:
        for u in layer["units"]:
            if layer["type"] == "gated":
                nonzero += sum(1 for w in u["left"] + u["right"] if w != 0)
            else:
                nonzero += sum(1 for w in u["weights"] if w != 0)
                nonzero += 1 if u["bias"] != 0 else 0
    nonzero += sum(1 for row in cart["output_weights"] for w in row if w != 0)
    return {"hidden_units": units, "nonzero_weights": nonzero,
            "state_size": len(cart["state_names"])}


def _d3(v):
    return [v // 100, (v // 10) % 10, v % 10]


def _digits_value(row, idxs):
    v = 0
    for i in idxs:
        v = v * 10 + int(round(row[i]))
    return v


# ---------- exhaustive tests ----------
def exhaustive(carts, dtype=np.float64, chunk=50000):
    """All combinations per circuit, vectorised check. Construction
    used no data, so every combination is held-out."""
    results = {}

    def val(arr, idxs):
        v = np.zeros(len(arr))
        for i in idxs:
            v = v * 10 + np.round(arr[:, i])
        return v

    def run(name, inputs, ok_fn):
        cart = carts[name]
        total = passed = 0
        max_err = 0.0
        first_fail = None
        for s in range(0, len(inputs), chunk):
            batch = inputs[s:s + chunk]
            out = forward_batch(cart, batch, dtype=dtype)
            err = np.max(np.abs(out - np.round(out)), axis=1)
            ok = (err == 0.0) & ok_fn(batch, out)
            total += len(batch)
            passed += int(np.sum(ok))
            max_err = max(max_err, float(np.max(err)) if len(err) else 0.0)
            if first_fail is None and not np.all(ok):
                i = int(np.argmax(~ok))
                first_fail = (list(batch[i]), list(out[i]))
        results[name] = {"total": total, "passed": passed,
                         "max_err": max_err, "first_fail": first_fail}

    A, B = np.meshgrid(np.arange(1000), np.arange(1000), indexing="ij")
    a, b = A.ravel(), B.ravel()
    inp = np.column_stack([a // 100, (a // 10) % 10, a % 10,
                           b // 100, (b // 10) % 10, b % 10]).astype(float)
    run("add3", inp, lambda i, o: val(o, [0, 1, 2]) + np.round(o[:, 3]) * 1000
        == val(i, [0, 1, 2]) + val(i, [3, 4, 5]))
    run("mul3", inp, lambda i, o: val(o, range(6))
        == val(i, [0, 1, 2]) * val(i, [3, 4, 5]))
    run("sub3", inp, lambda i, o: (np.where(val(i, [0, 1, 2]) >= val(i, [3, 4, 5]), 1, -1)
        * val(o, [1, 2, 3]) == val(i, [0, 1, 2]) - val(i, [3, 4, 5]))
        & (np.round(o[:, 0]) == (val(i, [0, 1, 2]) >= val(i, [3, 4, 5]))))
    run("area_rect", inp, lambda i, o: val(o, range(6))
        == val(i, [0, 1, 2]) * val(i, [3, 4, 5]))

    A, B = np.meshgrid(np.arange(1000), np.arange(1, 100), indexing="ij")
    a, b = A.ravel(), B.ravel()
    inp_div = np.column_stack([a // 100, (a // 10) % 10, a % 10,
                               b // 10, b % 10]).astype(float)
    run("div", inp_div, lambda i, o: (val(o, [0, 1, 2]) == val(i, [0, 1, 2]) // val(i, [3, 4]))
        & (np.round(o[:, 3]) == val(i, [0, 1, 2]) % val(i, [3, 4]))
        & (np.round(o[:, 4]) == (val(i, [0, 1, 2]) % val(i, [3, 4]) == 0)))

    A, B = np.meshgrid(np.arange(101), np.arange(1000), indexing="ij")
    a, b = A.ravel(), B.ravel()
    inp_pct = np.column_stack([a // 100, (a // 10) % 10, a % 10,
                               b // 100, (b // 10) % 10, b % 10]).astype(float)
    run("percent", inp_pct, lambda i, o: val(o, range(4)) * 100 + np.round(o[:, 4])
        == val(i, [0, 1, 2]) * val(i, [3, 4, 5]))

    A, B = np.meshgrid(np.arange(100), np.arange(100), indexing="ij")
    a, b = A.ravel(), B.ravel()
    inp_tri = np.column_stack([a // 10, a % 10, b // 10, b % 10]).astype(float)
    run("area_tri", inp_tri, lambda i, o: val(o, range(4)) * 2 + np.round(o[:, 4])
        == val(i, [0, 1]) * val(i, [2, 3]))

    return results


# ---------- cartridge router prototype ----------
_PATTERNS = [
    ("percent", re.compile(r"(?<!\d)(\d{1,3})\s*%\s*(?:of|er)?\s*(\d{1,3})(?!\d)")),
    ("area_tri", re.compile(r"triangle\D*?(?<!\d)(\d{1,2})(?!\d)\D+?(?<!\d)(\d{1,2})(?!\d)", re.I)),
    ("area_rect", re.compile(r"(?:area|rectangle)\D*?(?<!\d)(\d{1,3})(?!\d)\s*(?:x|by|\*)\s*(?<!\d)(\d{1,3})(?!\d)", re.I)),
    ("div", re.compile(r"(?<!\d)(\d{1,3})(?!\d)\s*/\s*(?<!\d)(\d{1,2})(?!\d)")),
    ("mul", re.compile(r"(?<!\d)(\d{1,3})(?!\d)\s*(?:x|\*|×)\s*(?<!\d)(\d{1,3})(?!\d)")),
    ("add", re.compile(r"(?<!\d)(\d{1,3})(?!\d)\s*\+\s*(?<!\d)(\d{1,3})(?!\d)")),
    ("sub", re.compile(r"(?<!\d)(\d{1,3})(?!\d)\s*-\s*(?<!\d)(\d{1,3})(?!\d)")),
]


def router_answer(carts, prompt):
    """Route arithmetic prompt to analytic circuit. Returns
    (answer_text, circuit_name) or None if no pattern/range match.
    This is SYSTEM performance (cartridge), not student brain skill."""
    text = prompt.strip().lower()
    for kind, pat in _PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if kind == "percent":
            if a > 100:
                return None
            out = forward_one(carts["percent"], _d3(a) + _d3(b))
            q, r = _digits_value(out, range(4)), int(round(out[4]))
            return (f"{q}" if r == 0 else f"{q}.{r:02d}".rstrip("0")), "percent"
        if kind == "area_tri":
            out = forward_one(carts["area_tri"], [a // 10, a % 10, b // 10, b % 10])
            q, r = _digits_value(out, range(4)), int(round(out[4]))
            return (f"{q}" if r == 0 else f"{q}.5"), "area_tri"
        if kind == "area_rect":
            out = forward_one(carts["area_rect"], _d3(a) + _d3(b))
            return str(_digits_value(out, range(6))), "area_rect"
        if kind == "div":
            if b == 0:
                return None
            out = forward_one(carts["div"], _d3(a) + [b // 10, b % 10])
            q, r = _digits_value(out, [0, 1, 2]), int(round(out[3]))
            return (f"{q}" if r == 0 else f"{q} remainder {r}"), "div"
        if kind == "mul":
            out = forward_one(carts["mul3"], _d3(a) + _d3(b))
            return str(_digits_value(out, range(6))), "mul3"
        if kind == "add":
            out = forward_one(carts["add3"], _d3(a) + _d3(b))
            return str(_digits_value(out, [0, 1, 2]) + int(round(out[3])) * 1000), "add3"
        if kind == "sub":
            out = forward_one(carts["sub3"], _d3(a) + _d3(b))
            mag = _digits_value(out, [1, 2, 3])
            return str(mag if int(round(out[0])) == 1 else -mag), "sub3"
    return None


ROUTER_PROBES = [
    ("68x9?", "612"), ("97+86?", "183"), ("999x999?", "998001"),
    ("123+456?", "579"), ("86-97?", "-11"), ("500-500?", "0"),
    ("100/7?", "14 remainder 2"), ("96/8?", "12"),
    ("25% of 200", "50"), ("10% of 95", "9.5"),
    ("area 44 by 6", "264"), ("rectangle 999x999", "998001"),
    ("triangle 10 6", "30"), ("triangle 7 5", "17.5"),
    ("chat:hi", None), ("code:red circle", None),
]


def router_test(carts):
    rows = []
    for prompt, expected in ROUTER_PROBES:
        got = router_answer(carts, prompt)
        got_text = got[0] if got else None
        rows.append({"prompt": prompt, "expected": expected,
                     "got": got_text, "circuit": got[1] if got else None,
                     "pass": got_text == expected})
    return rows


# ---------- distillation lesson pack (NOT sent to training) ----------
def distillation_pack(out_dir, seed=20261228):
    """Perfect-teacher lessons from the analytic circuits, with a
    held-out split by combination hash. Written to disk only;
    nothing is sent to the training line."""
    rng = np.random.default_rng(seed)
    lessons = []

    def add(kind, prompt, answer, key):
        h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        lessons.append({"kind": kind, "prompt": prompt, "answer": answer,
                        "split": "heldout" if h % 5 == 0 else "train"})

    for _ in range(400):
        a, b = int(rng.integers(0, 1000)), int(rng.integers(0, 1000))
        add("add3", f"chat:{a}+{b}?", f"answer {a+b}", f"add{a},{b}")
        add("mul3", f"chat:{a}x{b}?", f"answer {a*b}", f"mul{a},{b}")
        add("sub3", f"chat:{a}-{b}?", f"answer {a-b}", f"sub{a},{b}")
    for _ in range(300):
        a, b = int(rng.integers(0, 1000)), int(rng.integers(1, 100))
        add("div", f"chat:{a}/{b}?", f"answer {a//b} remainder {a%b}", f"div{a},{b}")
        p, x = int(rng.integers(0, 101)), int(rng.integers(0, 1000))
        add("percent", f"chat:{p}% of {x}?", f"answer {p*x//100} remainder {p*x%100}",
            f"pct{p},{x}")
        l, w = int(rng.integers(0, 1000)), int(rng.integers(0, 1000))
        add("area_rect", f"chat:area {l} by {w}?", f"answer {l*w}", f"area{l},{w}")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "custom-brain-v2-distill-lessons.jsonl")
    with open(path, "w") as f:
        for row in lessons:
            f.write(json.dumps(row) + "\n")
    counts = {}
    for row in lessons:
        counts[(row["kind"], row["split"])] = counts.get((row["kind"], row["split"]), 0) + 1
    manifest = {"path": path, "total": len(lessons), "seed": seed,
                "counts": {f"{k[0]}/{k[1]}": v for k, v in sorted(counts.items())},
                "note": "perfect-teacher lessons from analytic circuits; "
                        "NOT sent to training line"}
    with open(os.path.join(out_dir, "custom-brain-v2-distill-manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


if __name__ == "__main__":
    carts = build_all()
    exp_dir = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..",
        "weight-editor-experiments"))
    cart_path = os.path.join(exp_dir, "custom-brain-analytic-v2.json")
    with open(cart_path, "w") as f:
        json.dump(carts, f)
    with open(cart_path) as f:
        loaded = json.load(f)
    for name, cart in loaded.items():
        print(name, weight_stats(cart))
    print("exhaustive float64:")
    for name, r in exhaustive(loaded).items():
        print(" ", name, r["passed"], "/", r["total"], "max_err", r["max_err"],
              "fail", r["first_fail"])
    print("router:")
    for row in router_test(loaded):
        print(" ", row)
    print("distill:", distillation_pack(exp_dir))
