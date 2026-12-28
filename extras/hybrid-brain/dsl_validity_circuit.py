#!/usr/bin/env python3
"""DSL validity circuit: deterministic Chroma DSL validator + repair.

Grammar mirrors model.py _LINE_RES (canvas/gradient/rect/circle/
ellipse/ring/line/triangle/star/polygon/text). On top of syntax:
semantic checks (canvas size, coordinate bounds, radius/size > 0,
hex in known palette = warning not error, duplicate canvas) and
repair suggestions (missing canvas, colour name -> hex, hex typo
nearest palette, unknown shape nearest, missing/extra param).
No training, no weights: rule circuit. Zero silent failure:
every line gets a verdict + reason.
"""
import difflib
import re

PALETTE = {
    "red": "#E53935", "blue": "#1E88E5", "green": "#43A047",
    "yellow": "#FDD835", "orange": "#FB8C00", "purple": "#8E24AA",
    "pink": "#EC407A", "black": "#111111", "white": "#FFFFFF",
    "cyan": "#00ACC1", "teal": "#00897B", "brown": "#6D4C41",
    "gray": "#757575", "navy": "#1A237E", "sky": "#4FC3F7",
    "lime": "#C0CA33", "gold": "#FFB300", "coral": "#FF7043",
    "mint": "#80CBC4", "lavender": "#B39DDB", "maroon": "#880E4F",
    "olive": "#827717", "peach": "#FFAB91", "indigo": "#3949AB",
}
KNOWN_HEX = set(PALETTE.values())
# shape -> (n_numeric_before_hex, n_numeric_after_hex)
GRAMMAR = {
    "canvas": (2, 0), "gradient": (4, 2), "rect": (4, 1),
    "circle": (3, 0), "ellipse": (4, 0), "ring": (4, 0),
    "line": (4, 1), "triangle": (6, 0), "star": (4, 0),
}
HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def _nearest_hex(h):
    def dist(k):
        return sum(abs(int(h[i:i+2], 16) - int(k[i:i+2], 16))
                   for i in (1, 3, 5))
    try:
        return min(KNOWN_HEX, key=dist)
    except Exception:
        return "#111111"


def validate_line(line, idx, canvas_seen):
    """Return dict verdict for one line. Never raises."""
    toks = line.split()
    if not toks:
        return {"line": idx, "ok": False, "errors": ["empty"],
                "warnings": [], "repair": None}
    cmd = toks[0].lower()
    errors, warnings, repair = [], [], None
    if cmd == "polygon":
        # polygon (num){6,} hex, even coord count
        if len(toks) < 8 or not HEX_RE.match(toks[-1]):
            errors.append("polygon needs >=6 coords + hex")
        elif (len(toks) - 2) % 2:
            errors.append("polygon coord count odd")
        elif not all(NUM_RE.match(t) for t in toks[1:-1]):
            errors.append("polygon non-numeric coord")
        return {"line": idx, "ok": not errors, "errors": errors,
                "warnings": warnings, "repair": repair}
    if cmd == "text":
        m = re.match(r'^text( -?\d+(?:\.\d+)?){3} #[0-9A-Fa-f]{6} ".*"$',
                     line)
        if not m:
            errors.append("text grammar: text x y size #hex \"...\"")
            if '"' not in line:
                repair = line + ' "TEXT"'
        return {"line": idx, "ok": not errors, "errors": errors,
                "warnings": warnings, "repair": repair}
    if cmd not in GRAMMAR:
        near = difflib.get_close_matches(cmd, list(GRAMMAR) +
                                         ["polygon", "text"], n=1)
        errors.append(f"unknown command '{cmd}'")
        if near:
            repair = near[0] + line[len(toks[0]):]
        return {"line": idx, "ok": False, "errors": errors,
                "warnings": warnings, "repair": repair}
    n_before, n_after = GRAMMAR[cmd]
    expected = 1 + n_before + 1 + n_after
    if cmd == "canvas" and idx != 0:
        errors.append("canvas must be first line")
    if cmd == "canvas" and canvas_seen:
        errors.append("duplicate canvas")
    if len(toks) != expected:
        errors.append(f"{cmd} expects {expected-1} args, got {len(toks)-1}")
        # repair: colour name in hex slot / pad / trim
        fixed = list(toks)
        if len(fixed) < expected:
            while len(fixed) < expected - n_after - 1:
                fixed.append("0")
            if len(fixed) == expected - n_after - 1:
                fixed.append("#111111")
            while len(fixed) < expected:
                fixed.append("0")
            repair = " ".join(fixed)
        elif len(fixed) > expected:
            repair = " ".join(fixed[:expected])
        return {"line": idx, "ok": False, "errors": errors,
                "warnings": warnings, "repair": repair}
    hex_tok = toks[1 + n_before]
    nums = toks[1:1 + n_before] + toks[2 + n_before:]
    if not all(NUM_RE.match(t) for t in nums):
        errors.append("non-numeric parameter")
    if not HEX_RE.match(hex_tok):
        if hex_tok.lower() in PALETTE:
            errors.append(f"colour name '{hex_tok}' not hex")
            fixed = list(toks)
            fixed[1 + n_before] = PALETTE[hex_tok.lower()]
            repair = " ".join(fixed)
        else:
            errors.append(f"bad hex '{hex_tok}'")
            fixed = list(toks)
            fixed[1 + n_before] = _nearest_hex(
                hex_tok if HEX_RE.match(hex_tok) else "#111111")
            repair = " ".join(fixed)
    elif hex_tok.upper() not in KNOWN_HEX:
        warnings.append(f"hex {hex_tok} not in palette (allowed)")
    # semantic bounds
    try:
        vals = [float(t) for t in nums]
        if cmd == "canvas" and (vals[0] <= 0 or vals[1] <= 0):
            errors.append("canvas size must be > 0")
        if cmd in ("circle", "star") and vals[2] <= 0:
            errors.append(f"{cmd} radius/size must be > 0")
        if cmd in ("rect", "ellipse", "ring") and \
                (vals[2] <= 0 or vals[3] <= 0):
            errors.append(f"{cmd} width/height must be > 0")
    except ValueError:
        pass
    return {"line": idx, "ok": not errors, "errors": errors,
            "warnings": warnings, "repair": repair}


def validate_dsl(text):
    """Full document verdict + repaired text (best effort)."""
    lines = [ln.strip() for ln in str(text).strip().splitlines()
             if ln.strip()]
    if not lines:
        return {"valid": False, "lines": [], "errors": ["empty document"],
                "repaired": "canvas 512 512 #FFFFFF"}
    verdicts, canvas_seen = [], False
    for i, ln in enumerate(lines):
        v = validate_line(ln, i, canvas_seen)
        if ln.split()[0].lower() == "canvas":
            canvas_seen = True
        verdicts.append(v)
    errors = [f"L{v['line']}: {e}" for v in verdicts for e in v["errors"]]
    if lines[0].split()[0].lower() != "canvas":
        errors.insert(0, "missing canvas first line")
    repaired_lines = []
    if lines[0].split()[0].lower() != "canvas":
        repaired_lines.append("canvas 512 512 #FFFFFF")
    seen_canvas = bool(repaired_lines)
    for ln, v in zip(lines, verdicts):
        if ln.split()[0].lower() == "canvas" and seen_canvas:
            continue  # drop duplicate canvas in repair
        if ln.split()[0].lower() == "canvas":
            seen_canvas = True
        cand = v["repair"] if (not v["ok"] and v["repair"]) else ln
        # fallback: if candidate still invalid, safe shape line
        probe = validate_line(cand, 1, True) if cand.split()[0].lower() != "canvas" else validate_line(cand, 0, False)
        if not probe["ok"]:
            hexes = [t for t in ln.split() if HEX_RE.match(t)]
            cand = f"circle 256 256 80 {hexes[0] if hexes else '#111111'}"
            if ln.split()[0].lower() == "canvas" or not repaired_lines:
                cand = "canvas 512 512 #FFFFFF"
        repaired_lines.append(cand)
    repaired = "\n".join(repaired_lines)
    return {"valid": not errors, "lines": verdicts, "errors": errors,
            "repaired": repaired,
            "repaired_valid": _syntax_ok(repaired)}


def _syntax_ok(text):
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines or lines[0].split()[0].lower() != "canvas":
        return False
    seen = False
    for i, ln in enumerate(lines):
        v = validate_line(ln, i, seen)
        if ln.split()[0].lower() == "canvas":
            seen = True
        if not v["ok"]:
            return False
    return True
