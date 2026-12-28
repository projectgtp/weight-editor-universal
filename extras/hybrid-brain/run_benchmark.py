#!/usr/bin/env python3
"""Hybrid Brain open benchmark — one command, reproducible.

Usage: python3 run_benchmark.py [--seed N] [--samples N] [--out results.json]
Exact circuits + knowledge cartridge + weight compiler specs.
Trained-student baseline numbers are prior measured proof (labelled),
not re-run here (checkpoint not in package).
"""
import argparse, json, os, resource, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import custom_brain_big as big
import custom_knowledge_fix as know
import weight_compiler as wc

BASELINE = {
    "note": "Prior measured proof 2026-12-28, student checkpoint not in package",
    "student_params": 3056576,
    "student_arithmetic_48": "1/48",
    "circuit_arithmetic_48": "48/48",
    "student_general_5": "5/5",
    "circuit_general_5": "0/5",
    "circuit_algorithm_weights": 19378,
    "intelligence_per_parameter_exact_ratio": "~7900x circuit",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=777001)
    ap.add_argument("--samples", type=int, default=5000)
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    out = {"seed": a.seed, "samples": a.samples, "baseline_prior_proof": BASELINE}
    t0 = time.perf_counter(); c0 = time.process_time()
    carts = {n: getattr(big, "build_" + n)() for n in
             ["add6", "mul6", "sub6", "div6", "decimal_mul", "fraction_add",
              "algebra_linear", "rgb_hex", "copy32", "base_convert"]}
    tables = big.build_tables()
    out["circuit_tests"] = big.run_tests(carts, tables, seed=a.seed, samples=a.samples)
    out["circuit_wall_s"] = round(time.perf_counter() - t0, 3)
    out["circuit_cpu_s"] = round(time.process_time() - c0, 3)
    qs = [("bangladesh er rajdhani ki", "Dhaka"), ("pani mane ki", "water"),
          ("capital of france", "Paris"), ("red hex ki", "red hex #FF0000"),
          ("capital of atlantis", None), ("quantum gravity explain", None)]
    rows = []
    t0 = time.perf_counter()
    for q, exp in qs:
        ans = know.answer(q)
        got, conf, how = ans if isinstance(ans, tuple) else (ans, None, None)
        rows.append({"q": q, "expected": exp, "got": got,
                     "confidence": conf, "how": how, "pass": got == exp})
    out["knowledge"] = rows
    out["knowledge_pass"] = f"{sum(r['pass'] for r in rows)}/{len(rows)}"
    out["knowledge_wall_s"] = round(time.perf_counter() - t0, 4)
    # weight compiler: spec -> weights, exact verify
    t0 = time.perf_counter()
    specs = {
        "arith": "input a: int[0,999]\ninput b: int[0,999]\noutput prod = a * b\noutput big = max(a, b)\n",
        "percent": "input p: int[0,100]\ninput x: int[0,10000]\noutput y = p * x / 100\n",
        "leap": "input y: int[1900,2100]\noutput leap = (y % 4 == 0) * (y % 100 != 0) + (y % 400 == 0)\n",
    }
    comp = {}
    for name, spec in specs.items():
        try:
            net, parser = wc.compile_spec(spec, name)
            cases = wc.random_cases(net, 400, a.seed)
            ok, total, _ = wc.verify(net, parser, cases)
            comp[name] = {"pass": f"{ok}/{total}", "units": net["units"],
                          "nonzero_weights": net["nonzero_weights"]}
        except Exception as e:
            comp[name] = {"error": str(e)}
    out["weight_compiler"] = comp
    out["compiler_wall_s"] = round(time.perf_counter() - t0, 3)
    out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))
    print(f"\nWrote {a.out}")

if __name__ == "__main__":
    main()
