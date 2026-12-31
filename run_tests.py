#!/usr/bin/env python3
"""Ek command e sob core test: python3 run_tests.py [--all]

Core test gula numpy-only, synthetic fixture diye chole, kono
model file lage na. --all dile extras/research-chromamind er
test_weight_activation.py o try hobe — seta torch + ChromaMind
model code lage (package e nai, extras README dekho),
na thakle SKIP bole, fail na.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CORE = [
    "test_weight_editor_universal.py",
    "test_weight_editor_bin_onnx.py",
    "test_weight_editor_npz_shard.py",
    "test_weight_editor_tflite_pt.py",
    "test_weight_editor_gguf_quant.py",
    "test_weight_editor_fix_quant.py",
    "test_weight_meaning.py",
    "test_weight_master.py",
    "test_weight_editor_loop.py",
    "test_weight_editor_loop_v2.py",
    "test_weight_diagnostic.py",
    "test_weight_runtime_hf.py",
    "test_weight_runtime_gguf_onnx.py",
    "test_weight_tokenizer.py",
    "test_packaging.py",
]
OPTIONAL = [os.path.join("extras", "research-chromamind",
                         "test_weight_activation.py")]


def run_one(name):
    print(f"\n=== {name} ===", flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, name)],
                       cwd=HERE)
    return r.returncode == 0


def main():
    tests = list(CORE)
    if "--all" in sys.argv[1:]:
        _tinyai = os.environ.get("WEIGHT_EDITOR_TINYAI_DIR",
                                 os.path.dirname(HERE))
        for _p in (_tinyai, os.path.join(_tinyai, "torch")):
            sys.path.insert(0, _p)
        try:
            import torch  # noqa: F401
            import model_v2  # noqa: F401
            tests += OPTIONAL
        except Exception as e:  # noqa: BLE001
            print(f"SKIP {OPTIONAL[0]}: torch/student model code "
                  f"nai ({type(e).__name__})")
    results = {t: run_one(t) for t in tests}
    print("\n=== SUMMARY ===")
    for t, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {t}")
    passed = sum(results.values())
    print(f"{passed}/{len(results)} test file PASS")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
