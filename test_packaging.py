#!/usr/bin/env python3
"""Packaging regression: pyproject py-modules e sob runtime module thakte hobe.

2026-12-31 maintenance e dhora: weight_editor_loop_v2,
weight_runtime_gguf, weight_runtime_onnx py-modules e chilo na —
pip install kora CLI te `runtime`/`loop2` ModuleNotFound dito,
kintu repo theke chalale sob test PASS korto. Ei test sei fank bondho rakhe.
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    with open(os.path.join(HERE, "pyproject.toml"), encoding="utf-8") as f:
        text = f.read()
    m = re.search(r"py-modules\s*=\s*\[(.*?)\]", text, re.S)
    assert m, "py-modules list pyproject.toml e nai"
    listed = set(re.findall(r'"([^"]+)"', m.group(1)))

    # Repo root er sob non-test weight_*/gguf_* module package e thaka chai
    on_disk = set()
    for path in glob.glob(os.path.join(HERE, "*.py")):
        name = os.path.splitext(os.path.basename(path))[0]
        if name.startswith("test_") or name == "run_tests":
            continue
        on_disk.add(name)

    missing = sorted(on_disk - listed)
    assert not missing, f"py-modules e nai: {missing}"
    print(f"PASS py-modules sob {len(on_disk)} module cover kore")

    # Listed module gula asole file hisebe ache kina
    ghost = sorted(n for n in listed if not os.path.isfile(
        os.path.join(HERE, n + ".py")))
    assert not ghost, f"py-modules e ache kintu file nai: {ghost}"
    print("PASS py-modules er prottek entryr file ache")

    # CLI jeshob module import kore segulao listed thakte hobe
    with open(os.path.join(HERE, "weight_editor_cli.py"),
              encoding="utf-8") as f:
        cli = f.read()
    imported = set(re.findall(
        r"^\s*(?:import|from)\s+((?:weight|gguf)_\w+)", cli, re.M))
    unlisted = sorted(imported - listed)
    assert not unlisted, f"CLI import kore kintu package e nai: {unlisted}"
    print(f"PASS CLI import kora {len(imported)} module package e ache")
    print("\nALL PASS 3/3")
    return 0


if __name__ == "__main__":
    sys.exit(main())
