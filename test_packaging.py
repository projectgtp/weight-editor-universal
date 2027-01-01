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

    # CLI __version__ ar pyproject version ek thakte hobe
    # (2027-01-01 maintenance: CLI 1.1.0 bolto, package 1.2.0 chilo)
    pv = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    cv = re.search(r'^__version__\s*=\s*"([^"]+)"', cli, re.M)
    assert pv and cv and pv.group(1) == cv.group(1), \
        f"version mismatch: pyproject={pv and pv.group(1)} " \
        f"cli={cv and cv.group(1)}"
    print(f"PASS CLI version == pyproject version ({pv.group(1)})")

    # Model chara subcommand rc=2, --help rc=0 (script/CI bhul
    # command ke success mone korbe na)
    import contextlib
    import io
    sys.path.insert(0, HERE)
    import weight_editor_cli as cli_mod
    for cmd in ("inspect", "meaning", "explain", "master",
                "diagnostic", "edit", "runtime", "loop2"):
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            rc = cli_mod.main([cmd])
        assert rc == 2, f"{cmd} model chara rc={rc}, 2 chai"
    with contextlib.redirect_stdout(io.StringIO()):
        assert cli_mod.main(["inspect", "--help"]) == 0
        assert cli_mod.main(["--help"]) == 0
    print("PASS model chara subcommand rc=2, --help rc=0")
    print("\nALL PASS 5/5")
    return 0


if __name__ == "__main__":
    sys.exit(main())
