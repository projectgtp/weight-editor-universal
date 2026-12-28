#!/usr/bin/env python3
"""Research extra dependency check — ki ache, ki nai, exact.

Core tool er jonno egula lage na. Exit 0 = sob ache, 1 = kichu nai.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
TINYAI = os.environ.get("WEIGHT_EDITOR_TINYAI_DIR",
                        os.path.dirname(PKG))
for p in (HERE, PKG, TINYAI, os.path.join(TINYAI, "torch")):
    sys.path.insert(0, p)

CHECKS = [
    ("torch", "pip install -r requirements-research.txt"),
    ("model", "ChromaMind model.py — WEIGHT_EDITOR_TINYAI_DIR set koro"),
    ("model_v2", "ChromaMind model_v2.py — WEIGHT_EDITOR_TINYAI_DIR set koro"),
    ("weight_activation", "core package root e thakar kotha"),
    ("weight_editor", "core package root e thakar kotha"),
]


def main():
    print(f"package root: {PKG}")
    print(f"tinyai dir:   {TINYAI} "
          f"({'env theke' if 'WEIGHT_EDITOR_TINYAI_DIR' in os.environ else 'default guess'})")
    missing = 0
    for name, hint in CHECKS:
        ok = importlib.util.find_spec(name) is not None
        print(f"{'OK  ' if ok else 'NAI '} {name}"
              + ("" if ok else f"  -> {hint}"))
        missing += 0 if ok else 1
    if missing:
        print(f"\n{missing} ta dependency nai — research extra cholbe na, "
              "core tool thik ache.")
        return 1
    print("\nSob dependency ache — research extra chalano jabe.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
