#!/usr/bin/env python3
"""Learned router test: route accuracy / silent-wrong / fallback."""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import learned_router as LR

def main():
    out = LR.main()
    h = out["test_hybrid"]
    assert h["silent_wrong"] == 0, h["errors"]
    assert h["accuracy"] >= out["test_rule_only"]["accuracy"]
    assert out["val"]["silent_wrong"] == 0
    print("PASS learned_router",
          f"test {h['correct']}/{h['n']} acc {h['accuracy']}",
          f"silent {h['silent_wrong']} fallback {h['fallback']}",
          f"tau {out['tau_spec']} params {out['params']}")

if __name__ == "__main__":
    main()
