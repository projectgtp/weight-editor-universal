# Contributing

Thanks for helping. Ground rules, in order:

1. **Originals are sacred.** Any edit path must write a new file
   and verify the source hash is unchanged. Never add an
   overwrite-in-place option.
2. **Never execute pickle.** PyTorch/.npz handling stays static
   analysis. A malicious-pickle fixture must not run.
3. **Honest refusal beats guessing.** If a format variant cannot
   be edited exactly, either label it lossy with an error bound
   or refuse with a reason. No fake probes, no fake labels.
4. **Tests first.** `python3 run_tests.py` must pass; new format
   support needs a synthetic fixture test, and real-file proof is
   labelled as such (synthetic proof is never claimed as real).
5. Keep the core numpy-only. Heavy/optional dependencies belong
   in `extras/` with their dependency stated in that folder's
   README.

Run the full suite before opening a PR:

```bash
pip install numpy
python3 run_tests.py
python3 extras/hybrid-brain/test_weight_compiler.py
python3 extras/hybrid-brain/test_learned_router.py
```
