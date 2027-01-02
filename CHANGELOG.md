# Changelog

## Unreleased (maintenance 2026-12-31 + 2027-01-01 + 2027-01-02)

- Fix (2027-01-02): `runtime --json MODEL` overwrote the original
  model with the JSON report and exited 0 — the ONNX/GGUF/HF
  runtime mains had no report-path guard, and `loop2`'s guard was
  abspath-only (symlink bypass). All now use the shared
  symlink/hardlink guard. Also `--json X --md X` silently let the
  second report erase the first; duplicate report outputs are now
  refused. Regression in `test_packaging.py` (now 6/6).

- Fix: `pyproject.toml` py-modules missed `weight_editor_loop_v2`,
  `weight_runtime_gguf`, `weight_runtime_onnx` — a pip-installed
  CLI crashed on `runtime`/`loop2` with ModuleNotFoundError while
  repo tests all passed. Added `test_packaging.py` regression
  (wired into `run_tests.py`) so a new module can never ship
  unpackaged again.
- Fix (2027-01-01): CLI `--version` said 1.1.0 while the package
  was 1.2.0; version-sync regression added to `test_packaging.py`.
- Fix (2027-01-01): a subcommand with no model/args printed help
  and exited 0, so scripts/CI read a wrong command as success;
  missing-arg now exits 2 (`--help` still 0), regression-tested.
- Docs (2027-01-01): 1.1.0/1.0.1 changelog headings said
  "unreleased" although both shipped 2026-12-28; dates corrected.

## 1.2.0 — 2026-12-30 (maintenance round 2)

- Add: GGUF runtime (`weight_runtime_gguf.py`): llama/qwen2/qwen3
  dense forward + logit lens + greedy generate, dequant-on-demand
  mmap/LRU; MoE/other arch refused by name. Real SmolLM2-135M
  Q4_K_M proof.
- Add: ONNX runtime (`weight_runtime_onnx.py`): pure-numpy graph
  forward (~90 ops), external-data initializers; unsupported
  op/domain refused by node name before running. Real YuNet
  parity vs onnxruntime worst diff 4.05e-06.
- Add: CLI `runtime MODEL`; master brief wires GGUF/ONNX runtime.
- Fix: ONNX ModelProto field mapping was legacy-fixture wrong
  (opset/producer/graph input-output); real mapping now parsed,
  legacy fixtures still recognised.
- Add: real sharded HF proof (tiny-random-GPT2Model-sharded,
  3 shards/64 tensors/83,161 params, inspect/runtime/edit).
- Upgrade: in-memory loop v2 multi-target + per-category
  regression floors, auto recipe search (grid/coordinate,
  in-memory rollback), held-out exam gate before save.
- Fix (deep fuzz 159 cases + 1,100 mutations): symlink/hardlink
  `--out`/report paths could overwrite the original; existing
  `--out` clobber; silent inf/NaN/wrap weights; recipe `mask`
  key silently ignored; overlapping/duplicate tensor edit;
  corrupt safetensors/GGUF/CCAI headers; int64 params overflow;
  NaN stats / invalid JSON; tracebacks. All refused cleanly now.
  Behaviour change: existing `--out` is refused (new name needed).

## 1.1.0 — 2026-12-28

- Add: in-memory edit→check→fix loop v2 (`weight_editor_loop_v2.py`,
  CLI `loop2`): edit in RAM, check immediately, roll back + fix the
  recipe on failure, save once only when perfect criteria pass
  (`--save-best` saves best-so-far, labelled not perfect).
- Fix (bug-check round): NaN/Inf NLL metrics could report PERFECT;
  now refused. Edit/check exception rolls back to best snapshot.
  `--out` equal to source, non-finite `--tokemb-scale`, float
  `--max-iter`, and `--json`/`--md` overwriting model/source/out
  are refused.

## 1.0.1 — 2026-12-28 (self-maintenance round 1)

- Fix: recipe alpha inf/nan silently wrote inf weights; now refused.
- Fix: empty recipe ops wrote a silent copy; now refused.
- Fix: explain inf/nan value gave nonsense percentile; now refused.
- Fix: CLI errors printed full tracebacks; now one-line `error: ...`
  (set `WEIGHT_EDITOR_DEBUG=1` for traceback).

## 1.0.0 — 2026-12-28

First release-ready package.

- Universal inspect / meaning-decode / backup-copy edit for
  safetensors (single + sharded), GGUF (float/int exact; legacy/K/
  IQ4/IQ-grid/TQ lossy requant with error bounds), ONNX
  (embedded + external-data), raw .bin + manifest, .npz, TFLite
  (float exact; int8/uint8 quant lossy), PyTorch .pt/.bin
  (static parse, storage-patch edit, pickle never executed), CCAI.
- Master brief, checkpoint diagnostic, editor loop with
  keep/reject ledger, tokenizer adapters, HF runtime adapter
  (llama/qwen/mistral/gpt2/bert/phi/phi3/neox/MoE/CLIP, mmap
  lazy, no param/seq cap).
- Hybrid-brain extras: weight compiler (spec -> exact sparse
  weights), analytic circuits, knowledge cartridge, learned
  router, open benchmark.
- pip-installable CLI (`weight-editor`), CI, English README.

Known limits are listed honestly in README "Honest limits".
