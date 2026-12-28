# Changelog

## 1.1.0 — unreleased

- Add: in-memory edit→check→fix loop v2 (`weight_editor_loop_v2.py`,
  CLI `loop2`): edit in RAM, check immediately, roll back + fix the
  recipe on failure, save once only when perfect criteria pass
  (`--save-best` saves best-so-far, labelled not perfect).
- Fix (bug-check round): NaN/Inf NLL metrics could report PERFECT;
  now refused. Edit/check exception rolls back to best snapshot.
  `--out` equal to source, non-finite `--tokemb-scale`, float
  `--max-iter`, and `--json`/`--md` overwriting model/source/out
  are refused.

## 1.0.1 — unreleased (self-maintenance round 1)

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
