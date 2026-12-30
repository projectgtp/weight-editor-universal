# Weight Editor Universal

Open any neural-network model file, let the tool **discover the
structure itself**, **decode what the weights mean** (how large a
number is, push or pull, what each layer does), and — when needed —
**edit a backup copy**. The original file is never overwritten, and
its hash is verified before and after.

Built for a large "Editor AI": one command produces a model brief
(structure, meaning, edit capability, activation/logit-lens,
known/unknown/risks) so an editor can decide with evidence. A hint
is not edit permission — the order is probe → backup-copy edit →
frozen exam.

**Safety rules everywhere:** edits go only to a new copy, with proof
the original hash is unchanged. Pickle in PyTorch/.npz files is
**never executed** (static analysis only). Anything uncertain is
honestly refused or skipped with a reason, never guessed.

## Quick start

```bash
pip install .                # or: pip install -r requirements.txt (numpy only)

# Full brief in one command (format auto-discovered)
weight-editor master MODEL --brief out.md --json out.json
# same thing without installing:
python3 weight_editor_cli.py master MODEL --brief out.md --json out.json

weight-editor inspect MODEL                       # structure only
weight-editor meaning MODEL --md meaning.md       # what the weights mean
weight-editor explain MODEL layers.0.gatew=-0.041
weight-editor explain MODEL layers.0.gatew=0.560
weight-editor diagnostic --old OLD --new NEW --md diag.md
weight-editor edit MODEL --recipe examples/recipe-example.json --out edited-MODEL
```

Edit recipe ops: `blend_toward` / `amplify` / `replace` (from a
source file), `scale`, `zero`; `select` is an fnmatch glob over
tensor names. Cross-format blending works too when name+shape match
(e.g. raw .bin source → ONNX target).

## Format matrix

Format is auto-discovered from magic/header bytes, not the file
extension (an ONNX file named `.bin` is still recognised).

| Format | Inspect | Meaning | Edit | Runtime (activation/lens) |
|---|---|---|---|---|
| safetensors single | ✅ | ✅ | ✅ exact | ✅ llama/qwen/mistral/gpt2/bert/phi/phi3/neox/MoE/CLIP naming, numpy, mmap lazy |
| safetensors sharded (index.json) | ✅ | ✅ | ✅ exact, copied shard set | ✅ same adapter |
| GGUF float/int | ✅ | ✅ | ✅ exact | ✅ llama/qwen2/qwen3 dense forward+lens, dequant-on-demand |
| GGUF Q4_0/1 Q5_0/1 Q8_0/1 Q2_K Q3_K Q4_K Q5_K Q6_K Q8_K IQ4_NL/XS | ✅ exact dequant | ✅ | ⚠️ lossy requant + error bound | ✅ same, dequant-on-demand |
| GGUF IQ2/IQ3/IQ1 grid | ✅ exact dequant | ✅ | ⚠️ lossy nearest-grid requant + error bound | ✅ same, dequant-on-demand |
| GGUF TQ1_0/TQ2_0/PTQ1_0 | ✅ exact dequant | ✅ | ⚠️ lossy trit requant + error bound | ✅ same, dequant-on-demand |
| GGUF unknown type | ⚠️ recognised | ❌ skip with reason | ❌ refuse | ❌ |
| CCAI (.ccai2, ChromaMind) | ✅ | ✅ | ✅ exact | ⚠️ needs torch + student model code (`WEIGHT_EDITOR_TINYAI_DIR`, see extras) |
| ONNX embedded/external-data | ✅ | ✅ | ✅ exact; external data → self-contained output | ✅ pure-numpy graph forward ~90 ops, unsupported op refused by name |
| ONNX external missing/STRING/COMPLEX/F8/INT4 | ✅ name/shape | ⚠️ skip | ❌ refuse | ❌ |
| raw .bin + sidecar manifest JSON | ✅ | ✅ | ✅ exact + manifest copy | ❌ |
| raw .bin without manifest | ❌ refuse (no guessing) | ❌ | ❌ | ❌ |
| .npz numeric/bool | ✅ | ✅ | ✅ exact, unedited entries byte-identical | ❌ |
| .npz object/string/complex | ✅ shape | ❌ skip | ❌ refuse, pickle never executed | ❌ |
| TFLite float constant | ✅ | ✅ | ✅ buffer patch exact | ❌ |
| TFLite quantized int8/uint8 | ✅ scale/zp | ✅ dequant read | ⚠️ lossy requant per-tensor/per-channel, scale/zp unchanged | ❌ |
| PyTorch .pt/.bin zip, exact mapping proof | ✅ | ✅ | ✅ storage patch exact | ❌ |
| PyTorch non-contiguous/tied/overlap/unknown | ⚠️ candidate map | ⚠️ skip | ❌ refuse with reason | ❌ |
| Legacy/malicious pickle | ⚠️ recognised-only | ❌ | ❌ never executed | ❌ |

Tokenizer (for text labels in the logit lens): HF `tokenizer.json`
(BPE/WordPiece/Unigram), `vocab.json`+`merges.txt`, SentencePiece
`.model`, GGUF metadata — auto-found next to the model. Without one,
labels are token-id-only (`<id:N>`), never guessed.

## What it reports

- **Structure:** layer/param/tensor/group counts, inferred roles
  (embedding/attention/mlp/norm/head), edit-capability table
  (exact/lossy/refuse with reasons).
- **Meaning decode:** per-tensor stats (mean/std/median/MAD/
  sparsity/outliers/kurtosis), SVD effective rank, dead channels,
  layer cosine, embedding/norm profiles, evidence-backed editor
  hints. One number's meaning = sign (push/pull) + magnitude
  (percentile/z within its tensor) + position + activation
  (contribution = w × a). Example from our student model: `-0.041`
  is a normal mild pull; `0.560` is an extreme outlier in a matrix
  but a normal volume knob in a norm tensor.
- **Runtime:** activation capture (residual/attn/mlp writes, gates,
  head patterns), logit lens (which layer decides), patching/
  ablation (CCAI research scripts). The HF adapter has **no
  param/seq cap** — mmap lazy loading, RAM-budget LRU cache +
  chunked streaming; the model's own context limit is honestly
  refused. BERT/Phi/Phi3/NeoX/MoE (Mixtral/Qwen top-k)/CLIP vision
  run; DeepSeek-MoE/SigLIP/yarn-rope are refused.
- **Diagnostic:** per-layer delta/cosine between two checkpoints,
  meaning changes, probe fail-point changes, evidence-backed
  curriculum hints (hints only, not orders).
- **Editor loop** (`weight_editor_loop.py`): rank candidates →
  auto recipe → backup-copy edit → probe exam → keep/reject verdict
  + ledger. Promotion never comes from a probe.
- **In-memory loop v2** (`weight_editor_loop_v2.py`, CLI `loop2`):
  edit in RAM → check immediately → on failure roll back to the
  snapshot and fix the recipe in place → repeat until the perfect
  criteria pass → save **once** at the end. No file writes inside
  the loop; if perfect is not reached, nothing is saved (unless
  `--save-best`, clearly labelled not perfect). v1.2.0: multi-target
  criteria + per-category regression floors, auto recipe search
  (`--search grid|coordinate`), and a held-out exam gate before
  saving (`--exam-gate`). Probe-perfect is not skill and never
  promotes a checkpoint.

## Hybrid brain extras

`extras/hybrid-brain/` — the "strong where needed" line: a **weight
compiler** (spec text → exact sparse weight network, verified
against held-out cases), analytic circuit cartridges, a knowledge
cartridge with paraphrase handling and safe fallback, a learned
router, and a reproducible open benchmark
(`python3 extras/hybrid-brain/run_benchmark.py`). Exact tasks are
done by circuits; general language stays the trained model's job.
See `extras/hybrid-brain/README.md`.

`extras/research-chromamind/` — ChromaMind brain-map research
scripts (layer-0 circuit, channel SAE, mapping atlas, feature-label
confidence). They need torch + the student model code, which is not
in this package; `check_deps.py` reports what is present/missing.
The core tool runs without them.

## Tests

```bash
python3 run_tests.py          # core test files, synthetic fixtures
python3 run_tests.py --all    # + optional activation test (needs torch/model)
python3 extras/hybrid-brain/test_weight_compiler.py
python3 extras/hybrid-brain/test_learned_router.py
```

## Honest limits

- Real-file proof (2026-12-28): HF tiny-random-Llama safetensors
  (1,032,272 params; inspect/meaning/master runtime/edit), a real
  `torch.save` .pt (static parse, storage-patch edit), and
  SmolLM2-135M-Instruct Q4_K_M GGUF (134,515,008 params, apache-2.0;
  inspect/edit + v1.2.0 runtime forward/lens/generate). Real HF
  sharded proof (2026-12-30): tiny-random-GPT2Model-sharded
  (3 shards, 64 tensors, 83,161 params; inspect/runtime/edit,
  original hash unchanged; random-weight test repo, local proof).
  Real ONNX YuNet runtime parity vs onnxruntime worst diff
  4.05e-06 (106 nodes, 53,121 params). Other formats are proven
  on synthetic fixtures + the student CCAI + a reference GGUF qwen2
  (630M inspect) + a real TFLite model (106,407 params).
- GGUF/TFLite quantized edits are **lossy** (dequant → edit →
  requant, with a reported error bound), never claimed exact.
  Requant uses weighted scale search (Q2_K RMSE −16.5% vs naive),
  but IQ encoding does not use an imatrix and is slow on large
  tensors; ggml-quantizer quality is not claimed. TFLite
  int16/int32 quant and INT4 edits are still refused.
- Runtime adapter: no cap, mmap/streaming, but activations are
  allocated whole (`seq × d`) and there is no KV cache, so large
  models are slow. DeepSeek-MoE/SigLIP/yarn-longrope refused.
  GGUF runtime: llama/qwen2/qwen3 dense only (MoE/gemma/phi3/
  deepseek refused), no KV cache. ONNX runtime: ~90 ops, Conv
  NCHW 4D only, LSTM/GRU/Loop/If/Attention refused by name.
  No TFLite runtime adapter yet. BERT/Phi/NeoX/MoE/CLIP
  proof is synthetic known-value; real-checkpoint torch parity is
  pending.
- No certain word/fact label for a single weight/neuron/feature.
  Feature-label confidence hints exist (activation held-out match
  12/12, causal only 4/12) — "code-leaning, confidence 0.60" is
  honest; "this channel = code" would be fake.
- No proof that direct edits create new skill: NLL improved but
  generation pass did not (frozen exam tied); a LoRA delta
  (training-like) reached only 1/12 on formula after 400 steps.
  A calculator overlay makes the *system* 12/12 while the *brain*
  stays 0/12 — two separate accounts. This tool is strong as a
  map/probe/diagnostic; training remains the lever for skill.

## Roman Bangla summary

Jekono model file khule structure nijei ber kore, weight er mane
decode kore, dorkar hole backup copy te edit kore — original
kokhono overwrite hoy na, hash verify hoy. Pickle kokhono execute
hoy na. Jeta nischit na, seta guess na kore honest refuse. Exact
kaj circuit diye, general kaj training diye — hybrid-i asol.

## License

MIT — see `LICENSE`. Third-party notices (ggml quant tables) are in
`NOTICE`; do not remove them.
