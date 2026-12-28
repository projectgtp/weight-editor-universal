# Optional extra: ChromaMind research scripts

Egula **core tool na** — ChromaMind student brain-map research
record (Layer0 circuit, SAE channel, hex channel, L2 steering,
mapping atlas, feature-label confidence + LoRA-delta skill
test, fake/overlay assist test, activation test). Core package numpy-only; egula chalate extra
dependency lage, na thakle core tool er kichu hoy na.

## Dependency exact

- `torch` (CPU) — `requirements-research.txt` dekho
- ChromaMind student code: `model.py` + `model_v2.py`
  (**package e nai**, licence/origin er jonno alada rakha)
- Student backup checkpoint, jemon
  `weight-editor-experiments/backup-base-v943-step3000.ccai2`
  (script er default BASE path; nijer copy thakle path bodlao)
- Core package root er `weight_activation.py` / `weight_editor.py`
  (path bootstrap nijei package root khuje ney)

Student code jekhane ache sei folder ta env diye bolo:

```bash
export WEIGHT_EDITOR_TINYAI_DIR=/path/to/tinyai   # model.py/model_v2.py ekhane
python3 check_deps.py        # ki ache / ki nai exact bole
python3 weight_layer0_circuit.py --help
```

`WEIGHT_EDITOR_TINYAI_DIR` na dile package er parent folder dhore
ney — beshirbhag jaygay seta vul hobe, tai check_deps age chalao.
Dependency na thakle script import error dibe; seta core tool er
fail na, extra ta tokhon cholbe na — honest kotha.
