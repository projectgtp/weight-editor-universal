# Hybrid Brain extras

"Strong where needed": exact tasks by analytic circuit, general
language by the trained model, a router between them.

- `weight_compiler.py` — spec text -> exact sparse weight network
  (range analysis, layer scheduling, held-out exact verification).
  Standard library only.
- `custom_brain_v2.py` / `custom_brain_big.py` — analytic circuit
  cartridges (arithmetic, decimal/fraction/algebra/hex/base,
  copy, tables). numpy.
- `custom_knowledge.py` / `custom_knowledge_fix.py` — knowledge
  cartridge with synonym/paraphrase handling; unknown questions
  fall back, never silent-wrong. Standard library only.
- `dsl_validity_circuit.py` — DSL validator/repair safety net.
- `learned_router.py` — small learned router with hard-rule
  overrides and confidence fallback. numpy.
- `run_benchmark.py` — reproducible open benchmark, one command:
  `python3 run_benchmark.py` (fixed seed, no network, no training).

Tests: `test_weight_compiler.py`, `test_learned_router.py`.

Honest label: circuit/knowledge output is *system* performance,
not trained-brain skill. Outside its specification a circuit must
fall back. No general-intelligence claim.
