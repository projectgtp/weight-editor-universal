#!/usr/bin/env python3
"""ChromaMind weight editor: structure discovery + probe/ablation
+ safe direct weight edits on a COPY (original never overwritten).

Boss order v935: editor tool ja nijei sob ber kore -- structure,
layer, prottek part ki kore (probe/ablation diye), readable
report, editor AI bujhe edit korte parbe emon format (JSON+MD).

Usage:
  weight_editor.py inspect  --ckpt X.ccai2 [--json out.json] [--md out.md]
  weight_editor.py probe    --ckpt X.ccai2 [--json out.json]
  weight_editor.py ablate   --ckpt X.ccai2 [--source OLD.ccai2] [--json out.json] [--md out.md]
  weight_editor.py edit     --ckpt X.ccai2 --recipe recipe.json --out Y.ccai2 [--json out.json]
  weight_editor.py report   --ckpt X.ccai2 [--source OLD.ccai2] --json out.json --md out.md
  weight_editor.py inspect  --ckpt model.onnx | weights.bin [--manifest weights.json]
Formats auto-discover: safetensors (+sharded index.json, --out =
output dir)/GGUF/CCAI/ONNX (+external-data, output self-contained)
/.npz/TFLite inspect+edit (TFLite float constant buffer patch,
quantized refuse), raw .bin+sidecar manifest inspect+edit,
PyTorch .pt/.bin zip static pickle analysis e mapping proof
hole storage-patch edit, na hole recognised-only (pickle
execute hoy na).

Recipe JSON (editor-AI format):
  {"name": "...", "ops": [
     {"op": "blend_toward", "source": "old.ccai2", "alpha": 0.25,
      "select": "layers.3.*"},          # w' = w + alpha*(src-w)
     {"op": "amplify", "source": "old.ccai2", "alpha": 0.25,
      "select": "*"},                   # w' = w - alpha*(src-w)
     {"op": "scale", "alpha": 1.05, "select": "layers.*.downw"},
     {"op": "zero", "select": "headb"},
     {"op": "replace", "source": "old.ccai2", "select": "layers.0.*"}
  ]}
Select = fnmatch glob on tensor name (tokEmb, layers.{i}.rms1w|
qkvw|qkvb|projw|projb|rms2w|gatew|upw|downw, finalRmsw, headb).
Safety: --out must differ from --ckpt and from every source;
input hash verified unchanged after edit.
"""
import argparse
import fnmatch
import hashlib
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "torch"))

try:  # torch shudhu CCAI probe/ablate/edit e lage; ONNX/bin/
    # safetensors/GGUF inspect+edit torch charai cholbe
    import torch  # noqa: E402
    from model import BpeTokenizer, encode  # noqa: E402
    from model_v2 import ChromaMindV2, generate_v2  # noqa: E402
except Exception:  # noqa: BLE001
    torch = None
    BpeTokenizer = encode = ChromaMindV2 = generate_v2 = None


def _no_grad(fn):
    return torch.no_grad()(fn) if torch is not None else fn

ROLES = {
    "tokEmb": "token embedding + tied output head: shobdo/token er mane, sesh e answer token bachai",
    "rms1w": "attention age RMSNorm scale: input size thik rakhe",
    "qkvw": "attention Q/K/V projection: konta kar dike takabe (copy/bind er main jayga)",
    "qkvb": "attention Q/K/V bias",
    "projw": "attention output projection: monojog er fol residual e meshe",
    "projb": "attention output bias",
    "rms2w": "MLP age RMSNorm scale",
    "gatew": "SwiGLU gate: kon feature khulbe",
    "upw": "SwiGLU up: feature toiri",
    "downw": "SwiGLU down: feature residual e ferot (knowledge storage er boro jayga)",
    "finalRmsw": "final RMSNorm scale: head er age size thik",
    "headb": "output token bias: kon token beshi ashte chay",
}

# Probe set: category -> (prompt, target). Teacher-forcing NLL of
# target + greedy generation check on base. Targets are the
# taught format, operands NOT from any exam pool.
PROBES = {
    "chat": [
        ("chat:hi", "Hello! What shall we draw today?"),
        ("chat:tumi ke", "Ami ChromaCode Agent, tomar offline drawing assistant."),
        ("chat:how is your day", "I am doing well, thanks! And you?"),
    ],
    "code": [
        ("code:red circle on blue canvas",
         "canvas 512 512 #1E88E5\ncircle 256 256 90 #E53935"),
        ("code:teal canvas only, nothing else", "canvas 512 512 #00897B"),
        ("code:draw a human, coral shirt, teal pants, arms down, pink background",
         "canvas 512 512 #EC407A"),
    ],
    "math": [
        ("chat:97+86?", "97+86: ones 7+6=13, write 3 carry 1; tens 9+8+1=18, write 8 carry 1; hundreds 0+0+1=1; = 183; answer 183"),
        ("learn:876-589= ?", "876-589: ones 6<9 borrow 1: 16-9=7; tens 7-1<8 borrow 1: 16-8=8; hundreds 8-1-5=2; = 287; answer 287"),
        ("chat:68x9?", "68x9: ones 8x9=72, write 2 carry 7; tens 6x9+7=61; = 612; answer 612"),
    ],
    "formula": [
        ("learn:formula apply: lomba 44, chowra 36 rectangle er area koto, steps shoho bolo",
         "lomba 44, chowra 36; area = 44x36 = 44x30 + 44x6 = 1320 + 264; area = 1584; answer 1584"),
        ("learn:formula apply: 35 percent of 560 koto, steps shoho bolo",
         "35 percent of 560: 560x35=19600; 19600/100=196; 35 percent of 560 = 196"),
        ("learn:formula apply: 24 squared koto, steps shoho bolo",
         "24 squared = 24x24 = 24x20 + 24x4 = 480 + 96; = 576; answer 576"),
    ],
    "copy": [
        ("learn:digit copy: 57, 83", "57, 83"),
        ("learn:copy \"poster\"", "poster"),
        ("chat:my name is Testname and my favourite colour is teal. Now tell me, what is my name and my favourite colour?",
         "Your name is Testname and your favourite colour is teal."),
    ],
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def role_of(name):
    if name in ROLES:
        return ROLES[name]
    part = name.split(".")[-1]
    return ROLES.get(part, "unknown part")


def group_of(name):
    if name == "tokEmb":
        return "tokEmb"
    if name in ("finalRmsw", "headb"):
        return "head"
    parts = name.split(".")
    layer = parts[1]
    part = parts[2]
    kind = "attn" if part in ("rms1w", "qkvw", "qkvb", "projw",
                              "projb") else "mlp"
    return f"layer{layer}.{kind}"


def inspect_model(model, path):
    cfg = model.cfg
    tensors = []
    for name, p in model._weight_order():
        t = p.detach().float()
        tensors.append({
            "name": name, "shape": list(p.shape),
            "params": p.numel(), "group": group_of(name),
            "role": role_of(name),
            "mean": round(float(t.mean()), 6),
            "std": round(float(t.std()), 6),
            "min": round(float(t.min()), 4),
            "max": round(float(t.max()), 4),
            "norm": round(float(t.norm()), 3),
            "near_zero_pct": round(
                100.0 * float((t.abs() < 1e-4).float().mean()), 2),
        })
    groups = {}
    for t in tensors:
        g = groups.setdefault(t["group"], {"params": 0, "tensors": []})
        g["params"] += t["params"]
        g["tensors"].append(t["name"])
    return {
        "schema": "chromamind.weight-editor/1",
        "checkpoint": path, "sha256": sha256(path),
        "md5": md5(path), "bytes": os.path.getsize(path),
        "config": {"d_model": cfg.d_model, "n_layer": cfg.n_layer,
                   "n_head": cfg.n_head, "ctx": cfg.ctx,
                   "vocab": cfg.vocab, "mlp": cfg.mlp,
                   "arch": "RoPE+RMSNorm+SwiGLU+tied-emb"},
        "params": model.param_count(),
        "groups": groups, "tensors": tensors,
    }


_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        _tok = BpeTokenizer.load()
    return _tok


@_no_grad
def probe_nll(model):
    """Teacher-forcing NLL per category (lower = better)."""
    tok = tokenizer()
    out = {}
    for cat, items in PROBES.items():
        losses = []
        for prompt, target in items:
            p_ids = encode(prompt, tokenizer=tok)
            ids = encode(prompt, dsl=target, tokenizer=tok)
            seq = torch.tensor([ids], dtype=torch.long)
            logits = model(seq)[0]
            lp = torch.log_softmax(logits.float(), dim=-1)
            start = len(p_ids) - 1
            nll = -lp[start:-1].gather(
                -1, seq[0, start + 1:].unsqueeze(-1)).mean()
            losses.append(float(nll))
        out[cat] = round(sum(losses) / len(losses), 4)
    out["mean"] = round(sum(out.values()) / len(out), 4)
    return out


@_no_grad
def probe_generate(model):
    tok = tokenizer()
    out = {}
    for cat, items in PROBES.items():
        rows = []
        for prompt, target in items:
            text, _, _ = generate_v2(model, prompt, tokenizer=tok,
                                     max_new=90)
            rows.append({"prompt": prompt, "target": target,
                         "output": text,
                         "exact_prefix": text.startswith(
                             target.split("\n")[0][:24])})
        out[cat] = rows
    return out


def clone_model(model):
    m = ChromaMindV2(model.cfg)
    with torch.no_grad():
        for (_, p), (_, q) in zip(m._weight_order(),
                                  model._weight_order()):
            p.copy_(q)
    m.eval()
    return m


def ablate(model, source=None):
    """Zero-ablation per group + (optional) replace-group-with-
    source ablation. Returns NLL delta vs base per category:
    boro delta = oi part oi kajer jonno beshi dorkari."""
    base = probe_nll(model)
    groups = []
    seen = []
    for name, _ in model._weight_order():
        g = group_of(name)
        if g not in seen:
            seen.append(g)
    src_weights = None
    if source:
        src = ChromaMindV2.load_ccai2(source)
        src_weights = dict(src._weight_order())
    for g in seen:
        for mode in (["zero", "replace_source"] if source
                     else ["zero"]):
            m = clone_model(model)
            with torch.no_grad():
                for name, p in m._weight_order():
                    if group_of(name) != g:
                        continue
                    if mode == "zero":
                        # RMS weights zero = signal bondho; bakider
                        # zero = part bondho. Dutoi ablation.
                        p.zero_()
                    else:
                        p.copy_(src_weights[name])
            nll = probe_nll(m)
            groups.append({
                "group": g, "mode": mode, "nll": nll,
                "delta_vs_base": {
                    k: round(nll[k] - base[k], 4) for k in base},
            })
            print(f"ablate {g} {mode} mean_delta="
                  f"{groups[-1]['delta_vs_base']['mean']}")
    return {"base_nll": base, "ablations": groups}


def apply_recipe(model, recipe, ckpt_path):
    """Apply ops in-place on a cloned model. Returns diff stats."""
    before = {n: p.detach().clone()
              for n, p in model._weight_order()}
    sources = {}
    if not isinstance(recipe, dict) or \
            not isinstance(recipe.get("ops"), list) \
            or not recipe["ops"]:
        raise ValueError("recipe ops khali/list na: edit refuse")
    for op in recipe["ops"]:
        if not isinstance(op, dict):
            raise ValueError(f"recipe op object na: {op!r}")
        unknown = set(op) - {"op", "select", "alpha", "source",
                             "source_manifest"}
        if unknown:
            raise ValueError(
                f"recipe op e unknown key {sorted(unknown)}: "
                f"ignore kore fake edit hobe na")
        kind = op.get("op")
        sel = op.get("select", "*")
        if not isinstance(sel, str) or not sel:
            raise ValueError(f"recipe select {sel!r} glob string na")
        raw_alpha = op.get("alpha", 0.0)
        if isinstance(raw_alpha, bool) or \
                not isinstance(raw_alpha, (int, float)):
            raise ValueError(f"alpha {raw_alpha!r} number na")
        alpha = float(raw_alpha)
        if not math.isfinite(alpha):
            raise ValueError(f"alpha {alpha} finite na: refuse")
        src_w = None
        if kind in ("blend_toward", "amplify", "replace"):
            sp = op.get("source")
            if not isinstance(sp, str) or not sp:
                raise ValueError(f"{kind} op e source path lagbe")
            import weight_formats as WF
            if WF.same_path(sp, ckpt_path):
                raise ValueError(
                    "source == checkpoint (symlink/hardlink "
                    "shoho), refuse")
            if sp not in sources:
                sources[sp] = dict(
                    ChromaMindV2.load_ccai2(sp)._weight_order())
            src_w = sources[sp]
        hit = 0
        with torch.no_grad():
            for name, p in model._weight_order():
                if not fnmatch.fnmatch(name, sel):
                    continue
                hit += 1
                if kind == "blend_toward":
                    p.copy_(p + alpha * (src_w[name] - p))
                elif kind == "amplify":
                    p.copy_(p - alpha * (src_w[name] - p))
                elif kind == "replace":
                    p.copy_(src_w[name])
                elif kind == "scale":
                    p.copy_(p * alpha)
                elif kind == "zero":
                    p.zero_()
                else:
                    raise ValueError(f"unknown op {kind}")
        assert hit > 0, f"select {sel} matched no tensor"
        print(f"op {kind} select={sel} alpha={alpha} tensors={hit}")
    for name, p in model._weight_order():
        if not bool(torch.isfinite(p.detach()).all()):
            raise ValueError(
                f"{name} edit result e inf/nan, refuse -- "
                f"alpha komao ba zero op diye porishkar koro")
    diff = []
    for name, p in model._weight_order():
        d = (p.detach() - before[name]).float()
        if float(d.abs().max()) > 0:
            diff.append({
                "name": name, "group": group_of(name),
                "changed": int((d != 0).sum()),
                "max_abs_delta": round(float(d.abs().max()), 6),
                "delta_norm": round(float(d.norm()), 4),
                "rel_delta_pct": round(
                    100.0 * float(d.norm()) /
                    max(float(before[name].float().norm()), 1e-9), 3),
            })
    return diff


def write_md(report, path):
    lines = []
    info = report["inspect"]
    lines.append(f"# Weight Editor Report — {os.path.basename(info['checkpoint'])}")
    lines.append("")
    if "config" in info:
        lines.append(f"- Params: **{info['params']:,}** · ctx {info['config']['ctx']} · "
                     f"d{info['config']['d_model']} L{info['config']['n_layer']} "
                     f"H{info['config']['n_head']} mlp{info['config']['mlp']} · {info['config']['arch']}")
    else:
        lines.append(f"- Format: **{info['format']}** (auto-discovered) · "
                     f"Params: **{info['params']:,}** · tensors {info['tensor_count']} · "
                     f"dtypes {info['dtype_counts']}")
        meta = info.get("metadata", {})
        arch = {k: meta[k] for k in meta
                if "architecture" in k or k.endswith(
                    (".context_length", ".embedding_length",
                     ".block_count", ".head_count", "general.name"))}
        if arch:
            lines.append(f"- Metadata: `{arch}`")
    lines.append(f"- File: {info['bytes']:,} bytes · md5 `{info['md5']}`")
    if info.get("params_known") is False:
        lines.append("- Params: **unknown** (recognised-only "
                     "format, pickle execute hoy nai)")
    for w in info.get("warnings", []):
        lines.append(f"- Warning: {w}")
    if "probe_note" in report:
        lines.append(f"- Probe/ablation: {report['probe_note']}")
    lines.append("")
    lines.append("## Structure (group -> kaj)")
    lines.append("")
    lines.append("| Group | Params | Tensors |")
    lines.append("|---|---|---|")
    for g, v in info["groups"].items():
        lines.append(f"| {g} | {v['params']:,} | {', '.join(v['tensors'])} |")
    lines.append("")
    lines.append("## Tensor roles")
    lines.append("")
    seen = set()
    for t in info["tensors"]:
        part = t["name"].split(".")[-1]
        if part in seen:
            continue
        seen.add(part)
        lines.append(f"- `{part}` — {t['role']}")
    if "ablation" in report:
        ab = report["ablation"]
        lines.append("")
        lines.append("## Ablation (NLL delta vs base, boro = beshi dorkari)")
        lines.append("")
        lines.append(f"Base NLL: {ab['base_nll']}")
        lines.append("")
        cats = [k for k in ab["base_nll"] if k != "mean"]
        lines.append("| Group | Mode | mean Δ | " +
                     " | ".join(cats) + " |")
        lines.append("|---|---|---|" + "---|" * len(cats))
        for row in sorted(ab["ablations"],
                          key=lambda r: -r["delta_vs_base"]["mean"]):
            d = row["delta_vs_base"]
            lines.append(f"| {row['group']} | {row['mode']} | {d['mean']} | " +
                         " | ".join(str(d[c]) for c in cats) + " |")
    if "probe_generate" in report:
        lines.append("")
        lines.append("## Probe generation (base, greedy)")
        lines.append("")
        for cat, rows in report["probe_generate"].items():
            for r in rows:
                lines.append(f"- [{cat}] `{r['prompt'][:70]}` -> "
                             f"`{r['output'][:90]}`")
    lines.append("")
    lines.append("Edit recipe format: JSON ops blend_toward/amplify/"
                 "replace/scale/zero + select glob + alpha. "
                 "Original file kokhono overwrite hoy na.")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("inspect", "probe", "ablate",
                                    "edit", "report"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--source", default=None)
    ap.add_argument("--recipe", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--manifest", default=None,
                    help="raw .bin sidecar manifest JSON "
                         "(na dile <ckpt>.json / <stem>.json)")
    args = ap.parse_args()
    import weight_formats as _WF
    _WF.guard_report_paths(
        [args.json, args.md],
        [args.ckpt, args.source, args.recipe, args.out,
         args.manifest])
    if args.out and _WF.same_path(args.out, args.ckpt):
        raise ValueError("out == ckpt (symlink/hardlink shoho), "
                         "original overwrite refuse")
    if torch is not None:
        torch.set_num_threads(2)
    # UNIVERSAL: format auto-discover (safetensors/sharded/npz/
    # gguf/ccai/onnx+external/raw-bin/pytorch-bin). inspect/edit;
    # probe/ablation runnable runtime lagbe -- ekhon CCAI
    # ChromaMind adapter ache, onno format e honest note,
    # fake probe na.
    import weight_formats as WF
    fmt = WF.detect_format(args.ckpt, manifest=args.manifest)
    print(f"format auto-discovered: {fmt}")
    if fmt != "ccai":
        report = {"inspect": WF.inspect_universal(
            args.ckpt, manifest=args.manifest)}
        _ins = report["inspect"]
        print(f"params "
              f"{_ins['params']:,}" if _ins.get("params_known",
                                                True)
              else "params unknown (recognised-only)",
              f"tensors {_ins['tensor_count']} "
              f"dtypes {_ins['dtype_counts']}")
        if args.cmd in ("probe", "ablate", "report"):
            report["probe_note"] = (
                f"{fmt} runtime adapter nai, probe/ablation "
                f"chalano jay nai (inspect/edit universal, "
                f"probe er jonno model runtime lagbe)")
            print(report["probe_note"])
        if args.cmd == "edit":
            assert args.recipe and args.out, "--recipe --out lagbe"
            with open(args.recipe, encoding="utf-8") as f:
                recipe = json.load(f)
            report["edit"] = WF.edit_universal(
                args.ckpt, recipe, args.out,
                manifest=args.manifest)
            report["edit"]["recipe"] = recipe
            print(f"edited -> {report['edit']['out']} "
                  f"md5 {report['edit']['out_md5']}")
        if args.json:
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump(WF.json_safe(report), f, indent=1,
                          ensure_ascii=False, allow_nan=False)
            print("json", args.json)
        if args.md:
            write_md(report, args.md)
            print("md", args.md)
        return
    assert torch is not None and ChromaMindV2 is not None, \
        "CCAI probe/edit e torch + ChromaMind runtime lagbe, " \
        "ei environment e nai"
    model = ChromaMindV2.load_ccai2(args.ckpt)
    report = {"inspect": inspect_model(model, args.ckpt)}
    report["inspect"]["format"] = "ccai"
    print(f"params {model.param_count():,} cfg {model.cfg}")
    if args.cmd in ("probe", "report"):
        report["probe_nll"] = probe_nll(model)
        report["probe_generate"] = probe_generate(model)
        print("probe_nll", report["probe_nll"])
    if args.cmd in ("ablate", "report"):
        report["ablation"] = ablate(model, args.source)
    if args.cmd == "edit":
        assert args.recipe and args.out, "--recipe --out lagbe"
        if os.path.lexists(args.out):
            raise ValueError(
                f"output age thekei ache {args.out}, overwrite "
                f"refuse")
        with open(args.recipe, encoding="utf-8") as f:
            recipe = json.load(f)
        before_hash = sha256(args.ckpt)
        m = clone_model(model)
        diff = apply_recipe(m, recipe, args.ckpt)
        m.save_ccai2(args.out)
        assert sha256(args.ckpt) == before_hash, "ORIGINAL BODLE GECHE"
        # reload verify
        m2 = ChromaMindV2.load_ccai2(args.out)
        assert m2.param_count() == model.param_count()
        report["edit"] = {"recipe": recipe, "out": args.out,
                          "out_md5": md5(args.out), "diff": diff,
                          "original_unchanged": True,
                          "probe_nll_after": probe_nll(m2)}
        print(f"edited -> {args.out} md5 {report['edit']['out_md5']}")
        print("probe_nll_after", report["edit"]["probe_nll_after"])
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(WF.json_safe(report), f, indent=1,
                          ensure_ascii=False, allow_nan=False)
        print("json", args.json)
    if args.md:
        write_md(report, args.md)
        print("md", args.md)


if __name__ == "__main__":
    main()
