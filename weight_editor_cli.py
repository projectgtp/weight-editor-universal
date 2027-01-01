#!/usr/bin/env python3
"""Weight Editor Universal — single CLI entry point.

Subcommands (extra flags pass through to the module):
  inspect    MODEL [--manifest M.json] [--json out.json] [--md out.md]
  meaning    MODEL [--json out.json] [--md out.md] [--explain T=V ...]
  explain    MODEL TENSOR=VALUE [TENSOR=VALUE ...]
  master     MODEL [--brief out.md] [--json out.json] [--no-runtime]
                   [--manifest M.json] [--explain T=V ...]
  diagnostic --old OLD --new NEW [--json out.json] [--md out.md]
                   [--no-activation]
  edit       MODEL --recipe recipe.json --out NEWFILE
                   [--source OLD] [--manifest M.json]
                   [--json out.json] [--md out.md]
  runtime    MODEL [--ids 1,2,3] [--generate N] [--json out.json]
                   (GGUF llama/qwen dequant forward+logit lens,
                   ONNX graph forward, safetensors HF runtime;
                   format magic diye chena hoy)
  loop2      --model COPY.ccai2 --source OLDER.ccai2
                   --out NEWFILE [--alpha-start 0.6]
                   [--max-iter 8] [--save-best]
                   [--json out.json] [--md out.md]
                   (in-memory edit->check->fix loop, seshe
                   ekbar save; loop er bhetore file write nai)

Safety: inspect/meaning/explain/master/diagnostic are read-only
(original hash verified unchanged). edit always writes a NEW file;
--out must differ from the model and every recipe source. Pickle
in PyTorch/.npz files is never executed.

Examples:
  python3 weight_editor_cli.py master model.safetensors --brief out.md
  python3 weight_editor_cli.py explain student.ccai2 layers.0.gatew=-0.041
  python3 weight_editor_cli.py edit model.gguf --recipe r.json --out edited.gguf
"""
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

__version__ = "1.2.0"
HELP = __doc__


def _need_model(cmd, rest):
    """(model, extra) ba int exit code: --help e 0, model na dile 2.

    Age model chara subcommand o rc=0 dito — script/CI te bhul
    command success mone hoto. Ekhon missing-arg rc=2 (unknown
    subcommand / explain-spec-missing er motoi).
    """
    if rest and rest[0] in ("-h", "--help"):
        print(HELP)
        return 0
    if not rest:
        print(f"error: {cmd} er jonno MODEL lagbe\n", file=sys.stderr)
        print(HELP, file=sys.stderr)
        return 2
    return rest[0], rest[1:]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("--version", "-V", "version"):
        print(f"weight-editor {__version__}")
        return 0
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(HELP)
        return 0
    cmd, rest = argv[0], argv[1:]

    if cmd in ("inspect", "edit"):
        got = _need_model(cmd, rest)
        if isinstance(got, int):
            return got
        model, extra = got
        import weight_editor
        sys.argv = ["weight_editor.py", cmd, "--ckpt", model] + extra
        weight_editor.main()
        return 0

    if cmd == "meaning":
        got = _need_model(cmd, rest)
        if isinstance(got, int):
            return got
        model, extra = got
        import weight_meaning
        sys.argv = ["weight_meaning.py", "--ckpt", model] + extra
        weight_meaning.main()
        return 0

    if cmd == "explain":
        got = _need_model(cmd, rest)
        if isinstance(got, int):
            return got
        model, specs = got
        if not specs:
            print("explain: TENSOR=VALUE lagbe, jemon "
                  "layers.0.gatew=-0.041", file=sys.stderr)
            return 2
        import weight_meaning
        args = ["weight_meaning.py", "--ckpt", model]
        for spec in specs:
            args += ["--explain", spec]
        sys.argv = args
        weight_meaning.main()
        return 0

    if cmd == "master":
        got = _need_model(cmd, rest)
        if isinstance(got, int):
            return got
        model, extra = got
        import weight_master
        sys.argv = ["weight_master.py", model] + extra
        weight_master.main()
        return 0

    if cmd == "diagnostic":
        if rest and rest[0] in ("-h", "--help"):
            print(HELP)
            return 0
        if not rest:
            print("error: diagnostic er jonno --old OLD --new NEW "
                  "lagbe\n", file=sys.stderr)
            print(HELP, file=sys.stderr)
            return 2
        import weight_diagnostic
        sys.argv = ["weight_diagnostic.py"] + rest
        return weight_diagnostic.main() or 0

    if cmd == "runtime":
        got = _need_model(cmd, rest)
        if isinstance(got, int):
            return got
        model, extra = got
        # format magic diye: GGUF / safetensors / ONNX protobuf
        with open(model, "rb") as f:
            head = f.read(16)
        if head[:4] == b"GGUF":
            import weight_runtime_gguf as RG
            sys.argv = ["weight_runtime_gguf.py",
                        "--ckpt", model] + extra
            return RG.main()
        is_st = False
        if len(head) >= 9:
            hlen = struct.unpack("<Q", head[:8])[0]
            is_st = 1 < hlen < (1 << 28) and head[8:9] == b"{"
        if is_st or os.path.isdir(model):
            import weight_runtime_hf as RH
            sys.argv = ["weight_runtime_hf.py",
                        "--ckpt", model] + extra
            return RH.main()
        import weight_runtime_onnx as RO
        sys.argv = ["weight_runtime_onnx.py",
                    "--ckpt", model] + extra
        return RO.main()

    if cmd in ("loop2", "loop"):
        if rest and rest[0] in ("-h", "--help"):
            print(HELP)
            return 0
        if not rest:
            print("error: loop2 er jonno --model/--source/--out "
                  "lagbe\n", file=sys.stderr)
            print(HELP, file=sys.stderr)
            return 2
        import weight_editor_loop_v2
        return weight_editor_loop_v2.main(rest) or 0

    print(f"unknown subcommand: {cmd}\n", file=sys.stderr)
    print(HELP, file=sys.stderr)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, AssertionError, OSError,
            KeyError, struct.error, json.JSONDecodeError,
            OverflowError) as e:
        if os.environ.get("WEIGHT_EDITOR_DEBUG"):
            raise
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
