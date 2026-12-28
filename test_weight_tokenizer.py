#!/usr/bin/env python3
"""weight_tokenizer synthetic proof: HF BPE/WordPiece/Unigram,
vocab+merges, SentencePiece protobuf, GGUF metadata, added/
special/byte-fallback/unk, master brief label. Real tokenizer
file workspace e nai -- synthetic fixture matro, honest."""
import json
import os
import struct
import sys
import tempfile

KIT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, KIT)
import weight_tokenizer as WT  # noqa: E402

PASS = []


def check(name, cond):
    assert cond, f"FAIL {name}"
    PASS.append(name)
    print("PASS", name)


def bpe_doc():
    vocab = {"h": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "w": 5,
             "r": 6, "d": 7, "ll": 8, "he": 9, "hell": 10,
             "hello": 11, "Ġw": 12, "Ġwo": 13, "Ġwor": 14,
             "Ġworl": 15, "Ġworld": 16, "wo": 20, "wor": 21,
             "worl": 22, "world": 23}
    merges = ["l l", "h e", "he ll", "hell o", "Ġ w", "Ġw o",
              "Ġwo r", "Ġwor l", "Ġworl d", "w o", "wo r",
              "wor l", "worl d"]
    return {
        "added_tokens": [
            {"id": 17, "content": "<|end|>", "special": True},
            {"id": 18, "content": "<bos>", "special": True},
            {"id": 19, "content": "END", "special": False,
             "single_word": True},
            {"id": 24, "content": "[X]", "special": False,
             "lstrip": True, "rstrip": True}],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel",
                          "add_prefix_space": False,
                          "use_regex": True},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": "<bos> $A <|end|>",
            "pair": "<bos> $A <|end|> $B <|end|>",
            "special_tokens": {
                "<bos>": {"id": 18, "ids": [18],
                          "tokens": ["<bos>"]},
                "<|end|>": {"id": 17, "ids": [17],
                            "tokens": ["<|end|>"]}}},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab,
                  "merges": merges, "unk_token": None,
                  "byte_fallback": False, "fuse_unk": False}}


def write_json(path, doc):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)


# ---- protobuf builder (SentencePiece fixture) ----
def _varint(n):
    out = b""
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out += bytes([b | 0x80])
        else:
            return out + bytes([b])


def _field_len(num, payload):
    return _varint((num << 3) | 2) + _varint(len(payload)) \
        + payload


def _field_var(num, val):
    return _varint((num << 3) | 0) + _varint(val)


def _field_f32(num, val):
    return _varint((num << 3) | 5) + struct.pack("<f", val)


def sp_model(pieces, model_type=1):
    out = b""
    for piece, score, ptype in pieces:
        msg = _field_len(1, piece.encode()) + \
            _field_f32(2, score) + _field_var(3, ptype)
        out += _field_len(1, msg)
    trainer = _field_var(4, model_type)
    out += _field_len(2, trainer)
    normalizer = _field_len(1, b"identity") + \
        _field_var(3, 1) + _field_var(4, 1) + \
        _field_var(5, 1)
    out += _field_len(3, normalizer)
    return out


# ---- GGUF builder ----
def _gguf_str(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def _gguf_value(vtype, val):
    if vtype == 8:
        return _gguf_str(val)
    if vtype == 7:
        return struct.pack("<B", 1 if val else 0)
    if vtype == 4:
        return struct.pack("<I", val)
    if vtype == 6:
        return struct.pack("<f", val)
    raise ValueError(vtype)


def gguf_file(path, meta):
    """meta: [(key, vtype, val)] array = (9, etype, [vals])"""
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta))
    for key, vtype, val in meta:
        out += _gguf_str(key) + struct.pack("<I", vtype)
        if vtype == 9:
            etype, vals = val
            out += struct.pack("<IQ", etype, len(vals))
            for v in vals:
                out += _gguf_value(etype, v)
        else:
            out += _gguf_value(vtype, val)
    with open(path, "wb") as f:
        f.write(out)


def main():
    with tempfile.TemporaryDirectory() as td:
        # ---- HF BPE + added + post_processor ----
        p = os.path.join(td, "tokenizer.json")
        write_json(p, bpe_doc())
        tok = WT.load_tokenizer(p)
        check("hf bpe encode exact",
              tok.encode("hello world",
                         add_special_tokens=False) == [11, 16])
        check("hf bpe post template bos/eos",
              tok.encode("hello world") == [18, 11, 16, 17])
        check("hf bpe decode bytelevel",
              tok.decode([11, 16]) == "hello world")
        check("added special split + skip decode",
              tok.encode("hello<|end|>world",
                         add_special_tokens=False)
              == [11, 17, 23]
              and tok.decode([11, 17, 23],
                             skip_special_tokens=True)
              == "helloworld")
        check("added single_word ENDLESS e split na",
              tok.encode("END,ENDLESS,END",
                         add_special_tokens=False) == [19, 19])
        check("added lstrip/rstrip",
              tok.encode("hello [X] world",
                         add_special_tokens=False)
              == [11, 24, 23])
        check("label known text",
              tok.token_label(16) == " world"
              and tok.label_token(16)["token"] == "Ġworld")
        check("label unknown id-only guess na",
              tok.token_label(999) == "<id:999>"
              and not tok.label_token(999)["known"]
              and tok.decode([999]) == "<id:999>")

        # merges pair-list format o chole
        doc = bpe_doc()
        doc["model"]["merges"] = [m.split(" ")
                                  for m in doc["model"]["merges"]]
        write_json(p, doc)
        check("merges pair-list format",
              WT.load_tokenizer(p).encode(
                  "hello world", add_special_tokens=False)
              == [11, 16])

        # ---- byte fallback + fuse_unk ----
        doc = {"added_tokens": [], "normalizer": None,
               "pre_tokenizer": None, "post_processor": None,
               "decoder": {"type": "ByteFallback"},
               "model": {"type": "BPE",
                         "vocab": {"a": 0, "<0xC3>": 1,
                                   "<0xA9>": 2},
                         "merges": [], "unk_token": None,
                         "byte_fallback": True}}
        write_json(p, doc)
        tok = WT.load_tokenizer(p)
        check("bpe byte fallback encode/decode",
              tok.encode("aé") == [0, 1, 2]
              and tok.decode([0, 1, 2]) == "aé")
        doc["model"] = {"type": "BPE",
                        "vocab": {"a": 0, "[UNK]": 1},
                        "merges": [], "unk_token": "[UNK]",
                        "fuse_unk": True}
        doc["decoder"] = {"type": "Fuse"}
        write_json(p, doc)
        check("fuse_unk ek unk",
              WT.load_tokenizer(p).encode("axxb") == [0, 1])
        doc["model"]["fuse_unk"] = False
        write_json(p, doc)
        check("fuse_unk chara prottek unk",
              WT.load_tokenizer(p).encode("axxb")
              == [0, 1, 1, 1])

        # ---- WordPiece ----
        doc = {"added_tokens": [
                   {"id": 0, "content": "[PAD]",
                    "special": True}],
               "normalizer": {"type": "BertNormalizer",
                              "lowercase": True,
                              "strip_accents": True},
               "pre_tokenizer": {"type": "BertPreTokenizer"},
               "post_processor": {
                   "type": "BertProcessing",
                   "sep": ["[SEP]", 6], "cls": ["[CLS]", 5]},
               "decoder": {"type": "WordPiece",
                           "prefix": "##"},
               "model": {"type": "WordPiece",
                         "vocab": {"[PAD]": 0, "[UNK]": 1,
                                   "hello": 2, "world": 3,
                                   "##s": 4, ",": 7,
                                   "[CLS]": 5, "[SEP]": 6},
                         "unk_token": "[UNK]",
                         "continuing_subword_prefix": "##"}}
        write_json(p, doc)
        tok = WT.load_tokenizer(p)
        check("wordpiece encode lowercase+##+unk+bert post",
              tok.encode("Hello worlds, xyz")
              == [5, 2, 3, 4, 7, 1, 6])
        check("wordpiece decode",
              tok.decode([2, 3, 4]) == "hello worlds")

        # ---- Unigram HF ----
        doc = {"added_tokens": [], "normalizer": None,
               "pre_tokenizer": {"type": "Metaspace",
                                 "replacement": "▁",
                                 "prepend_scheme": "always",
                                 "split": True},
               "post_processor": None,
               "decoder": {"type": "Metaspace",
                           "replacement": "▁",
                           "prepend_scheme": "always"},
               "model": {"type": "Unigram", "unk_id": 5,
                         "byte_fallback": False,
                         "vocab": [["▁hello", -1.0],
                                   ["▁", -2.0],
                                   ["hello", -3.0],
                                   ["▁world", -1.5],
                                   ["world", -4.0],
                                   ["<unk>", 0.0]]}}
        write_json(p, doc)
        tok = WT.load_tokenizer(p)
        check("unigram viterbi encode/decode",
              tok.encode("hello world") == [0, 3]
              and tok.decode([0, 3]) == "hello world")

        # refuse unknown model / normalizer
        doc["model"] = {"type": "WordLevel", "vocab": {}}
        write_json(p, doc)
        try:
            WT.load_tokenizer(p)
            ok = False
        except WT.Refuse:
            ok = True
        check("unknown model type refuse", ok)
        doc = bpe_doc()
        doc["normalizer"] = {"type": "AjanaNormalizer"}
        write_json(p, doc)
        tok = WT.load_tokenizer(p)
        try:
            tok.encode("hello")
            ok = False
        except WT.Refuse:
            ok = True
        check("unknown normalizer refuse guess na", ok)

        # ---- vocab.json + merges.txt ----
        sub = os.path.join(td, "gpt2")
        os.makedirs(sub)
        doc = bpe_doc()
        write_json(os.path.join(sub, "vocab.json"),
                   doc["model"]["vocab"])
        with open(os.path.join(sub, "merges.txt"), "w") as f:
            f.write("#version: 0.2\n")
            f.write("\n".join(doc["model"]["merges"]) + "\n")
        write_json(os.path.join(sub, "tokenizer_config.json"), {
            "unk_token": None,
            "added_tokens_decoder": {
                "17": {"content": "<|end|>", "special": True}}})
        tok = WT.load_tokenizer(sub)   # dir discovery
        check("vocab+merges dir encode/decode+added config",
              tok.encode("hello world<|end|>") == [11, 16, 17]
              and tok.decode([11, 16]) == "hello world"
              and 17 in tok.special_ids)

        # ---- SentencePiece .model ----
        pieces = [("<unk>", 0.0, 2), ("<s>", 0.0, 3),
                  ("▁hello", -1.0, 1), ("▁world", -1.5, 1),
                  ("▁", -2.0, 1), ("hello", -3.0, 1),
                  ("<0xC3>", 0.0, 6), ("<0xA9>", 0.0, 6)]
        sp = os.path.join(td, "tokenizer.model")
        with open(sp, "wb") as f:
            f.write(sp_model(pieces))
        tok = WT.load_tokenizer(sp)
        check("sentencepiece unigram encode/decode",
              tok.encode("hello world") == [2, 3]
              and tok.decode([2, 3]) == "hello world")
        check("sentencepiece byte fallback + control label",
              tok.encode("é") == [4, 6, 7]
              and tok.decode([4, 6, 7]) == "é"
              and tok.token_label(1) == "<s>"
              and tok.unk_id == 0)
        with open(sp, "wb") as f:
            f.write(sp_model(pieces, model_type=2))
        tok = WT.load_tokenizer(sp)
        try:
            tok.encode("hello")
            ok = False
        except WT.Refuse:
            ok = True
        check("sp bpe-type encode refuse decode chole",
              ok and tok.decode([2]) == "hello")

        # ---- GGUF metadata ----
        vocab = doc["model"]["vocab"]
        tokens = [None] * 25
        for t, i in vocab.items():
            tokens[i] = t
        tokens[17] = "<|end|>"
        tokens[18] = "<bos>"
        tokens[19] = "END"
        tokens[24] = "[X]"
        gp = os.path.join(td, "model.gguf")
        gguf_file(gp, [
            ("general.architecture", 8, "gpt2"),
            ("tokenizer.ggml.model", 8, "gpt2"),
            ("tokenizer.ggml.tokens", 9, (8, tokens)),
            ("tokenizer.ggml.merges", 9,
             (8, doc["model"]["merges"])),
            ("tokenizer.ggml.bos_token_id", 4, 18),
            ("tokenizer.ggml.eos_token_id", 4, 17),
            ("tokenizer.ggml.add_bos_token", 7, True),
            ("tokenizer.ggml.token_type", 9,
             (4, [3 if i in (17, 18) else 1
                  for i in range(25)]))])
        tok = WT.load_tokenizer(gp)
        check("gguf gpt2 bpe encode+add_bos+label",
              tok.encode("hello world") == [18, 11, 16]
              and tok.decode([11, 16]) == "hello world"
              and tok.token_label(16) == " world")
        gguf_file(gp, [
            ("tokenizer.ggml.model", 8, "llama"),
            ("tokenizer.ggml.tokens", 9,
             (8, [p[0] for p in pieces])),
            ("tokenizer.ggml.scores", 9,
             (6, [p[1] for p in pieces])),
            ("tokenizer.ggml.token_type", 9,
             (4, [p[2] for p in pieces])),
            ("tokenizer.ggml.unknown_token_id", 4, 0),
            ("tokenizer.ggml.bos_token_id", 4, 1),
            ("tokenizer.ggml.add_bos_token", 7, True)])
        tok = WT.load_gguf_tokenizer(gp)
        check("gguf llama spm unigram encode/decode",
              tok.encode("hello world") == [1, 2, 3]
              and tok.decode([2, 3]) == "hello world")
        gguf_file(gp, [("general.architecture", 8, "llama")])
        try:
            WT.load_gguf_tokenizer(gp)
            ok = False
        except WT.Refuse:
            ok = True
        check("gguf tokenizer nai refuse id-only", ok)

        # ---- enrich_runtime + master brief label ----
        runtime = {"skipped": False, "logit_lens": [{
            "greedy_next": {"id": 16, "text": "<id:16>"},
            "stages": [{"top1_id": 11, "top1": "<id:11>"},
                       {"top1_id": 999, "top1": "<id:999>"}]}]}
        write_json(p, bpe_doc())
        WT.enrich_runtime(runtime, WT.load_tokenizer(p))
        lens = runtime["logit_lens"][0]
        check("enrich lens text label unknown id-only",
              lens["greedy_next"]["text"] == " world"
              and lens["stages"][0]["top1"] == "hello"
              and lens["stages"][1]["top1"] == "<id:999>")

        import numpy as np
        import test_weight_runtime_hf as TF
        import weight_master as WM
        rng = np.random.default_rng(7)
        ckpt = os.path.join(td, "model.safetensors")
        TF.write_st(ckpt, TF.llama_tensors(rng, vocab=64))
        # tokenizer vocab 64 porjonto filler, greedy id jekhanei
        # hok label known hobe
        doc = bpe_doc()
        doc["post_processor"] = None
        doc["added_tokens"] = []
        for i in range(25, 64):
            doc["model"]["vocab"][f"z{i}"] = i
        # "Hello world" encode: H unknown drop holeo baki id
        # vocab er bhetore thakbe; h lowercase token ache
        write_json(os.path.join(td, "tokenizer.json"), doc)
        rep = WM.master_report(ckpt)
        rt = rep["runtime"]
        brief = WM.render_brief(rep)
        check("master brief tokenizer+lens text label",
              not rt.get("skipped")
              and rt.get("tokenizer", {}).get("kind") == "bpe"
              and rt["logit_lens"][0]["greedy_next"]["known"]
              and "<id:" not in
              rt["logit_lens"][0]["greedy_next"]["text"]
              and "Tokenizer: bpe" in brief
              and rep["original_unchanged"])
    print(f"\nALL PASS {len(PASS)}/{len(PASS)}")


if __name__ == "__main__":
    main()
