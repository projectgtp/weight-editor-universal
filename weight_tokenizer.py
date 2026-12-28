#!/usr/bin/env python3
"""Weight Editor TOKENIZER adapter (Task R, 2026-12-28).

Logit-lens token id ke text label dite, ar text prompt ke token
id banate. Pure python, package lage na. Training touch na,
read-only.

Supported nischit:
- HF tokenizer.json: model BPE (merges list-of-string ba
  list-of-pair, byte_fallback, fuse_unk, unk_token), WordPiece
  (## continuation, unk), Unigram (vocab [token, score] Viterbi,
  byte_fallback). added_tokens (special, single_word, lstrip/
  rstrip), normalizer (Lowercase/Uppercase/Strip/NFD-NFC-NFKD-
  NFKC/Replace/Prepend/StripAccents/BertNormalizer/Sequence),
  pre_tokenizer (ByteLevel GPT2 regex, Whitespace, Metaspace,
  Split, BertPreTokenizer, Sequence), decoder (ByteLevel,
  Metaspace, WordPiece, BPEDecoder, ByteFallback, Replace,
  Strip, Fuse, Sequence), post_processor (TemplateProcessing
  single/pair, BertProcessing, RobertaProcessing, Sequence).
- vocab.json + merges.txt (GPT2 byte-level BPE); pashe
  tokenizer_config.json thakle added_tokens_decoder/unk/bos/eos.
- SentencePiece .model: protobuf haate parse (pieces/score/
  type, normalizer_spec er add_dummy_prefix/escape_whitespaces/
  remove_extra_whitespaces). Unigram Viterbi exact, byte piece
  <0xXX> fallback, control/user-defined piece added-token er
  moto. Precompiled charsmap normalization apply hoy na --
  warning e bola thake, guess na. BPE-type SP encode refuse
  (merge order piece theke nischit na), decode chole.
- GGUF metadata tokenizer: tokenizer.ggml.model gpt2 (byte-
  level BPE vocab+merges), llama/spm (SentencePiece unigram
  tokens+scores+token_type, byte fallback), bert (WordPiece
  ## greedy). bos/eos/unk/pad id + add_bos/add_eos flag.

Honest: unknown id label "<id:N>" id-only, text guess na.
Decode e unknown id "<id:N>" literal. Unsupported model/
normalizer/pre_tokenizer/decoder/post_processor hole exact
karon shoho Refuse, fake encode na.
"""
import argparse
import json
import os
import re
import struct
import sys
import unicodedata


class Refuse(Exception):
    """Tokenizer format nischit na hole exact karon shoho."""


# ---------------- byte-level alphabet (GPT2) ----------------

def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + \
        list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_TO_UNI = _bytes_to_unicode()
UNI_TO_BYTE = {v: k for k, v in BYTE_TO_UNI.items()}

GPT2_RE = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+",
    re.UNICODE)

BYTE_PIECE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def _bytelevel_encode_str(s):
    return "".join(BYTE_TO_UNI[b] for b in s.encode("utf-8"))


def _bytelevel_decode_str(s):
    raw = bytes(UNI_TO_BYTE.get(ch, ord("?")) for ch in s)
    return raw.decode("utf-8", "replace")


# ---------------- generic tokenizer ----------------

class Tokenizer:
    """kind: bpe / wordpiece / unigram. vocab token->id."""

    def __init__(self, kind, vocab, source, merges=None,
                 scores=None, added=None, unk_token=None,
                 unk_id=None, byte_fallback=False, fuse_unk=False,
                 normalizer=None, pre_tokenizer=None, decoder=None,
                 post_processor=None, special_ids=None,
                 warnings=None, byte_level=False, metaspace=False,
                 add_bos_id=None, add_eos_id=None,
                 continuing_prefix="##", max_word_chars=100):
        self.kind = kind
        self.vocab = dict(vocab)
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.source = source
        self.merges = merges or {}          # (a,b) -> rank
        self.scores = scores or {}          # token -> float
        self.added = added or []            # dict content/id/...
        for a in self.added:
            self.id_to_token[a["id"]] = a["content"]
            self.vocab.setdefault(a["content"], a["id"])
        self.unk_token = unk_token
        self.unk_id = unk_id if unk_id is not None else \
            self.vocab.get(unk_token) if unk_token else None
        self.byte_fallback = byte_fallback
        self.fuse_unk = fuse_unk
        self.normalizer = normalizer
        self.pre_tokenizer = pre_tokenizer
        self.decoder = decoder
        self.post_processor = post_processor
        self.special_ids = set(special_ids or [])
        for a in self.added:
            if a.get("special"):
                self.special_ids.add(a["id"])
        self.warnings = warnings or []
        self.byte_level = byte_level
        self.metaspace = metaspace
        self.add_bos_id = add_bos_id
        self.add_eos_id = add_eos_id
        self.continuing_prefix = continuing_prefix
        self.max_word_chars = max_word_chars
        self._byte_ids = {}
        for tok, i in self.vocab.items():
            m = BYTE_PIECE_RE.match(tok)
            if m:
                self._byte_ids[int(m.group(1), 16)] = i

    @property
    def vocab_size(self):
        return (max(self.id_to_token) + 1) if self.id_to_token else 0

    def summary(self):
        return {"source": self.source, "kind": self.kind,
                "vocab_size": self.vocab_size,
                "vocab_entries": len(self.vocab),
                "merges": len(self.merges),
                "added_tokens": len(self.added),
                "special_ids": sorted(self.special_ids),
                "unk_id": self.unk_id,
                "byte_fallback": self.byte_fallback,
                "warnings": self.warnings}

    # ---- label (logit lens) ----
    def label_token(self, tid):
        tid = int(tid)
        tok = self.id_to_token.get(tid)
        if tok is None:
            return {"id": tid, "known": False, "token": None,
                    "text": f"<id:{tid}>"}
        return {"id": tid, "known": True, "token": tok,
                "text": self.decode([tid])}

    def token_label(self, tid):
        return self.label_token(tid)["text"]

    # ---- encode ----
    def encode(self, text, add_special_tokens=True, pair=None):
        ids = self._encode_no_post(text)
        pair_ids = self._encode_no_post(pair) \
            if pair is not None else None
        if add_special_tokens:
            ids = self._apply_post(ids, pair_ids)
        elif pair_ids is not None:
            ids = ids + pair_ids
        return ids

    def _encode_no_post(self, text):
        out = []
        for seg, added in self._split_added(text):
            if added is not None:
                out.append(added["id"])
            elif seg:
                out.extend(self._encode_segment(seg))
        return out

    def _split_added(self, text):
        """[(segment, added_dict_or_None)] longest-match age."""
        if not self.added:
            return [(text, None)]
        added = sorted(self.added, key=lambda a: -len(a["content"]))
        res, buf, i = [], "", 0
        while i < len(text):
            hit = None
            for a in added:
                c = a["content"]
                if not c or not text.startswith(c, i):
                    continue
                if a.get("single_word"):
                    before = text[i - 1] if i else ""
                    after = text[i + len(c)] \
                        if i + len(c) < len(text) else ""
                    if (before and (before.isalnum()
                                    or before == "_")) or \
                       (after and (after.isalnum()
                                   or after == "_")):
                        continue
                hit = a
                break
            if hit is None:
                buf += text[i]
                i += 1
                continue
            if hit.get("lstrip"):
                buf = buf.rstrip()
            if buf:
                res.append((buf, None))
                buf = ""
            res.append(("", hit))
            i += len(hit["content"])
            if hit.get("rstrip"):
                while i < len(text) and text[i].isspace():
                    i += 1
        if buf:
            res.append((buf, None))
        return res

    def _encode_segment(self, text):
        text = _apply_normalizer(self.normalizer, text)
        pieces = _apply_pre_tokenizer(self.pre_tokenizer, text,
                                      self)
        ids = []
        for piece in pieces:
            if piece == "":
                continue
            if self.kind == "bpe":
                ids.extend(self._bpe_piece(piece))
            elif self.kind == "wordpiece":
                ids.extend(self._wordpiece(piece))
            elif self.kind == "unigram":
                ids.extend(self._unigram(piece))
            else:
                raise Refuse(f"model kind {self.kind} support na")
        return ids

    def _unk_or_bytes(self, s):
        if self.byte_fallback and self._byte_ids:
            ids = [self._byte_ids[b]
                   for b in s.encode("utf-8")
                   if b in self._byte_ids]
            if len(ids) == len(s.encode("utf-8")):
                return ids
        if self.unk_id is not None:
            return [self.unk_id]
        return []  # unk nai: HF BPE unknown char drop kore

    def _bpe_piece(self, piece):
        if piece in self.vocab:
            return [self.vocab[piece]]
        symbols = list(piece)
        while len(symbols) > 1:
            best, best_rank = None, None
            for a, b in zip(symbols, symbols[1:]):
                rank = self.merges.get((a, b))
                if rank is not None and (best_rank is None
                                         or rank < best_rank):
                    best, best_rank = (a, b), rank
            if best is None:
                break
            merged, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and \
                        (symbols[i], symbols[i + 1]) == best:
                    merged.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        ids, pending_unk = [], False
        for sym in symbols:
            if sym in self.vocab:
                if pending_unk:
                    ids.extend(self._unk_or_bytes("�"))
                    pending_unk = False
                ids.append(self.vocab[sym])
            elif self.byte_fallback and self._byte_ids:
                # byte-level piece hole symbol unicode-byte form;
                # raw piece hole utf8 byte. Dui khetrei asol
                # byte ber kori.
                if self.byte_level:
                    raw = bytes(UNI_TO_BYTE.get(ch, 63)
                                for ch in sym)
                else:
                    raw = sym.encode("utf-8")
                if all(b in self._byte_ids for b in raw):
                    ids.extend(self._byte_ids[b] for b in raw)
                elif self.unk_id is not None:
                    pending_unk = True
            elif self.unk_id is not None:
                if self.fuse_unk:
                    pending_unk = True
                else:
                    ids.append(self.unk_id)
            # unk nai hole drop (upore note)
        if pending_unk:
            ids.extend(self._unk_or_bytes("�"))
        return ids

    def _wordpiece(self, word):
        if len(word) > self.max_word_chars:
            return [self.unk_id] if self.unk_id is not None else []
        ids, start = [], 0
        while start < len(word):
            end, cur = len(word), None
            while start < end:
                sub = word[start:end]
                if start > 0:
                    sub = self.continuing_prefix + sub
                if sub in self.vocab:
                    cur = sub
                    break
                end -= 1
            if cur is None:
                return [self.unk_id] \
                    if self.unk_id is not None else []
            ids.append(self.vocab[cur])
            start = end
        return ids

    def _unigram(self, piece):
        # Viterbi max score; unknown char = unk/byte fallback
        n = len(piece)
        if n == 0:
            return []
        min_score = min(self.scores.values()) if self.scores else 0.0
        unk_score = min_score - 10.0
        max_len = max((len(t) for t in self.vocab), default=1)
        # best[i] = (score, prev_index, token_or_None_for_unk)
        best = [None] * (n + 1)
        best[0] = (0.0, -1, None)
        for i in range(n):
            if best[i] is None:
                continue
            base = best[i][0]
            matched = False
            for j in range(i + 1, min(n, i + max_len) + 1):
                sub = piece[i:j]
                if sub in self.vocab and \
                        not BYTE_PIECE_RE.match(sub):
                    matched = True
                    sc = base + self.scores.get(sub, 0.0)
                    if best[j] is None or sc > best[j][0]:
                        best[j] = (sc, i, sub)
            if not matched or True:
                # unknown single char path (score kom, tai
                # known path thakle setai jite)
                sc = base + unk_score
                if best[i + 1] is None or sc > best[i + 1][0]:
                    # sudhu tokhon-i bosai jokhon oi jaygay
                    # known token diye pouchano jay nai ba
                    # score beshi
                    if not matched:
                        best[i + 1] = (sc, i, None)
        if best[n] is None:
            return self._unk_or_bytes(piece)
        toks, i = [], n
        while i > 0:
            _, prev, tok = best[i]
            toks.append((prev, i, tok))
            i = prev
        ids = []
        for prev, end, tok in reversed(toks):
            if tok is not None:
                ids.append(self.vocab[tok])
            else:
                ids.extend(self._unk_or_bytes(piece[prev:end]))
        return ids

    def _apply_post(self, ids, pair_ids):
        pp = self.post_processor
        if pp is None:
            out = list(ids)
            if self.add_bos_id is not None:
                out = [self.add_bos_id] + out
            if pair_ids is not None:
                out += pair_ids
            if self.add_eos_id is not None:
                out = out + [self.add_eos_id]
            return out
        return _apply_post_processor(pp, ids, pair_ids, self)

    # ---- decode ----
    def decode(self, ids, skip_special_tokens=False):
        toks = []
        for tid in ids:
            tid = int(tid)
            if skip_special_tokens and tid in self.special_ids:
                continue
            tok = self.id_to_token.get(tid)
            if tok is None:
                toks.append(f"<id:{tid}>")  # guess na
            else:
                toks.append(tok)
        return _apply_decoder(self.decoder, toks, self)


# ---------------- normalizer / pre_tokenizer ----------------

def _strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn")


def _apply_normalizer(cfg, text):
    if not cfg:
        return text
    t = cfg.get("type")
    if t == "Sequence":
        for sub in cfg.get("normalizers", []):
            text = _apply_normalizer(sub, text)
        return text
    if t == "Lowercase":
        return text.lower()
    if t == "Uppercase":
        return text.upper()
    if t == "Strip":
        if cfg.get("left", True):
            text = text.lstrip()
        if cfg.get("right", True):
            text = text.rstrip()
        return text
    if t in ("NFD", "NFC", "NFKD", "NFKC"):
        return unicodedata.normalize(t, text)
    if t == "StripAccents":
        return _strip_accents(text)
    if t == "Replace":
        pat = cfg.get("pattern", {})
        content = cfg.get("content", "")
        if "String" in pat:
            return text.replace(pat["String"], content)
        if "Regex" in pat:
            return re.sub(pat["Regex"], content, text)
        raise Refuse(f"Replace pattern ajana: {pat}")
    if t == "Prepend":
        return cfg.get("prepend", "") + text
    if t == "BertNormalizer":
        if cfg.get("clean_text", True):
            text = "".join(c for c in text
                           if unicodedata.category(c)[0] != "C"
                           or c in "\t\n\r")
            text = text.replace("\t", " ").replace("\n", " ") \
                       .replace("\r", " ")
        if cfg.get("handle_chinese_chars", True):
            text = re.sub(r"([\u4e00-\u9fff])", r" \1 ", text)
        if cfg.get("lowercase", True):
            text = text.lower()
            if cfg.get("strip_accents", True):
                text = _strip_accents(text)
        return text
    raise Refuse(f"normalizer type {t} support na, guess na")


def _split_pattern(pat, text):
    if isinstance(pat, dict):
        if "String" in pat:
            return re.split("(" + re.escape(pat["String"]) + ")",
                            text)
        if "Regex" in pat:
            return re.split("(" + pat["Regex"] + ")", text)
    raise Refuse(f"Split pattern ajana: {pat}")


def _apply_pre_tokenizer(cfg, text, tok):
    if not cfg:
        # default: kind onujayi
        if tok.byte_level:
            cfg = {"type": "ByteLevel"}
        elif tok.metaspace:
            cfg = {"type": "Metaspace"}
        elif tok.kind == "wordpiece":
            cfg = {"type": "BertPreTokenizer"}
        else:
            return [text] if text else []
    t = cfg.get("type")
    if t == "Sequence":
        pieces = [text]
        for sub in cfg.get("pretokenizers", []):
            pieces = [q for p in pieces
                      for q in _apply_pre_tokenizer(sub, p, tok)]
        return pieces
    if t == "ByteLevel":
        if cfg.get("add_prefix_space") and not text.startswith(" "):
            text = " " + text
        if cfg.get("use_regex", True):
            words = GPT2_RE.findall(text)
        else:
            words = [text]
        return [_bytelevel_encode_str(w) for w in words]
    if t == "Whitespace":
        return text.split()
    if t == "WhitespaceSplit":
        return text.split()
    if t == "Metaspace":
        repl = cfg.get("replacement", "▁")
        scheme = cfg.get("prepend_scheme", "always")
        if scheme == "always" or \
                (scheme == "first" and not text.startswith(" ")):
            text = " " + text
        text = text.replace(" ", repl)
        if cfg.get("split", True):
            # ▁ diye suru tukro: HF Metaspace split=true hole
            # prottek ▁ notun piece suru kore
            parts = re.findall(re.escape(repl) + r"[^" +
                               re.escape(repl) + r"]*|[^" +
                               re.escape(repl) + r"]+", text)
            return parts
        return [text]
    if t == "BertPreTokenizer":
        # whitespace + punctuation alada (BERT basic)
        out = []
        for w in text.split():
            cur = ""
            for ch in w:
                if unicodedata.category(ch).startswith("P"):
                    if cur:
                        out.append(cur)
                        cur = ""
                    out.append(ch)
                else:
                    cur += ch
            if cur:
                out.append(cur)
        return out
    if t == "Split":
        parts = [p for p in _split_pattern(cfg.get("pattern"),
                                           text)]
        behavior = cfg.get("behavior", "removed")
        pat = cfg.get("pattern", {})
        pat_str = pat.get("String") if isinstance(pat, dict) \
            else None
        out = []
        for p in parts:
            is_delim = (p == pat_str) if pat_str is not None \
                else bool(p and re.fullmatch(
                    pat.get("Regex", "$^"), p))
            if behavior == "removed":
                if not is_delim and p:
                    out.append(p)
            elif behavior == "isolated":
                if p:
                    out.append(p)
            elif behavior == "merged_with_previous":
                if is_delim and out:
                    out[-1] += p
                elif p:
                    out.append(p)
            elif behavior == "merged_with_next":
                if is_delim:
                    out.append(p)
                elif p and out and _is_delim_only(
                        out[-1], pat):
                    out[-1] += p
                elif p:
                    out.append(p)
            else:
                raise Refuse(f"Split behavior {behavior} ajana")
        if cfg.get("invert"):
            raise Refuse("Split invert support na, guess na")
        return out
    if t == "CharDelimiterSplit":
        delim = cfg.get("delimiter", " ")
        return [p for p in text.split(delim) if p]
    raise Refuse(f"pre_tokenizer type {t} support na, guess na")


def _is_delim_only(s, pat):
    if isinstance(pat, dict) and "String" in pat:
        return s == pat["String"]
    if isinstance(pat, dict) and "Regex" in pat:
        return bool(re.fullmatch(pat["Regex"], s))
    return False


# ---------------- decoder / post_processor ----------------

def _apply_decoder(cfg, toks, tok):
    if not cfg:
        if tok.byte_level:
            cfg = {"type": "ByteLevel"}
        elif tok.metaspace:
            cfg = {"type": "Metaspace"}
        elif tok.kind == "wordpiece":
            cfg = {"type": "WordPiece"}
        else:
            cfg = {"type": "Fuse"}
    t = cfg.get("type")
    if t == "Sequence":
        cur = toks
        for sub in cfg.get("decoders", []):
            if sub.get("type") in ("Fuse",):
                cur = [_apply_decoder(sub, cur, tok)]
            else:
                cur = [_apply_decoder(sub, [x], tok)
                       for x in cur]
        return "".join(cur)
    if t == "ByteLevel":
        return _bytelevel_decode_str("".join(toks))
    if t == "Metaspace":
        repl = cfg.get("replacement", "▁")
        s = "".join(toks).replace(repl, " ")
        scheme = cfg.get("prepend_scheme", "always")
        if scheme in ("always", "first") and s.startswith(" "):
            s = s[1:]
        return s
    if t == "WordPiece":
        prefix = cfg.get("prefix", "##")
        s = " ".join(toks).replace(" " + prefix, "")
        return s
    if t == "BPEDecoder":
        suffix = cfg.get("suffix", "</w>")
        return "".join(toks).replace(suffix, " ").rstrip()
    if t == "ByteFallback":
        out, buf = [], bytearray()
        for x in toks:
            m = BYTE_PIECE_RE.match(x)
            if m:
                buf.append(int(m.group(1), 16))
            else:
                if buf:
                    out.append(bytes(buf).decode("utf-8",
                                                  "replace"))
                    buf = bytearray()
                out.append(x.replace("▁", " "))
        if buf:
            out.append(bytes(buf).decode("utf-8", "replace"))
        s = "".join(out)
        return s[1:] if s.startswith(" ") else s
    if t == "Replace":
        s = "".join(toks)
        pat = cfg.get("pattern", {})
        if "String" in pat:
            return s.replace(pat["String"], cfg.get("content", ""))
        if "Regex" in pat:
            return re.sub(pat["Regex"], cfg.get("content", ""), s)
        raise Refuse(f"decoder Replace pattern ajana {pat}")
    if t == "Strip":
        s = "".join(toks)
        chars = cfg.get("content", " ")
        start = cfg.get("start", 0)
        stop = cfg.get("stop", 0)
        for _ in range(start):
            if s[:1] in chars and s:
                s = s[1:]
        for _ in range(stop):
            if s[-1:] in chars and s:
                s = s[:-1]
        return s
    if t == "Fuse":
        return "".join(toks)
    if t == "CTC":
        raise Refuse("CTC decoder support na (audio), guess na")
    raise Refuse(f"decoder type {t} support na, guess na")


def _apply_post_processor(cfg, ids, pair_ids, tok):
    t = cfg.get("type")
    if t == "Sequence":
        out = ids
        for sub in cfg.get("processors", []):
            out = _apply_post_processor(sub, out, pair_ids, tok)
            pair_ids = None
        return out
    if t == "TemplateProcessing":
        template = cfg.get("pair") if pair_ids is not None \
            else cfg.get("single")
        if template is None:
            raise Refuse("TemplateProcessing template nai")
        specials = cfg.get("special_tokens", {})
        out = []
        for part in template.split():
            name = part.split(":")[0]
            if name == "$A":
                out.extend(ids)
            elif name == "$B":
                out.extend(pair_ids or [])
            elif name in specials:
                spec = specials[name]
                sid = spec.get("id") if isinstance(spec, dict) \
                    else spec
                if isinstance(sid, list):
                    out.extend(sid)
                else:
                    out.append(int(sid))
            elif name in tok.vocab:
                out.append(tok.vocab[name])
            else:
                raise Refuse(
                    f"TemplateProcessing special {name} ajana")
        return out
    if t == "BertProcessing":
        sep = cfg["sep"][1] if isinstance(cfg.get("sep"), list) \
            else cfg.get("sep")
        cls = cfg["cls"][1] if isinstance(cfg.get("cls"), list) \
            else cfg.get("cls")
        out = [cls] + list(ids) + [sep]
        if pair_ids is not None:
            out += list(pair_ids) + [sep]
        return out
    if t == "RobertaProcessing":
        sep = cfg["sep"][1] if isinstance(cfg.get("sep"), list) \
            else cfg.get("sep")
        cls = cfg["cls"][1] if isinstance(cfg.get("cls"), list) \
            else cfg.get("cls")
        out = [cls] + list(ids) + [sep]
        if pair_ids is not None:
            out += [sep] + list(pair_ids) + [sep]
        return out
    if t == "ByteLevel":
        return list(ids) + (list(pair_ids) if pair_ids else [])
    raise Refuse(f"post_processor type {t} support na, guess na")


# ---------------- HF tokenizer.json ----------------

def _parse_merges(raw):
    merges = {}
    for rank, m in enumerate(raw or []):
        if isinstance(m, (list, tuple)) and len(m) == 2:
            a, b = m
        elif isinstance(m, str):
            parts = m.split(" ")
            if len(parts) != 2:
                raise Refuse(f"merge line ajana format: {m!r}")
            a, b = parts
        else:
            raise Refuse(f"merge entry ajana: {m!r}")
        merges[(a, b)] = rank
    return merges


def load_tokenizer_json(path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    model = doc.get("model") or {}
    mtype = model.get("type")
    added = []
    for a in doc.get("added_tokens", []):
        added.append({
            "content": a["content"], "id": int(a["id"]),
            "special": bool(a.get("special")),
            "single_word": bool(a.get("single_word")),
            "lstrip": bool(a.get("lstrip")),
            "rstrip": bool(a.get("rstrip")),
            "normalized": bool(a.get("normalized", True))})
    pre = doc.get("pre_tokenizer")
    byte_level = _cfg_has_type(pre, "ByteLevel") or \
        _cfg_has_type(doc.get("decoder"), "ByteLevel")
    metaspace = _cfg_has_type(pre, "Metaspace") or \
        _cfg_has_type(doc.get("decoder"), "Metaspace")
    common = dict(
        source=f"hf-tokenizer.json:{path}", added=added,
        normalizer=doc.get("normalizer"), pre_tokenizer=pre,
        decoder=doc.get("decoder"),
        post_processor=doc.get("post_processor"),
        byte_level=byte_level, metaspace=metaspace)
    if mtype == "BPE":
        if model.get("dropout"):
            raise Refuse("BPE dropout>0 non-deterministic, "
                         "exact encode refuse")
        return Tokenizer(
            "bpe", model.get("vocab", {}),
            merges=_parse_merges(model.get("merges")),
            unk_token=model.get("unk_token"),
            byte_fallback=bool(model.get("byte_fallback")),
            fuse_unk=bool(model.get("fuse_unk")), **common)
    if mtype == "WordPiece":
        return Tokenizer(
            "wordpiece", model.get("vocab", {}),
            unk_token=model.get("unk_token", "[UNK]"),
            continuing_prefix=model.get(
                "continuing_subword_prefix", "##"),
            max_word_chars=model.get(
                "max_input_chars_per_word", 100), **common)
    if mtype == "Unigram":
        vocab, scores = {}, {}
        for i, entry in enumerate(model.get("vocab", [])):
            tok_s, score = entry[0], float(entry[1])
            vocab[tok_s] = i
            scores[tok_s] = score
        return Tokenizer(
            "unigram", vocab, scores=scores,
            unk_id=model.get("unk_id"),
            byte_fallback=bool(model.get("byte_fallback")),
            **common)
    raise Refuse(f"tokenizer.json model type {mtype} support "
                 f"na (BPE/WordPiece/Unigram ache), guess na")


def _cfg_has_type(cfg, want):
    if not cfg:
        return False
    if cfg.get("type") == want:
        return True
    for key in ("pretokenizers", "decoders", "normalizers",
                "processors"):
        if any(_cfg_has_type(c, want) for c in cfg.get(key, [])):
            return True
    return False


# ---------------- vocab.json + merges.txt ----------------

def load_vocab_merges(vocab_path, merges_path=None):
    with open(vocab_path, encoding="utf-8") as f:
        vocab = {k: int(v) for k, v in json.load(f).items()}
    base = os.path.dirname(os.path.abspath(vocab_path))
    if merges_path is None:
        cand = os.path.join(base, "merges.txt")
        merges_path = cand if os.path.exists(cand) else None
    merges = {}
    if merges_path:
        with open(merges_path, encoding="utf-8") as f:
            lines = [ln.rstrip("\n") for ln in f]
        rank = 0
        for ln in lines:
            if not ln or ln.startswith("#version"):
                continue
            parts = ln.split(" ")
            if len(parts) != 2:
                raise Refuse(f"merges.txt line ajana: {ln!r}")
            merges[(parts[0], parts[1])] = rank
            rank += 1
    added, special_ids, unk = [], [], None
    cfg_path = os.path.join(base, "tokenizer_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        for sid, info in (cfg.get("added_tokens_decoder")
                          or {}).items():
            content = info.get("content") if isinstance(
                info, dict) else str(info)
            added.append({"content": content, "id": int(sid),
                          "special": bool(
                              info.get("special"))
                          if isinstance(info, dict) else False,
                          "single_word": bool(
                              info.get("single_word"))
                          if isinstance(info, dict) else False,
                          "lstrip": bool(info.get("lstrip"))
                          if isinstance(info, dict) else False,
                          "rstrip": bool(info.get("rstrip"))
                          if isinstance(info, dict) else False})
        for key in ("unk_token", "bos_token", "eos_token",
                    "pad_token", "sep_token", "cls_token",
                    "mask_token"):
            val = cfg.get(key)
            if isinstance(val, dict):
                val = val.get("content")
            if val and val in vocab:
                special_ids.append(vocab[val])
                if key == "unk_token":
                    unk = val
    return Tokenizer(
        "bpe", vocab,
        source=f"vocab+merges:{vocab_path}",
        merges=merges, added=added, unk_token=unk,
        special_ids=special_ids, byte_level=True,
        pre_tokenizer={"type": "ByteLevel", "use_regex": True},
        decoder={"type": "ByteLevel"})


# ---------------- protobuf (SentencePiece) ----------------

def _pb_fields(data):
    """[(field_no, wire_type, value)] varint/len/32/64 bit."""
    out, i, n = [], 0, len(data)

    def varint():
        nonlocal i
        shift = result = 0
        while True:
            if i >= n:
                raise Refuse("protobuf kata (truncated)")
            b = data[i]
            i += 1
            result |= (b & 0x7F) << shift
            if not b & 0x80:
                return result
            shift += 7
            if shift > 70:
                raise Refuse("protobuf varint boro beshi")

    while i < n:
        tag = varint()
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            out.append((field, wire, varint()))
        elif wire == 2:
            ln = varint()
            if i + ln > n:
                raise Refuse("protobuf len field kata")
            out.append((field, wire, data[i:i + ln]))
            i += ln
        elif wire == 5:
            out.append((field, wire, data[i:i + 4]))
            i += 4
        elif wire == 1:
            out.append((field, wire, data[i:i + 8]))
            i += 8
        else:
            raise Refuse(f"protobuf wire type {wire} ajana")
    return out


def _pb_str(v):
    return v.decode("utf-8", "replace")


def load_sentencepiece(path):
    with open(path, "rb") as f:
        data = f.read()
    pieces, trainer, normalizer = [], {}, {}
    for field, wire, val in _pb_fields(data):
        if field == 1 and wire == 2:      # pieces
            piece, score, ptype = "", 0.0, 1
            for pf, pw, pv in _pb_fields(val):
                if pf == 1:
                    piece = _pb_str(pv)
                elif pf == 2 and pw == 5:
                    score = struct.unpack("<f", pv)[0]
                elif pf == 3:
                    ptype = pv
            pieces.append((piece, score, ptype))
        elif field == 2 and wire == 2:    # trainer_spec
            for pf, pw, pv in _pb_fields(val):
                trainer[pf] = pv
        elif field == 3 and wire == 2:    # normalizer_spec
            for pf, pw, pv in _pb_fields(val):
                normalizer[pf] = pv
    if not pieces:
        raise Refuse("SentencePiece .model e piece nai / "
                     "format chena jay nai")
    # trainer_spec field 4 = model_type (1 unigram 2 bpe
    # 3 word 4 char) -- nischit field, baki guess na
    model_type = trainer.get(4, 1)
    vocab, scores, added, special = {}, {}, [], []
    unk_id = None
    for i, (piece, score, ptype) in enumerate(pieces):
        vocab[piece] = i
        scores[piece] = score
        if ptype == 2:                    # UNKNOWN
            unk_id = i
            special.append(i)
        elif ptype in (3, 4):             # CONTROL/USER_DEFINED
            added.append({"content": piece, "id": i,
                          "special": ptype == 3})
            if ptype == 3:
                special.append(i)
    warnings = []
    if normalizer.get(2):
        warnings.append(
            "precompiled_charsmap normalization apply hoy nai "
            "(Darts trie parse nai); sadharon text e metaspace "
            "matro -- accent/fullwidth case e id alada hote pare")
    add_dummy = bool(normalizer.get(3, 1))
    escape_ws = bool(normalizer.get(5, 1))
    remove_extra = bool(normalizer.get(4, 1))
    pre = None
    if escape_ws:
        pre = {"type": "Metaspace", "replacement": "▁",
               "prepend_scheme": "always" if add_dummy
               else "never", "split": False}
    kind = "unigram"
    tok = Tokenizer(
        kind, vocab, source=f"sentencepiece:{path}",
        scores=scores, added=added, unk_id=unk_id,
        byte_fallback=any(BYTE_PIECE_RE.match(p)
                          for p, _, _ in pieces),
        special_ids=special, warnings=warnings,
        metaspace=escape_ws, pre_tokenizer=pre,
        decoder={"type": "ByteFallback"} if any(
            BYTE_PIECE_RE.match(p) for p, _, _ in pieces)
        else {"type": "Metaspace", "replacement": "▁",
              "prepend_scheme": "always" if add_dummy
              else "never"})
    tok._sp_remove_extra_ws = remove_extra
    if model_type == 2:
        orig_encode = tok.encode

        def refuse_encode(text, add_special_tokens=True,
                          pair=None):
            raise Refuse(
                "SentencePiece BPE-type .model encode refuse: "
                "merge order piece/score theke nischit na; "
                "decode/label chole")
        tok.encode = refuse_encode
        tok.warnings.append("SP BPE-type: encode refuse, "
                            "decode/label exact")
    elif model_type not in (1,):
        tok.warnings.append(
            f"SP model_type {model_type} unigram hisebe pora; "
            f"encode nischit na hote pare")
    return tok


# ---------------- GGUF metadata tokenizer ----------------

class _FileReader:
    def __init__(self, f):
        self.f = f

    def exact(self, n):
        data = self.f.read(n)
        if len(data) != n:
            raise Refuse("GGUF header kata (truncated)")
        return data

    def fmt(self, fmt):
        return struct.unpack(fmt, self.exact(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.fmt("<Q")
        if n > 1 << 26:
            raise Refuse("GGUF string osombhob boro")
        return self.exact(n).decode("utf-8", "replace")


_GGUF_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I",
             5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q",
             12: "<d"}


def _gguf_value(r, vtype, depth=0):
    if vtype == 8:
        return r.string()
    if vtype == 9:
        etype = r.fmt("<I")
        count = r.fmt("<Q")
        if count > 10_000_000:
            raise Refuse("GGUF array osombhob boro")
        return [_gguf_value(r, etype, depth + 1)
                for _ in range(count)]
    if vtype not in _GGUF_FMT:
        raise Refuse(f"GGUF metadata type {vtype} ajana")
    return r.fmt(_GGUF_FMT[vtype])


def read_gguf_metadata(path):
    with open(path, "rb") as f:
        r = _FileReader(f)
        if r.exact(4) != b"GGUF":
            raise Refuse("GGUF magic nai")
        r.fmt("<I")                       # version
        r.fmt("<Q")                       # tensor count
        kv = r.fmt("<Q")
        meta = {}
        for _ in range(kv):
            key = r.string()
            meta[key] = _gguf_value(r, r.fmt("<I"))
        return meta


def load_gguf_tokenizer(path):
    meta = read_gguf_metadata(path)
    tokens = meta.get("tokenizer.ggml.tokens")
    if not tokens:
        raise Refuse("GGUF metadata te tokenizer.ggml.tokens "
                     "nai; label id-only thakbe")
    model = meta.get("tokenizer.ggml.model", "")
    vocab = {t: i for i, t in enumerate(tokens)}
    types = meta.get("tokenizer.ggml.token_type") or []
    scores_list = meta.get("tokenizer.ggml.scores") or []
    scores = {t: float(scores_list[i])
              for i, t in enumerate(tokens)
              if i < len(scores_list)}
    added, special = [], []
    for i, t in enumerate(tokens):
        tt = types[i] if i < len(types) else 1
        if tt in (3, 4):                  # control/user_defined
            added.append({"content": t, "id": i,
                          "special": tt == 3})
            if tt == 3:
                special.append(i)
    unk_id = meta.get("tokenizer.ggml.unknown_token_id")
    bos_id = meta.get("tokenizer.ggml.bos_token_id")
    eos_id = meta.get("tokenizer.ggml.eos_token_id")
    for sid in (bos_id, eos_id, unk_id,
                meta.get("tokenizer.ggml.padding_token_id")):
        if sid is not None:
            special.append(int(sid))
    add_bos = bos_id if meta.get(
        "tokenizer.ggml.add_bos_token") else None
    add_eos = eos_id if meta.get(
        "tokenizer.ggml.add_eos_token") else None
    common = dict(source=f"gguf:{path}", added=added,
                  unk_id=int(unk_id) if unk_id is not None
                  else None,
                  special_ids=special,
                  add_bos_id=int(add_bos)
                  if add_bos is not None else None,
                  add_eos_id=int(add_eos)
                  if add_eos is not None else None)
    if model in ("gpt2", "bpe"):
        merges = _parse_merges(
            meta.get("tokenizer.ggml.merges") or [])
        return Tokenizer(
            "bpe", vocab, merges=merges, byte_level=True,
            pre_tokenizer={"type": "ByteLevel",
                           "use_regex": True},
            decoder={"type": "ByteLevel"}, **common)
    if model in ("llama", "spm", "sentencepiece", "unigram",
                 ""):
        return Tokenizer(
            "unigram", vocab, scores=scores,
            byte_fallback=any(BYTE_PIECE_RE.match(t)
                              for t in tokens),
            metaspace=True,
            pre_tokenizer={"type": "Metaspace",
                           "replacement": "▁",
                           "prepend_scheme": "always",
                           "split": False},
            decoder={"type": "ByteFallback"}
            if any(BYTE_PIECE_RE.match(t) for t in tokens)
            else {"type": "Metaspace", "replacement": "▁",
                  "prepend_scheme": "always"}, **common)
    if model in ("bert", "wordpiece"):
        return Tokenizer(
            "wordpiece", vocab,
            normalizer={"type": "BertNormalizer"},
            pre_tokenizer={"type": "BertPreTokenizer"},
            decoder={"type": "WordPiece"}, **common)
    raise Refuse(f"GGUF tokenizer model {model!r} support na, "
                 f"label id-only")


# ---------------- discovery ----------------

def load_tokenizer(path):
    """File/dir theke auto-discover."""
    if os.path.isdir(path):
        for name in ("tokenizer.json", "tokenizer.model",
                     "spiece.model", "vocab.json"):
            cand = os.path.join(path, name)
            if os.path.exists(cand):
                return load_tokenizer(cand)
        ggufs = [os.path.join(path, n) for n in sorted(
            os.listdir(path)) if n.endswith(".gguf")]
        if ggufs:
            return load_gguf_tokenizer(ggufs[0])
        raise Refuse(f"{path} dir e tokenizer file nai "
                     f"(tokenizer.json/.model/vocab.json/.gguf)")
    base = os.path.basename(path)
    if base == "tokenizer.json":
        return load_tokenizer_json(path)
    if base == "vocab.json":
        return load_vocab_merges(path)
    if base == "merges.txt":
        vocab = os.path.join(os.path.dirname(
            os.path.abspath(path)), "vocab.json")
        if not os.path.exists(vocab):
            raise Refuse("merges.txt er pashe vocab.json nai")
        return load_vocab_merges(vocab, path)
    if path.endswith(".gguf"):
        return load_gguf_tokenizer(path)
    if path.endswith(".model"):
        return load_sentencepiece(path)
    if path.endswith(".json"):
        # tokenizer.json onno name e hote pare: model key dekho
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        if isinstance(doc, dict) and "model" in doc:
            return load_tokenizer_json(path)
        if isinstance(doc, dict) and doc and all(
                isinstance(v, int) for v in doc.values()):
            return load_vocab_merges(path)
        raise Refuse(f"{path} tokenizer json hisebe chena "
                     f"jay nai")
    raise Refuse(f"{path} tokenizer format chena jay nai "
                 f"(extension/content), guess na")


def find_for_model(model_path):
    """Model er pashe tokenizer khujo; na thakle None.
    GGUF model hole nijer metadata-i tokenizer."""
    if model_path.endswith(".gguf") and \
            os.path.isfile(model_path):
        try:
            return load_gguf_tokenizer(model_path)
        except Refuse:
            return None
    base = model_path if os.path.isdir(model_path) else \
        os.path.dirname(os.path.abspath(model_path))
    for name in ("tokenizer.json", "tokenizer.model",
                 "spiece.model", "vocab.json"):
        cand = os.path.join(base, name)
        if os.path.exists(cand):
            try:
                return load_tokenizer(cand)
            except Refuse:
                return None
    return None


def enrich_runtime(runtime, tok):
    """Logit-lens id -> text label master brief er jonno.
    Tok na thakle id-only thake, guess na."""
    if not tok or runtime.get("skipped"):
        return runtime
    runtime["tokenizer"] = tok.summary()
    for lens in runtime.get("logit_lens", []):
        greedy = lens.get("greedy_next") or {}
        if "id" in greedy:
            greedy["text"] = tok.token_label(greedy["id"])
            greedy["known"] = tok.label_token(
                greedy["id"])["known"]
        for stage in lens.get("stages", []):
            if stage.get("top1_id") is not None:
                stage["top1"] = tok.token_label(
                    stage["top1_id"])
    return runtime


def main():
    ap = argparse.ArgumentParser(
        description="Weight Editor tokenizer adapter")
    ap.add_argument("path", help="tokenizer file/dir ba model")
    ap.add_argument("--encode")
    ap.add_argument("--decode", help="comma token id")
    ap.add_argument("--label", type=int)
    ap.add_argument("--no-special", action="store_true")
    args = ap.parse_args()
    try:
        tok = load_tokenizer(args.path)
    except Refuse:
        tok = find_for_model(args.path)
        if tok is None:
            raise
    print(json.dumps(tok.summary(), indent=1,
                     ensure_ascii=False))
    if args.encode is not None:
        ids = tok.encode(
            args.encode,
            add_special_tokens=not args.no_special)
        print("ids", ids)
        print("tokens", [tok.id_to_token.get(i, f"<id:{i}>")
                         for i in ids])
        print("roundtrip", repr(tok.decode(
            ids, skip_special_tokens=True)))
    if args.decode:
        ids = [int(x) for x in args.decode.split(",")
               if x.strip()]
        print("text", repr(tok.decode(ids)))
    if args.label is not None:
        print("label", tok.label_token(args.label))
    return 0


if __name__ == "__main__":
    sys.exit(main())
