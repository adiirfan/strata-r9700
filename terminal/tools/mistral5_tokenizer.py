#!/usr/bin/env python3
"""Mistral 5 (tekken) tokenizer pack for the Strata server: vocab.json, merges.txt, token_type.json, tokenizer.json and
chat_template.jinja from a consolidated model folder's tekken.json.

tekken.json keeps a tiktoken-style vocabulary: the byte string of each normal token and its rank, the first 256 ranks
the single bytes, plus `default_num_special_tokens` special tokens ahead of them (normal token rank r is id r + that
count). Strata's tokenizer runs GPT-2-style BPE on byte-alphabet strings, so the tokens are written in GPT-2's byte
alphabet and the merges are recovered from the ranks: the merge that makes token r is the pair its bytes reduce to
under the ranks below r (tiktoken's own encoding of r stops one step short of r at exactly two parts).

    python3 mistral5_tokenizer.py MODEL_DIR OUT_DIR
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

PRE = "tekken"
HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "mistral5_chat_template.jinja"


class NotTekken(ValueError):
    pass


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _split_under(ranks: dict[bytes, int], token: bytes, limit: int) -> list[bytes]:
    """tiktoken's byte-pair merge of `token` with only the ranks below `limit`."""
    parts = [token[i:i + 1] for i in range(len(token))]
    while len(parts) > 1:
        best, at = None, -1
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and r < limit and (best is None or r < best):
                best, at = r, i
        if best is None:
            break
        parts[at:at + 2] = [parts[at] + parts[at + 1]]
    return parts


def convert(tekken: dict, out_dir) -> dict:
    cfg = tekken.get("config") or {}
    n_special = int(cfg.get("default_num_special_tokens", 0))
    n_vocab = int(cfg.get("default_vocab_size", 0))
    specials = tekken.get("special_tokens") or []
    if not cfg.get("pattern") or n_special <= 0 or len(specials) != n_special:
        raise NotTekken("not a tekken tokenizer (pattern / special token count)")
    normal = sorted(tekken["vocab"], key=lambda v: v["rank"])[: n_vocab - n_special]
    toks = [base64.b64decode(v["token_bytes"]) for v in normal]
    if any(v["rank"] != i for i, v in enumerate(normal)) or any(toks[i] != bytes([i]) for i in range(256)):
        raise NotTekken("the first 256 ranks are not the single bytes, or ranks have holes")
    ranks = {t: i for i, t in enumerate(toks)}
    if len(ranks) != len(toks):
        raise NotTekken("duplicate token bytes")
    enc = bytes_to_unicode()
    s = lambda b: "".join(enc[x] for x in b)
    tokens = [sp["token_str"] for sp in sorted(specials, key=lambda v: v["rank"])] + [s(t) for t in toks]
    # the special tokens: 3 (CONTROL) for the control ones, 4 (matched in text always) for [THINK] / [/THINK], which the
    # chat template writes back into past answers
    types = [3 if sp.get("is_control", True) else 4 for sp in sorted(specials, key=lambda v: v["rank"])] + [1] * len(toks)
    if len(set(tokens)) != len(tokens):
        dup = sorted({t for t in tokens if tokens.count(t) > 1})[:5]
        raise NotTekken(f"a special token's name is also a normal token: {dup}")
    merges = []
    for r in range(256, len(toks)):
        p = _split_under(ranks, toks[r], r)
        if len(p) != 2:
            raise NotTekken(f"token rank {r} does not reduce to one pair ({len(p)} parts)")
        merges.append(s(p[0]) + " " + s(p[1]))
    name_id = {t: i for i, t in enumerate(tokens[:n_special])}
    special = {"bos": name_id["<s>"], "eos": name_id["</s>"], "unk": name_id["<unk>"], "pad": name_id.get("<pad>", name_id["</s>"])}
    out_cfg = {"model": "gpt2", "pre": PRE, "pre_pattern": cfg["pattern"], "vocab_size": len(tokens), "n_merges": len(merges),
               "special_ids": special, "add_bos_token": False, "ignore_merges": False,
               "source": "Mistral 5 tekken.json (" + str(cfg.get("version", "?")) + ")"}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(out_cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "chat_template.jinja").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    return out_cfg


def convert_files(model_dir, out_dir) -> dict:
    return convert(json.loads((Path(model_dir) / "tekken.json").read_text(encoding="utf-8")), out_dir)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[-1].strip(), file=sys.stderr)
        return 2
    c = convert_files(argv[0], argv[1])
    print(f"wrote {argv[1]}: {c['vocab_size']} tokens, {c['n_merges']} merges")
    return 0


if __name__ == "__main__":
    sys.exit(main())
