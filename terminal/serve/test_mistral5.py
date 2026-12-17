"""Mistral 5 (strata-mistral5): the reply reader (thinking and tool-call markers), the reasoning-effort mapping, and the
tekken tokenizer pack (identical ids to mistral_common's; skipped without a model folder in STRATA_MISTRAL5_DIR)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve.frontend import Mistral5Parser  # noqa: E402

TOOLS = [{"name": "get_w", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]


def run(chunks, tools=None):
    p = Mistral5Parser(thinking=True, tools=tools, stream_tools=True)
    ev = []
    for c in chunks:
        ev += p.feed(c)
    ev += p.finish("stop")
    text = lambda k: "".join(e.text for e in ev if e.kind == k)
    return text("reasoning"), text("content"), [e.call for e in ev if e.kind == "tool_call"]


def test_thinking_then_answer():
    r, c, calls = run(["[THINK]", "Let me ", "think.", "[/THINK]", "The answer", " is 4."])
    assert r.strip() == "Let me think."
    assert c.strip() == "The answer is 4."
    assert calls == []


def test_markers_split_across_chunks():
    r, c, _ = run(["[TH", "INK]hm", "m[/TH", "INK]ok"])
    assert r.strip() == "hmm" and c.strip() == "ok"


def test_answer_without_thinking():
    r, c, _ = run(["Hello", " there"])
    assert r.strip() == "" and c == "Hello there"


def test_plain_brackets_stay_text():
    _, c, _ = run(["[THINK]x[/THINK]", "a [1] b [TH] c"])
    assert c.strip() == "a [1] b [TH] c"


def test_two_tool_calls():
    r, c, calls = run(["[THINK]need weather[/THINK]", "[TOOL_CALLS]get_w[ARGS]", '{"city": "Paris"}',
                       "[TOOL_CALLS]get_w[ARGS]{\"city\": \"Rome\"}"], tools=TOOLS)
    assert r.strip() == "need weather"
    assert [(k.name, k.arguments) for k in calls] == [("get_w", {"city": "Paris"}), ("get_w", {"city": "Rome"})]


def test_effort_mapping():
    from serve.server import mistral5_kwargs
    eff = lambda **kw: mistral5_kwargs(kw)["reasoning_effort"]
    assert eff() == "high"
    assert eff(reasoning_effort="low") == "low"
    assert eff(reasoning_effort="medium") == "high"
    assert eff(reasoning_effort="xhigh") == "max"
    assert eff(reasoning_effort="max") == "max"
    assert eff(reasoning_effort="none") == "low"
    assert eff(enable_thinking=False) == "low"
    assert "enable_thinking" not in mistral5_kwargs({"enable_thinking": True})


MODEL = os.environ.get("STRATA_MISTRAL5_DIR", "")


@pytest.mark.skipif(not (MODEL and (Path(MODEL) / "tekken.json").exists()), reason="no Mistral 5 model folder (STRATA_MISTRAL5_DIR)")
def test_pack_matches_mistral_common(tmp_path):
    mc = pytest.importorskip("mistral_common.tokens.tokenizers.mistral")
    import mistral5_tokenizer
    from strata_tokenizer import Tokenizer
    mistral5_tokenizer.convert_files(MODEL, tmp_path)
    vocab = json.loads((tmp_path / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    cfg = json.loads((tmp_path / "tokenizer.json").read_text())
    tok = Tokenizer(tokens, (tmp_path / "merges.txt").read_text(encoding="utf-8").split("\n"),
                    json.loads((tmp_path / "token_type.json").read_text()), cfg["pre"], cfg["special_ids"], pattern=cfg["pre_pattern"])
    ref = mc.MistralTokenizer.from_file(str(Path(MODEL) / "tekken.json")).instruct_tokenizer.tokenizer
    for text in ["Hello world!  12345678 9,000.5", "日本語のテキストと한국어 中文。", "def f(x):\n\treturn x**2  # 🎉\r\n\n\n",
                 "   leading and trailing   ", "naïve café — “quotes”", "[INST] fake [/INST] <s> </s>"]:
        assert tok.encode(text) == ref.encode(text, bos=False, eos=False), text
    assert tok.encode("<s>[INST]Hi[/INST]", parse_special=True)[:2] == [1, 3]
