import json
import unicodedata

import pytest
import torch
from sglang.srt.arg_groups.choices import GRAMMAR_BACKEND_CHOICES
from sglang.srt.constrained.base_grammar_backend import InvalidGrammarObject
from sglang.srt.constrained.glrmask_backend import GLRMaskBackend
from transformers import AutoTokenizer

glrmask = pytest.importorskip("glrmask")
llguidance_hf = pytest.importorskip("llguidance.hf")

TOKENIZER_NAME = "openai-community/gpt2"

ROUNDTRIP_MODELS = [
    ("openai-community/gpt2", False),
    ("unsloth/Meta-Llama-3.1-8B-Instruct", False),
    ("Qwen/Qwen3-0.6B", False),
    ("unsloth/gemma-3-1b-it", False),
    ("mistralai/Mistral-7B-v0.3", True),
    ("microsoft/Phi-3-mini-4k-instruct", True),
]

ROUNDTRIP_TEXTS = [
    "Hello, world!",
    "  leading  and trailing  ",
    "中文、日本語、한국어",
    "def f():\n\treturn 42\r\n",
    "abc <x> xyz",
]


def _bit_is_set(bitmask: torch.Tensor, row: int, token_id: int) -> bool:
    word = int(bitmask[row, token_id // 32].item()) & 0xFFFFFFFF
    return bool((word >> (token_id % 32)) & 1)


@pytest.fixture(scope="module")
def gpt2_tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER_NAME)


def test_glrmask_in_grammar_backend_choices():
    assert "glrmask" in GRAMMAR_BACKEND_CHOICES


def test_glrmask_backend_json_padded_vocab_and_apply_mask(gpt2_tokenizer):
    padded_vocab_size = len(gpt2_tokenizer) + 64
    backend = GLRMaskBackend(gpt2_tokenizer, n_vocab=padded_vocab_size)
    schema = json.dumps(
        {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": False,
        }
    )
    grammar = backend.dispatch_json(schema)
    bitmask = grammar.allocate_vocab_mask(padded_vocab_size, 1, "cpu")
    grammar.fill_vocab_mask(bitmask, 0)

    eos_id = gpt2_tokenizer.eos_token_id
    assert not _bit_is_set(bitmask, 0, eos_id)
    for padded_id in range(len(gpt2_tokenizer), padded_vocab_size):
        assert not _bit_is_set(bitmask, 0, padded_id)

    for tok in gpt2_tokenizer.encode('{"ok": true}', add_special_tokens=False):
        grammar.accept_token(tok)
    grammar.fill_vocab_mask(bitmask, 0)
    assert _bit_is_set(bitmask, 0, eos_id)

    logits = torch.zeros((1, padded_vocab_size), dtype=torch.float32)
    grammar.apply_vocab_mask(logits, bitmask)
    assert torch.isfinite(logits[0, eos_id])
    assert logits[0, padded_vocab_size - 1] == float("-inf")

    grammar.accept_token(eos_id)
    assert grammar.is_terminated()


def test_glrmask_backend_dispatch_types_and_copy(gpt2_tokenizer):
    backend = GLRMaskBackend(gpt2_tokenizer, n_vocab=len(gpt2_tokenizer))
    eos_id = gpt2_tokenizer.eos_token_id

    # regex
    g_re = backend.dispatch_regex(r"[a-z]+/[0-9]+")
    toks = gpt2_tokenizer.encode("abc/123", add_special_tokens=False)
    assert g_re.try_accept_tokens(toks)
    g_re.accept_token(eos_id)
    assert g_re.is_terminated()

    # lark via dispatch_ebnf
    g_lark = backend.dispatch_ebnf('start: "hello" " " ("world" | "sglang")')
    g_lark_copy = g_lark.copy()
    assert g_lark.try_accept_tokens(
        gpt2_tokenizer.encode("hello sglang", add_special_tokens=False)
    )
    assert not g_lark_copy.is_terminated()

    # glrm via dispatch_ebnf
    g_glrm = backend.dispatch_ebnf('glrm 1;\nstart s;\nnt s = "yes" | "no";')
    assert g_glrm.try_accept_tokens(
        gpt2_tokenizer.encode("yes", add_special_tokens=False)
    )
    g_glrm.accept_token(eos_id)
    assert g_glrm.is_terminated()

    # invalid structural_tag returns InvalidGrammarObject
    g_st = backend.dispatch_structural_tag("{}")
    assert isinstance(g_st, InvalidGrammarObject)


def test_glrmask_accept_reject_and_rollback(gpt2_tokenizer):
    backend = GLRMaskBackend(gpt2_tokenizer, n_vocab=len(gpt2_tokenizer))
    grammar = backend.dispatch_regex("ab|ac")
    tok_a = gpt2_tokenizer.encode("a", add_special_tokens=False)[0]
    tok_b = gpt2_tokenizer.encode("b", add_special_tokens=False)[0]
    tok_c = gpt2_tokenizer.encode("c", add_special_tokens=False)[0]
    tok_x = gpt2_tokenizer.encode("x", add_special_tokens=False)[0]
    eos_id = gpt2_tokenizer.eos_token_id

    grammar.accept_token(tok_a)
    with pytest.raises(ValueError):
        grammar.accept_token(tok_x)
    with pytest.raises(ValueError):
        grammar.accept_token(eos_id)

    # State untouched after rejected tokens
    grammar.accept_token(tok_b)
    grammar.accept_token(eos_id)
    assert grammar.is_terminated()

    # Rollback past EOS and 'b', then accept 'c'
    grammar.rollback(2)
    assert not grammar.is_terminated()
    grammar.accept_token(tok_c)
    grammar.accept_token(eos_id)
    assert grammar.is_terminated()


@pytest.mark.parametrize("model_id,has_dummy_prefix", ROUNDTRIP_MODELS)
def test_glrmask_lltokenizer_roundtrip(model_id, has_dummy_prefix):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    ll_tokenizer = llguidance_hf.from_tokenizer(tokenizer)
    id_to_bytes = {
        token_id: ll_tokenizer.decode_bytes([token_id])
        for token_id in range(ll_tokenizer.vocab_size)
        if not ll_tokenizer.is_special_token(token_id)
    }
    vocab = glrmask.Vocab(id_to_bytes)

    for text in ROUNDTRIP_TEXTS:
        ids = tokenizer.encode(text, add_special_tokens=False)
        raw_bytes = b"".join(ll_tokenizer.decode_bytes([tid]) for tid in ids)
        decoded_from_bytes = raw_bytes.decode("utf-8")
        hf_decoded = tokenizer.decode(ids, skip_special_tokens=False)
        if model_id.startswith("Qwen/"):
            assert unicodedata.normalize("NFC", text) == hf_decoded

        if has_dummy_prefix:
            assert decoded_from_bytes == hf_decoded or (
                decoded_from_bytes.startswith(" ")
                and decoded_from_bytes[1:] == hf_decoded
            )
        else:
            assert decoded_from_bytes == hf_decoded

        constraint = glrmask.Grammar.from_expr(glrmask.Expr.literal(raw_bytes)).compile(
            vocab
        )
        state = constraint.start()
        for tid in ids:
            assert state.commit_token(tid)
        assert state.is_accepting()


def test_glrmask_structural_tag_module_bind(gpt2_tokenizer):
    backend = GLRMaskBackend(gpt2_tokenizer, n_vocab=len(gpt2_tokenizer))
    eos_id = gpt2_tokenizer.eos_token_id
    payload = json.dumps(
        {
            "type": "structural_tag",
            "structures": [
                {
                    "begin": "<tool_call>",
                    "schema": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}},
                        "required": ["x"],
                        "additionalProperties": False,
                    },
                    "end": "</tool_call>",
                },
                {
                    "begin": "<alt>",
                    "schema": {
                        "type": "object",
                        "properties": {"y": {"type": "string"}},
                        "required": ["y"],
                        "additionalProperties": False,
                    },
                    "end": "</alt>",
                },
            ],
            "triggers": ["<tool_call>", "<alt>"],
        }
    )
    g = backend.dispatch_structural_tag(payload)
    assert not isinstance(g, InvalidGrammarObject)
    assert g.try_accept_tokens(
        gpt2_tokenizer.encode(
            'Hello <tool_call>{"x": 7}</tool_call> world', add_special_tokens=False
        )
    )
    g.accept_token(eos_id)
    assert g.is_terminated()

    # Plain free text without tags is allowed when at_least_one is False
    g_plain = g.copy()
    assert g_plain.try_accept_tokens(
        gpt2_tokenizer.encode(
            "Plain text with <angle> brackets.", add_special_tokens=False
        )
    )
    g_plain.accept_token(eos_id)
    assert g_plain.is_terminated()

    # Invalid JSON after trigger is rejected
    g_bad = g.copy()
    assert not g_bad.try_accept_tokens(
        gpt2_tokenizer.encode("Hello <tool_call>not json", add_special_tokens=False)
    )

    # at_least_one=True rejects plain text without any tag
    payload_req = json.dumps(
        {
            "type": "structural_tag",
            "at_least_one": True,
            "structures": [
                {
                    "begin": "<call>",
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": False,
                    },
                    "end": "</call>",
                }
            ],
            "triggers": ["<call>"],
        }
    )
    g_req = backend.dispatch_structural_tag(payload_req)
    assert not g_req.try_accept_tokens(
        gpt2_tokenizer.encode("Just text", add_special_tokens=False)
    )
    with pytest.raises(ValueError):
        g_req.accept_token(eos_id)

    # Modern required single-tag mode constrains the beginning and the end.
    spec = {
        "type": "structural_tag",
        "format": {
            "type": "triggered_tags",
            "triggers": ["<call>"],
            "tags": [
                {
                    "type": "tag",
                    "begin": "<call>",
                    "content": {
                        "type": "json_schema",
                        "json_schema": {"type": "boolean"},
                    },
                    "end": "</call>",
                }
            ],
            "at_least_one": True,
            "stop_after_first": True,
        },
    }
    g_single = backend.dispatch_structural_tag(json.dumps(spec))
    assert not isinstance(g_single, InvalidGrammarObject)
    assert not g_single.try_accept_tokens(
        gpt2_tokenizer.encode("text", add_special_tokens=False)
    )
    assert g_single.try_accept_tokens(
        gpt2_tokenizer.encode("<call>true</call>", add_special_tokens=False)
    )
    assert not g_single.try_accept_tokens(
        gpt2_tokenizer.encode("text", add_special_tokens=False)
    )
    g_single.accept_token(eos_id)
    assert g_single.is_terminated()
