# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Constrained decoding with GLRMask 1.0 backend."""

import importlib
import json
import logging
import re
from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from typing import Any

import numpy as np
import torch
from llguidance import LLTokenizer
from llguidance.hf import from_tokenizer
from llguidance.torch import allocate_token_bitmask, apply_token_bitmask_inplace
from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    InvalidGrammarObject,
    register_vocab_mask_buffer,
)
from sglang.srt.constrained.torch_ops.token_filter_torch_ops import (
    set_token_filter_torch,
)
from sglang.srt.constrained.utils import is_legacy_structural_tag
from transformers import PreTrainedTokenizerFast

logger = logging.getLogger(__name__)


def _load_glrmask() -> Any:
    try:
        return importlib.import_module("glrmask")
    except ImportError as exc:
        raise ImportError(
            "The GLRMask grammar backend requires the optional "
            "`glrmask>=1.0.0rc1` Python package. "
            "Install `glrmask` or choose a different `--grammar-backend`."
        ) from exc


def _normalize_eos_token_ids(
    eos_token_ids: int | Iterable[int] | None,
) -> int | list[int] | None:
    if eos_token_ids is None or isinstance(eos_token_ids, int):
        return eos_token_ids
    return list(eos_token_ids)


def _create_llguidance_tokenizer(
    tokenizer,
    n_vocab: int | None,
    eos_token: int | list[int] | None,
) -> LLTokenizer:
    if isinstance(tokenizer, PreTrainedTokenizerFast):
        backend_tokenizer = tokenizer.backend_tokenizer
        if backend_tokenizer.padding is None and backend_tokenizer.truncation is None:
            return LLTokenizer(
                backend_tokenizer.to_str(),
                n_vocab=n_vocab,
                eos_token=(tokenizer.eos_token_id if eos_token is None else eos_token),
            )
    return from_tokenizer(tokenizer, n_vocab, eos_token=eos_token)


def _escape_lark_regex(pattern: str) -> str:
    return re.sub(r"(?<!\\)/", r"\/", pattern)


def _glrm_escape_lit(s: str) -> str:
    escaped = (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
        .replace("\0", "\\0")
    )
    return f'"{escaped}"'


def _build_no_trigger_fa(triggers: list[str]) -> tuple[str, str]:
    clean = [t for t in triggers if t]
    if not clean:
        return (
            "t FREE_ANY = /./s;",
            "fa {\n    start q0\n    accept q0\n    edge q0 -> q0: FREE_ANY\n}",
        )
    trig_set = set(clean)
    prefixes = {""}
    for t in clean:
        for i in range(1, len(t)):
            prefixes.add(t[:i])
    ordered = sorted(prefixes, key=lambda s: (len(s), s))
    state_id = {p: i for i, p in enumerate(ordered)}
    first_chars = sorted({t[0] for t in clean})

    def neg_class(chars: list[str]) -> str:
        esc = "".join("\\" + c if c in "\\]^-" else c for c in chars)
        return f"/[^{esc}]/s"

    term_defs = []
    lines = [
        "fa {",
        "    start q0",
        "    accept " + ", ".join(f"q{i}" for i in range(len(ordered))),
    ]
    for p, pid in state_id.items():
        special_chars = sorted(
            {t[len(p)] for t in clean if len(t) > len(p) and t.startswith(p)}
            | set(first_chars)
        )
        for ch in special_chars:
            cand = p + ch
            if any(cand.endswith(t) for t in trig_set):
                continue
            nxt = ""
            for k in range(len(cand)):
                suf = cand[k:]
                if suf in state_id:
                    nxt = suf
                    break
            lines.append(f"    edge q{pid} -> q{state_id[nxt]}: {_glrm_escape_lit(ch)}")
        if special_chars:
            tname = f"OTHER_{pid}"
            term_defs.append(f"t {tname} = {neg_class(special_chars)};")
            lines.append(f"    edge q{pid} -> q0: {tname}")
        else:
            tname = f"ANY_{pid}"
            term_defs.append(f"t {tname} = /./s;")
            lines.append(f"    edge q{pid} -> q0: {tname}")
    lines.append("}")
    return "\n".join(term_defs), "\n".join(lines)


class GLRMaskGrammar(BaseGrammarObject):
    def __init__(
        self,
        constraint: Any,
        eos_tokens: AbstractSet[int],
        vocab_size: int,
    ):
        super().__init__()
        self.constraint = constraint
        self.state = constraint.start()
        self.eos_tokens = frozenset(
            int(token_id) for token_id in eos_tokens if 0 <= int(token_id) < vocab_size
        )
        self.vocab_size = vocab_size
        self._history: list[tuple[Any, bool]] = []

    def accept_token(self, token: int) -> None:
        if self._finished:
            return
        token_id = int(token)
        if token_id in self.eos_tokens:
            if not self.state.is_accepting():
                raise ValueError(f"Tokens not accepted: {token}")
            self._history.append((self.state.copy(), self._finished))
            self._finished = True
            return

        prev_state = self.state.copy()
        if not self.state.commit_token(token_id):
            self.state = prev_state
            raise ValueError(f"Tokens not accepted: {token}")
        self._history.append((prev_state, self._finished))

    def try_accept_tokens(self, tokens: list[int]) -> bool:
        if self._finished:
            return False
        probe = self.state.copy()
        for token in tokens:
            token_id = int(token)
            if token_id in self.eos_tokens:
                if not probe.is_accepting():
                    return False
                break
            if not probe.commit_token(token_id):
                return False
        for token in tokens:
            self.accept_token(token)
            if self._finished:
                break
        return True

    def rollback(self, num_tokens: int) -> None:
        if num_tokens <= 0:
            return
        if num_tokens > len(self._history):
            raise ValueError(
                f"Cannot rollback {num_tokens} tokens; only {len(self._history)} "
                "committed tokens in history"
            )
        target_index = len(self._history) - num_tokens
        prev_state, prev_finished = self._history[target_index]
        del self._history[target_index:]
        self.state = prev_state
        self._finished = prev_finished

    def is_terminated(self) -> bool:
        return self._finished

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        row = vocab_mask[idx]
        if not row.is_contiguous():
            raise ValueError("GLRMask vocab_mask row must be contiguous")
        row_u32 = row.numpy().view(np.uint32)
        row_u32.fill(0)

        if self._finished:
            for eos_id in self.eos_tokens:
                row_u32[eos_id // 32] |= np.uint32(1 << (eos_id % 32))
            return

        glrmask_words = (int(self.state.mask_bit_len) + 31) // 32
        if row_u32.size < glrmask_words:
            raise ValueError(
                "SGLang vocab_mask row is smaller than the GLRMask vocabulary mask: "
                f"{row_u32.size} < {glrmask_words}"
            )
        self.state.fill_mask(row_u32[:glrmask_words])

        accepting = bool(self.state.is_accepting())
        for eos_id in self.eos_tokens:
            word_idx = eos_id // 32
            bit = np.uint32(1 << (eos_id % 32))
            if accepting:
                row_u32[word_idx] |= bit
            else:
                row_u32[word_idx] &= ~bit

    @staticmethod
    def reset_vocab_mask(vocab_mask: torch.Tensor) -> None:
        if vocab_mask.dtype != torch.int32:
            raise TypeError(
                f"glrmask requires a packed int32 mask, got {vocab_mask.dtype}"
            )
        vocab_mask.fill_(-1)

    def allocate_vocab_mask(
        self, vocab_size: int, batch_size: int, device
    ) -> torch.Tensor:
        return allocate_token_bitmask(batch_size, self.vocab_size)

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        return vocab_mask.to(device, non_blocking=True)

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        apply_token_bitmask_inplace(logits, vocab_mask)

    def copy(self) -> "GLRMaskGrammar":
        return GLRMaskGrammar(
            constraint=self.constraint,
            eos_tokens=self.eos_tokens,
            vocab_size=self.vocab_size,
        )


class GLRMaskBackend(BaseGrammarBackend):
    def __init__(
        self,
        tokenizer,
        n_vocab: int | None = None,
        eos_token_ids: int | Iterable[int] | None = None,
        cache_limit_bytes: int | None = None,
    ):
        super().__init__(cache_limit_bytes=cache_limit_bytes)
        self.glrmask = _load_glrmask()
        self.tokenizer = tokenizer
        self.llguidance_tokenizer = _create_llguidance_tokenizer(
            self.tokenizer,
            n_vocab,
            eos_token=_normalize_eos_token_ids(eos_token_ids),
        )
        self.vocab_size = int(self.llguidance_tokenizer.vocab_size)
        id_to_bytes = {
            token_id: self.llguidance_tokenizer.decode_bytes([token_id])
            for token_id in range(self.vocab_size)
            if not self.llguidance_tokenizer.is_special_token(token_id)
        }
        if not id_to_bytes:
            raise ValueError(
                "Tokenizer vocabulary contains no ordinary byte-backed tokens"
            )
        self.glrmask_vocab = self.glrmask.Vocab(id_to_bytes)
        self.eos_tokens = set(self.llguidance_tokenizer.eos_tokens)

    @property
    def is_support_token_filter(self) -> bool:
        return True

    def initialize_vocab_mask_buffer(
        self,
        name: str,
        vocab_size: int,
        max_rows: int,
        device,
    ) -> torch.Tensor:
        vocab_mask = allocate_token_bitmask(max_rows, self.vocab_size)
        return register_vocab_mask_buffer(name, vocab_mask, max_rows)

    @staticmethod
    def set_token_filter(
        vocab_mask, token_ids, batch_idx, is_allowed=True, reset_vocab_mask=True
    ):
        set_token_filter_torch(
            vocab_mask, token_ids, batch_idx, is_allowed, reset_vocab_mask
        )

    def _compile(self, grammar: Any) -> BaseGrammarObject:
        constraint = grammar.compile(self.glrmask_vocab)
        return GLRMaskGrammar(
            constraint=constraint,
            eos_tokens=self.eos_tokens,
            vocab_size=self.vocab_size,
        )

    def dispatch_json(self, key_string: str) -> BaseGrammarObject:
        try:
            grammar = self.glrmask.Grammar.from_json_schema(key_string)
            return self._compile(grammar)
        except (self.glrmask.GLRMaskError, ValueError, TypeError) as e:
            logger.error(f"Hit invalid json_schema: {key_string=}, {e=}")
            return InvalidGrammarObject(str(e))

    def dispatch_regex(self, key_string: str) -> BaseGrammarObject:
        try:
            if key_string == "":
                grammar = self.glrmask.Grammar.from_expr(self.glrmask.Expr.literal(""))
            else:
                escaped = _escape_lark_regex(key_string)
                grammar = self.glrmask.Grammar.from_lark(f"start: /{escaped}/")
            return self._compile(grammar)
        except (self.glrmask.GLRMaskError, ValueError, TypeError) as e:
            logger.error(f"Hit invalid regex: {key_string=}, {e=}")
            return InvalidGrammarObject(str(e))

    def dispatch_ebnf(self, key_string: str) -> BaseGrammarObject:
        try:
            if re.match(r"^\s*glrm\b", key_string):
                grammar = self.glrmask.Grammar.from_glrm(key_string)
            else:
                grammar = self.glrmask.Grammar.from_lark(key_string)
            return self._compile(grammar)
        except (self.glrmask.GLRMaskError, ValueError, TypeError) as e:
            logger.error(f"Hit invalid ebnf/lark/glrm grammar: {key_string=}, {e=}")
            return InvalidGrammarObject(str(e))

    def _compile_triggered_tags(
        self,
        structures: list[dict[str, Any]],
        triggers: list[str],
        at_least_one: bool = False,
        stop_after_first: bool = False,
        excludes: list[str] | None = None,
    ) -> BaseGrammarObject:
        if not structures:
            raise ValueError("structural_tag requires at least one structure")
        if not triggers or any(not isinstance(t, str) or not t for t in triggers):
            raise ValueError("structural_tag requires nonempty triggers")
        if any(
            sum(s["begin"].startswith(t) for t in triggers) != 1 for s in structures
        ):
            raise ValueError("Every structural tag must start with exactly one trigger")
        if any(not any(s["begin"].startswith(t) for s in structures) for t in triggers):
            raise ValueError("Every trigger must match a structural tag")
        term_defs, fa_src = _build_no_trigger_fa([*triggers, *(excludes or [])])
        extern_decls = []
        tag_rules = []
        tag_names = []
        schemas: list[tuple[str, Any]] = []
        for idx, structure in enumerate(structures):
            ext_name = f"TAG_{idx}"
            extern_decls.append(f"extern grammar {ext_name};")
            begin = _glrm_escape_lit(structure["begin"])
            end = _glrm_escape_lit(structure["end"])
            tag_rule = f"tag_{idx}"
            tag_rules.append(f"nt {tag_rule} = {begin} {ext_name} {end};")
            tag_names.append(tag_rule)
            schema = structure.get("schema")
            if isinstance(schema, str):
                schema = json.loads(schema)
            schemas.append((ext_name, schema))

        if stop_after_first:
            doc = "tag_call" if at_least_one else "free_text tag_call?"
        elif at_least_one:
            doc = "tag_call free_text (tag_call free_text)*"
        else:
            doc = "free_text (tag_call free_text)*"
        glrm_src = "\n".join(
            [
                "glrm 1;",
                *extern_decls,
                "start doc;",
                term_defs,
                f"nt free_text = {fa_src};",
                *tag_rules,
                f"nt tag_call = {' | '.join(tag_names)};",
                f"nt doc = {doc};",
            ]
        )
        module = self.glrmask.Module(self.glrmask.Grammar.from_glrm(glrm_src))
        for ext_name, schema in schemas:
            module.bind(ext_name, self.glrmask.Grammar.from_json_schema(schema))
        return self._compile(module)

    def dispatch_structural_tag(self, key_string: str) -> BaseGrammarObject:
        try:
            structural_tag = json.loads(key_string)
            if is_legacy_structural_tag(structural_tag):
                return self._compile_triggered_tags(
                    structures=structural_tag["structures"],
                    triggers=structural_tag["triggers"],
                    at_least_one=bool(structural_tag.get("at_least_one", False)),
                    stop_after_first=bool(
                        structural_tag.get("stop_after_first", False)
                    ),
                    excludes=structural_tag.get("excludes", []),
                )
            fmt = structural_tag.get("format")
            if isinstance(fmt, dict) and fmt.get("type") == "triggered_tags":
                tags = fmt.get("tags", [])
                structures = []
                for t in tags:
                    content = t.get("content")
                    if (
                        not isinstance(content, dict)
                        or content.get("type") != "json_schema"
                        or content.get("style", "json") != "json"
                        or content.get("any_order", False)
                    ):
                        raise ValueError(
                            "GLRMask structural tags require ordered JSON schema content"
                        )
                    structures.append(
                        {
                            "begin": t["begin"],
                            "schema": content["json_schema"],
                            "end": t["end"],
                        }
                    )
                return self._compile_triggered_tags(
                    structures=structures,
                    triggers=fmt.get("triggers", []),
                    at_least_one=bool(fmt.get("at_least_one", False)),
                    stop_after_first=bool(fmt.get("stop_after_first", False)),
                    excludes=fmt.get("excludes", []),
                )
            return InvalidGrammarObject(
                "The GLRMask backend only supports legacy and triggered_tags structural_tag formats"
            )
        except (
            AssertionError,
            self.glrmask.GLRMaskError,
            ValueError,
            TypeError,
            KeyError,
            json.JSONDecodeError,
        ) as e:
            logger.error(f"Hit invalid structural_tag: {key_string=}, {e=}")
            return InvalidGrammarObject(str(e))
