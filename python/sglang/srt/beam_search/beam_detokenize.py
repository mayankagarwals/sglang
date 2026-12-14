"""Decode beam candidates with a token text cache for ByteLevel tokenizers."""

from typing import Any, cast
from weakref import WeakKeyDictionary

import numpy as np
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel

# A tokenizer owns its vocabulary. Drop its cache when the tokenizer is released.
_TOKEN_TEXT_CACHE: WeakKeyDictionary[
    Any, dict[tuple[bool, bool], dict[int, str | None]]
] = WeakKeyDictionary()


def _get_token_text_cache(
    tokenizer, skip_special_tokens: bool, spaces_between_special_tokens: bool
) -> dict[int, str | None] | None:
    # Per-token concatenation only matches full decode without cross-token
    # rewriting: require a fast HF tokenizer (not slow/custom Python decode),
    # clean_up_tokenization_spaces=False (cleanup edits spaces/punctuation
    # across token boundaries), and a pure ByteLevel Rust decoder.
    if not getattr(tokenizer, "is_fast", False) or getattr(
        tokenizer, "clean_up_tokenization_spaces", True
    ):
        return None
    # Require the standard Rust tokenizers.Tokenizer with a standalone ByteLevel
    # decoder (exact type, not Sequence/Strip/Metaspace/etc., which can apply
    # position- or neighbor-dependent rules like stripping a leading space only
    # at token 0).
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if type(backend) is not Tokenizer or type(backend.decoder) is not ByteLevel:
        return None
    try:
        return _TOKEN_TEXT_CACHE.setdefault(tokenizer, {}).setdefault(
            (skip_special_tokens, spaces_between_special_tokens), {}
        )
    except TypeError:
        # Some tokenizer objects cannot be weakly keyed.
        return None


def _decode_rows(
    tokenizer, rows: list[list[int]], disable_batch_decode: bool, **decode_kwargs: bool
) -> list[str]:
    if disable_batch_decode:
        return [tokenizer.decode(row, **decode_kwargs) for row in rows]
    return tokenizer.batch_decode(rows, **decode_kwargs)


def decode_beam_rows(
    tokenizer,
    token_rows: list[list[int]] | np.ndarray,
    *,
    skip_special_tokens: bool,
    spaces_between_special_tokens: bool,
    disable_batch_decode: bool,
) -> list[str]:
    """Decode one request's packed or stop-trimmed beam candidates."""
    if len(token_rows) == 0:
        return []

    packed = isinstance(token_rows, np.ndarray)
    rows = token_rows.tolist() if packed else token_rows
    decode_kwargs = {
        "skip_special_tokens": skip_special_tokens,
        "spaces_between_special_tokens": spaces_between_special_tokens,
    }
    cache = _get_token_text_cache(
        tokenizer, skip_special_tokens, spaces_between_special_tokens
    )
    if cache is None:
        return _decode_rows(tokenizer, rows, disable_batch_decode, **decode_kwargs)

    unique_ids = (
        np.unique(token_rows).tolist()
        if packed
        else {token_id for row in rows for token_id in row}
    )
    missing = [token_id for token_id in unique_ids if token_id not in cache]
    if missing:
        special_ids = set(tokenizer.all_special_ids)
        added_ids = tokenizer.added_tokens_decoder
        single_ids = []
        for token_id in missing:
            # Added and special tokens may affect surrounding text.
            if token_id in special_ids or token_id in added_ids:
                cache[token_id] = None
            else:
                single_ids.append(token_id)
        if single_ids:
            fragments = _decode_rows(
                tokenizer,
                [[token_id] for token_id in single_ids],
                disable_batch_decode,
                **decode_kwargs,
            )
            for token_id, fragment in zip(single_ids, fragments):
                # A partial UTF-8 token may form a valid character with its neighbors.
                cache[token_id] = None if "\ufffd" in fragment else fragment

    texts = [""] * len(rows)
    fallback_indices = []
    if packed and token_rows.shape[1] == 3:
        # Short fixed-length beams avoid allocating a list of fragments per row.
        for i, (a, b, c) in enumerate(rows):
            first, second, third = cache[a], cache[b], cache[c]
            if first is None or second is None or third is None:
                fallback_indices.append(i)
            else:
                texts[i] = first + second + third
    else:
        for i, row in enumerate(rows):
            fragments = [cache[token_id] for token_id in row]
            if None in fragments:
                fallback_indices.append(i)
            else:
                texts[i] = "".join(cast(list[str], fragments))

    if fallback_indices:
        decoded = _decode_rows(
            tokenizer,
            [rows[i] for i in fallback_indices],
            disable_batch_decode,
            **decode_kwargs,
        )
        for i, text in zip(fallback_indices, decoded):
            texts[i] = text
    return texts
