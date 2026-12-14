import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel, Sequence, Strip
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from sglang.srt.beam_search.beam_detokenize import decode_beam_rows
from sglang.srt.beam_search.output import decode_beam_search_output
from sglang.srt.beam_search.types import (
    PACKED_SCORE_DTYPE,
    PACKED_TOKEN_DTYPE,
    BeamSearchSequence,
    PackedBeamOutput,
)
from sglang.srt.managers.incremental_detokenize import DetokenizeHeader
from sglang.srt.managers.io_struct import BeamSearchOutput
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

DECODE_SETTINGS = {
    "skip_special_tokens": True,
    "spaces_between_special_tokens": True,
}


def _tokenizer(*, cleanup=False, decoder=None):
    # Ã and © are the ByteLevel representations of the two UTF-8 bytes of é.
    vocab = {
        text: i for i, text in enumerate(("hello", "Ġworld", ".", "Ã", "©", "<eos>"))
    }
    backend = Tokenizer(WordLevel(vocab))
    backend.decoder = ByteLevel() if decoder is None else decoder
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<eos>",
        clean_up_tokenization_spaces=cleanup,
    )
    tokenizer.add_tokens(["<added>"])
    return tokenizer


def _header():
    return DetokenizeHeader(
        prompt_tail_ids=array("q"),
        no_stop_trim=False,
        http_worker_ipc=None,
        **DECODE_SETTINGS,
    )


class TestBeamDetokenize(unittest.TestCase):
    def test_packed_and_trimmed_legacy_beams_share_warm_cache(self):
        tokenizer = _tokenizer()
        rows = np.asarray([[0, 1, 2], [0, 0, 2]], dtype=PACKED_TOKEN_DTYPE)
        packed = PackedBeamOutput(
            tokens_bytes=rows.tobytes(),
            scores_bytes=np.zeros(2, dtype=PACKED_SCORE_DTYPE).tobytes(),
            num_beams=2,
            seq_len=3,
        )
        eos = tokenizer.eos_token_id
        legacy = BeamSearchOutput(
            sequences=[
                BeamSearchSequence(
                    tokens=[0, 1, eos],
                    finish_reason={"type": "stop", "matched": eos},
                )
            ]
        )
        header = _header()

        def trim_stop(tokens, finish_reason, no_stop_trim):
            if not no_stop_trim and tokens[-1] == finish_reason["matched"]:
                return tokens[:-1]
            return tokens

        with patch.object(
            tokenizer, "batch_decode", wraps=tokenizer.batch_decode
        ) as batch_decode:
            for _ in range(2):
                decode_beam_search_output(
                    SimpleNamespace(beam_search_output=[packed, legacy]),
                    [header, header],
                    tokenizer=tokenizer,
                    disable_batch_decode=False,
                    trim_matched_stop=trim_stop,
                )
                self.assertEqual(packed.texts, ["hello world.", "hellohello."])
                self.assertEqual(legacy.sequences[0].text, "hello world")

            batch_decode.assert_called_once_with([[0], [1], [2]], **DECODE_SETTINGS)

    def test_fallback_preserves_utf8_and_special_tokens(self):
        tokenizer = _tokenizer()
        added = tokenizer.convert_tokens_to_ids("<added>")
        rows = [[0, 1, 2], [3, 4, 2], [0, tokenizer.eos_token_id, added]]
        for skip_special_tokens in (False, True):
            settings = {**DECODE_SETTINGS, "skip_special_tokens": skip_special_tokens}
            expected = tokenizer.batch_decode(rows, **settings)
            self.assertEqual(expected[1], "é.")
            for disable_batch_decode in (False, True):
                with self.subTest(
                    skip_special_tokens=skip_special_tokens,
                    disable_batch_decode=disable_batch_decode,
                ):
                    self.assertEqual(
                        decode_beam_rows(
                            tokenizer,
                            np.asarray(rows, dtype=PACKED_TOKEN_DTYPE),
                            disable_batch_decode=disable_batch_decode,
                            **settings,
                        ),
                        expected,
                    )

    def test_incompatible_tokenizers_decode_full_rows(self):
        rows = [[0, 1, 2], [0, 0, 2]]
        for tokenizer in (
            _tokenizer(cleanup=True),
            _tokenizer(decoder=Sequence([ByteLevel(), Strip(" ", 1, 0)])),
        ):
            expected = tokenizer.batch_decode(rows, **DECODE_SETTINGS)
            with patch.object(
                tokenizer, "batch_decode", wraps=tokenizer.batch_decode
            ) as batch_decode:
                self.assertEqual(
                    decode_beam_rows(
                        tokenizer, rows, disable_batch_decode=False, **DECODE_SETTINGS
                    ),
                    expected,
                )
                batch_decode.assert_called_once_with(rows, **DECODE_SETTINGS)
