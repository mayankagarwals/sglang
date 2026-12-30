# Copyright 2026 SGLang Team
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
"""Beam search carrier types shared across process boundaries.

BeamSearchSequence is the per-sequence payload of the beam_results carrier
(scheduler -> detokenizer -> tokenizer manager); it must stay import-light
since io_struct pulls it into every IPC participant.
"""

from typing import Any, Dict, List, Optional

import msgspec


class BeamSearchSequence(msgspec.Struct, omit_defaults=True):
    """One beam candidate sequence; text is filled only when the sequence is
    about to be returned to the user."""

    tokens: List[int]  # generated only, no prompt
    cum_logprob: float = 0.0

    finish_reason: Optional[object] = None
    text: Optional[str] = None
    beam_score: Optional[float] = None  # length-normalized; the sort key


# Wire dtypes for PackedBeamOutput raw byte buffers (tobytes()/frombuffer()):
# - "<" (wire contract, not an optimization): explicitly declares little-endian
#   byte order (least-significant byte first) instead of leaving it to each
#   host's implicit default. Because msgpack only sees opaque raw bytes here,
#   both sides need an explicit byte-order contract; little-endian costs nothing
#   (no copy or byte-swap) on x86/ARM GPU servers as they natively store numbers
#   in little-endian. Used on both the sending and receiving ends.
# - "i4" (int32, optimization): halves D2H transfer and IPC size vs int64
#   while covering all practical vocab sizes (< 2^31).
# - "f8" (float64, parity): matches Python float precision when dividing
#   cum_logprob by num_tokens**length_penalty so finalize_packed() scores match
#   finalize() without float32 rounding loss.
PACKED_TOKEN_DTYPE = "<i4"
PACKED_SCORE_DTYPE = "<f8"


class PackedBeamOutput(msgspec.Struct, tag=True, array_like=True, omit_defaults=True):
    """Columnar fixed-length beam payload for device-history groups.

    Flat little-endian int32 tokens (num_beams, seq_len) and float64
    length-normalized scores (num_beams,) avoid allocating and serializing
    O(beam_width) BeamSearchSequence structs across IPC. Tagged and array-like
    so it participates directly in BeamSearchOutputItem unions with
    BeamSearchOutput without an outer wrapper struct.
    """

    tokens_bytes: bytes
    scores_bytes: bytes
    num_beams: int
    seq_len: int
    finish_reason: Optional[Dict[str, Any]] = None # sample: {"type": "length"}
    texts: Optional[List[str]] = None # decoded texts
