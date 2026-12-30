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
"""Beam search output carrier, along scheduler -> detokenizer -> tokenizer
manager: pack (per-leader BeamSearchOutput) -> decode (sequence texts) ->
build out dict (meta_info.beam_results).

Module-level imports stay off scheduler-only modules so the detokenizer /
tokenizer processes can import this without pulling the scheduler graph.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union

import numpy as np

from sglang.srt.beam_search.types import (
    PACKED_SCORE_DTYPE,
    PACKED_TOKEN_DTYPE,
    BeamSearchSequence,
    PackedBeamOutput,
)
from sglang.srt.managers.incremental_detokenize import DetokenizeHeader
from sglang.srt.managers.io_struct import (
    BatchEmbeddingOutput,
    BatchStrOutput,
    BatchTokenIDOutput,
    BeamSearchOutput,
    BeamSearchOutputItem,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


def _unpack_packed_tokens(packed: PackedBeamOutput) -> List[List[int]]:
    '''
    why .tolist() is needed
        tokenizer.batch_decode(rows) takes List[List[int]]. While it accepts np.ndarray, underlying rust expects List
    '''
    return (
        np.frombuffer(packed.tokens_bytes, dtype=PACKED_TOKEN_DTYPE)
        .reshape(packed.num_beams, packed.seq_len)
        .tolist()
    )


def pack_beam_search_output(req: Req) -> Optional[BeamSearchOutputItem]:
    """Top num_return sequences, best score first; None for a group that ended
    without results. Finish reasons are JSON: the carrier crosses IPC."""
    # Scheduler-side only; keep schedule_batch out of the module import graph.
    from sglang.srt.managers.req_types import FINISH_LENGTH, FINISH_MATCHED_TOKEN

    group = req.beam_group
    '''
    The older code is results = getattr(group, "final_results", None)
    This was a  guard against group not having it at all or group being none 
    now we have made a simple changing of initializing it as a variable on the beam group 
    Not something we changed, there is a check on req.beam_group not being none in the caller before also
    the PR just cleaned up the unnecessary getattr(group, "final_results", None) into direct attribute access results = group.final_results (aligning with SGLang's no-getattr-defensive rule)
    '''
    results = group.final_results
    '''
    The older final_results used to have List[BeamResult]
    Now it is that or PackedBeamOutput based on if device_history is true 
    '''
    if isinstance(results, PackedBeamOutput):
        '''
        Purely defensive
        Request admission requires 1 <= num_return <= beam_width.
        '''
        if results.num_beams <= 0:
            return None
        results.finish_reason = FINISH_LENGTH(length=results.seq_len).to_json()
        return results
    if not results:
        return None
    results = results[: group.num_return]
    sequences = []
    for r in results:
        if r.matched_token is not None:
            finish_reason = FINISH_MATCHED_TOKEN(matched=r.matched_token)
        else:
            finish_reason = FINISH_LENGTH(length=len(r.tokens))
        sequences.append(
            BeamSearchSequence(
                tokens=r.tokens,
                cum_logprob=r.cum_logprob,
                beam_score=r.beam_score,
                finish_reason=finish_reason.to_json(),
            )
        )
    return BeamSearchOutput(sequences=sequences)


'''
Used in creation of final http response by tokenizer 
'''
def beam_completion_tokens(beam_output: BeamSearchOutputItem) -> int:
    """A group's completion_tokens: the total across its returned sequences
    (the leader row's output_ids is a length placeholder, not output)."""
    if isinstance(beam_output, PackedBeamOutput):
        return beam_output.num_beams * beam_output.seq_len
    return sum(len(seq.tokens) for seq in beam_output.sequences)


def is_beam_search_batch(recv_obj: BatchTokenIDOutput) -> bool:
    return (
        recv_obj.beam_search_output is not None and len(recv_obj.beam_search_output) > 0
    )


'''
This is the detokenizer
We received BatchTokenIDOutput from Scheduler
BatchTokenIDOutput.beam_search_output: Optional[List[Optional[BeamSearchOutputItem]]]
carries a entire batch of requests 
Each of these are either PackedBeamOutput or BeamSearchOutput (for hiring 2000 beams)
'''
def decode_beam_search_output(
    recv_obj: BatchTokenIDOutput,
    headers: List[Optional[DetokenizeHeader]],
    *,
    tokenizer,
    disable_batch_decode: bool,
    trim_matched_stop: Callable,
) -> None:
    """Fill each candidate sequence's `text` in place."""
    # batch_decode takes scalar skip_special_tokens flags, so decode per
    # request; batching all would apply request 0's flags to everyone.
    '''
    This is just some cleanup. We seem to be doing the header and beam_output validation before in both disable_batch_decode
    if and else 
    '''
    for i, beam_output in enumerate(recv_obj.beam_search_output):
        '''
        per request t detokenization settings sent once by the Scheduler on a request's first output and cached by DetokenizerManager under rid
        holds stuff like skip_special_tokens
        '''
        header = headers[i]
        if beam_output is None or header is None:
            # A non-beam item of a mixed batch, or a row with no detokenize state.
            continue
        if isinstance(beam_output, PackedBeamOutput):
            '''
            Defensive. finalize_packed() already returns None if num_beams <= 0 
            also serving rejects accepting input itself
            '''
            if beam_output.num_beams <= 0:
                beam_output.texts = []
                continue
            rows = _unpack_packed_tokens(beam_output)
            if disable_batch_decode:
                beam_output.texts = [
                    tokenizer.decode(
                        row,
                        # whether to omit special tokens (like <|im_end|>, <|endoftext|>, <pad>) from the decoded text string.
                        skip_special_tokens=header.skip_special_tokens,
                        # whether to insert spaces between adjacent special tokens (e.g. "<c0> <c1> <c2>" vs "<c0><c1><c2>").
                        spaces_between_special_tokens=header.spaces_between_special_tokens,
                    )
                    for row in rows
                ]
            else:
                beam_output.texts = tokenizer.batch_decode(
                    rows,
                    skip_special_tokens=header.skip_special_tokens,
                    spaces_between_special_tokens=header.spaces_between_special_tokens,
                )
            continue

        # A group's returned beams mix stop-finished and length-finished
        # ones, so the leader's reason would trim the wrong ones.
        if disable_batch_decode:
            for beam in beam_output.sequences:
                '''
                We dont do this in new path trim_matched_stop
                trim_matched_stop() checks if a beam stopped early on a stop token (finish_reason["type"] == "stop") and trims that trailing stop token before decoding.
                PackedBeamOutput is only ever created for device_history=True groups, which are fixed-length and never stop on stop tokens
                Calling trim_matched_stop() on them would be a guaranteed no-op, so skipping it saves 14k–20k redundant Python function calls + dict lookups per wave in DetokenizerManager.
                '''
                trimmed_tokens = trim_matched_stop(
                    beam.tokens,
                    beam.finish_reason,
                    header.no_stop_trim,
                )
                beam.text = tokenizer.decode(
                    trimmed_tokens,
                    skip_special_tokens=header.skip_special_tokens,
                    spaces_between_special_tokens=header.spaces_between_special_tokens,
                )
        else:
            trimmed_tokens = [
                trim_matched_stop(
                    beam.tokens,
                    beam.finish_reason,
                    header.no_stop_trim,
                )
                for beam in beam_output.sequences
            ]
            beam_texts = tokenizer.batch_decode(
                trimmed_tokens,
                skip_special_tokens=header.skip_special_tokens,
                spaces_between_special_tokens=header.spaces_between_special_tokens,
            )
            for beam, text in zip(beam_output.sequences, beam_texts):
                beam.text = text


def build_beam_search_out(out: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten beam_results into a regular out dict: best beam at the top level,
    full list under meta_info, so _wait_one_response reuses its normal path."""
    beam_results = out.get("beam_results", [])
    if not beam_results:
        return out
    first_beam = beam_results[0]
    converted = {
        "text": first_beam.get("text", ""),
        "output_ids": first_beam.get("output_ids", []),
        "meta_info": first_beam.get("meta_info", {}).copy(),
    }
    converted["meta_info"]["beam_results"] = beam_results
    return converted

'''
in the tokenizer manager taking either BatchStrOutput or BatchTokenIDOutput and creating http response dict?
'''
def try_build_beam_search_out_dict(
    recv_obj: Union[
        BatchStrOutput,
        BatchEmbeddingOutput,
        BatchTokenIDOutput,
    ],
    i: int,
    meta_info: Dict[str, Any],
) -> Optional[dict]:
    """Build the out_dict if item `i` is a finished beam result, else None."""
    if not isinstance(recv_obj, (BatchTokenIDOutput, BatchStrOutput)):
        return None

    beam_search_output = (
        recv_obj.beam_search_output[i]
        if recv_obj.beam_search_output and i < len(recv_obj.beam_search_output)
        else None
    )
    has_beam_search = beam_search_output is not None and (
        beam_search_output.num_beams > 0 # again, guaranteed. only defensive
        if isinstance(beam_search_output, PackedBeamOutput)
        else bool(beam_search_output.sequences)
    )
    if not has_beam_search or recv_obj.finished_reasons[i] is None:
        return None

    return _build_beam_search_out_dict(beam_search_output, meta_info, recv_obj)


def _build_beam_search_out_dict(
    beam_search_output: BeamSearchOutputItem,
    meta_info: Dict[str, Any],
    recv_obj: Union[BatchStrOutput, BatchTokenIDOutput],
) -> dict:
    include_text = isinstance(recv_obj, BatchStrOutput) # if BatchStrOutput it came from detokenizer, there is text involved
    total_completion_tokens = beam_completion_tokens(beam_search_output)
    if isinstance(beam_search_output, PackedBeamOutput):
        k = beam_search_output.num_beams
        tokens = _unpack_packed_tokens(beam_search_output) # [num_beams, seq_length]
        scores = np.frombuffer(
            beam_search_output.scores_bytes, dtype=PACKED_SCORE_DTYPE
        ).tolist() # [num_beams]
        fr = beam_search_output.finish_reason
        is_fr_dict = isinstance(fr, dict) # will be true. because for us it is always {"type": "ength"}
        # Copy the shared finish_reason dict per beam so mutating one beam's
        # finish_reason doesn't alias and mutate all other beams.
        beam_results = [
            {
                "output_ids": tokens[idx],
                "meta_info": {
                    "finish_reason": fr.copy() if is_fr_dict else fr,
                    "sequence_score": scores[idx],
                },
            }
            for idx in range(k)
        ]
        if include_text: 
            texts = beam_search_output.texts or ()
            num_texts = len(texts)
            for idx, item in enumerate(beam_results):
                item["text"] = (texts[idx] or "") if idx < num_texts else ""
        first_meta = meta_info.copy()
        first_meta["completion_tokens"] = total_completion_tokens
        first_meta["finish_reason"] = fr.copy() if is_fr_dict else fr
        first_meta["sequence_score"] = scores[0]
        beam_results[0]["meta_info"] = first_meta
        return {"beam_results": beam_results}

    beam_results = []
    for idx, beam_seq in enumerate(beam_search_output.sequences):
        beam_out_dict = {"output_ids": beam_seq.tokens.copy()}
        if include_text:
            beam_out_dict["text"] = beam_seq.text if beam_seq.text else ""
        if idx == 0:
            beam_meta_info = meta_info.copy()
            # Override completion_tokens with the sum of all beam sequences,
            # since recv_obj.completion_tokens[i] only counts the first beam.
            beam_meta_info["completion_tokens"] = total_completion_tokens
        else:
            beam_meta_info = {}
        beam_meta_info["finish_reason"] = beam_seq.finish_reason
        beam_meta_info["sequence_score"] = beam_seq.beam_score
        beam_out_dict["meta_info"] = beam_meta_info

        beam_results.append(beam_out_dict)

    return {"beam_results": beam_results}
