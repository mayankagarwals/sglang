
We will deep dive the complete optimization with the following workload for hiring 

```bash
curl -s http://127.0.0.1:30000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "input_ids": [2000, 2001, "... 252 tokens ..."],
    "sampling_params": {
      "max_new_tokens": 3,
      "ignore_eos": true,
      "beam_width": 2000,
      "n": 3
    }
  }'
```

A very high level flow : 
1. Input is received by http_server
2. TokenizerManager (object in the http server) skips tokenization as we have token ids. send it over to Scheduler via zmq
3. Scheduler has a loop running that reads from zmq. Eventually this request is read , ran on gpu, the result is stored in req.beam_group. _device_final_tokens and req.beam_group._device_final_cum_logprobs

so far nothing is changed in our optimization 

```python
group._device_final_tokens        # torch.Tensor, dtype=int64,   device=cuda, shape=[2000, 3] (48,000 B on GPU)
# [[20042, 28738, 36911],
#  [20042, 28738, 36912],
#  [20042, 28738, 36915],
#  ... 1,997 more rows ...]

group._device_final_cum_logprobs  # torch.Tensor, dtype=float32, device=cuda, shape=[2000]
# [-42.695526, -43.530873, -44.102460, ...]   # ÷ 3 -> -14.231842, -14.510291, -14.700820
```

these two variables now need to be processed sent over two ZMQ hops (scheduler -> detokenization manager and detokenization manager -> http process)

Scheduler will eventually call process_batch_result_decode. 
Within process_batch_result_decode , `finalize` is replaced with `finalize_packed` . This is optimization 1 

- **Before (`finalize()`):**
  - Copied all `2,000` rows of `int64[2000, 3]` (`48,000` B) to CPU and converted both tensors to Python lists via `.tolist()`.
  - Built `2,000` `BeamResult` objects in a Python loop (normalizing `cum / 3` one by one) and ran `results.sort(...)` even though GPU `topk(sorted=True)` already sorted them.

```python
token_rows = self._device_final_tokens.tolist() # [2000,3]
cum_logprobs = self._device_final_cum_logprobs.tolist() # [2000]

results = [
    BeamResult(
        tokens=tokens,
        cum_logprob=cum,
        beam_score=cum / 3,
        matched_token=None,
    )
    for tokens, cum in zip(token_rows, cum_logprobs)
]

results.sort(key=lambda r: r.beam_score, reverse=True)
```

- **After (`finalize_packed()`):**
  - Normalizes scores in one vectorized NumPy divide (`<f8`) and checks order in `O(beam_width)`, only sorting if out of order.
  - Slices tokens to `[:3]` and casts `int64 → int32` **on the GPU** before copying to CPU (`48,000` B → `36` B D2H).
  - Stores a single `PackedBeamOutput` (`msgspec.Struct`) with zero `BeamResult` objects:
    - `tokens_bytes`: `bytes` — flat little-endian `int32` (`<i4`), shape `(3, 3)` → `36` bytes
    - `scores_bytes`: `bytes` — flat little-endian `float64` (`<f8`), shape `(3,)` → `24` bytes





```python
scores = gpu_scores.cpu().numpy().astype(np.float64) / 3
# check scores order. if not right, sort the scores
tokens = gpu_tokens[:10].int().cpu().numpy()

return PackedBeamResults(
    tokens_bytes=tokens.tobytes(),
    scores_bytes=scores[:10].tobytes(),
    num_beams=10,
    seq_len=3,
)
```

### Where did we save time?

- **GPU-to-CPU transfer.** On the already-sorted path, slice to the n requested beams and cast their token IDs to `int32` on the GPU. In this example, the token transfer drops from 6,144 bytes (`256 × 3` `int64` IDs) to 120 bytes (`10 × 3` `int32` IDs).
- **Python object creation.** Skip creating 256 Python token lists and 256 scheduler-local `BeamResult` objects. `finalize_packed()` builds one packed result with a token buffer and a score buffer.
- **Score normalization.** All 256 cumulative log probabilities still move to the CPU. One NumPy operation normalizes them in place of 256 individual Python calculations.
- **Sorting.** Check the score order in a single pass and sort only if a score is out of order.

### Why can we skip sorting?

Every trie-constrained sequence has the same length.

```python
beam_score = cum_logprob / (num_tokens_generated ** length_penalty)
```

Dividing every score by the same positive number preserves their ranking.
Scores are already sorted in `group._device_final_cum_logprobs` (that's how we have top 2000)

---

## Moving on in `process_batch_result_decode` → `stream_output` (Optimization 2)

`process_batch_result_decode` saves the `PackedBeamOutput` returned by `finalize_packed()` onto `req.beam_group.packed_final` and then calls `stream_output()` to send the batch over **ZMQ Hop 1 (`Scheduler → DetokenizerManager`)**.

Inside `stream_output()`, the scheduler builds a `BatchTokenIDOutput` and does two things for our request:
1. `pack_beam_search_output(req)` converts the beam results into an IPC payload.
2. `send_to_detokenizer.send_output(payload)` serializes `BatchTokenIDOutput` with `msgpack` and pushes it onto the ZMQ socket.

This is **optimization 2** (columnar packed IPC instead of row-oriented `BeamSearchSequence` structs).

- **Before (`BeamSearchOutput` with `BeamSearchSequence` list):**
  - `pack_beam_search_output()` sliced `group.final_results[:3]` and looped over every returned beam in Python to build `3` `FINISH_LENGTH` dicts and `3` `BeamSearchSequence` structs (also carrying `cum_logprob`, which is never used downstream).
  - To populate `completion_tokens` (the total generated tokens across all `n` returned beams, used for metrics and `meta_info.completion_tokens`), `beam_completion_tokens()` had to loop over all structs again in Python: `sum(len(seq.tokens) for seq in beam_output.sequences)` — because general beam search allows beams to stop early at different lengths.
  - `msgpack_encode()` had to recursively walk and frame every `BeamSearchSequence`, its token `list[int]`, two `float`s, and its `finish_reason` `dict` synchronously on the scheduler thread.

```python
# Old pack_beam_search_output()
results = group.final_results[:3]
sequences = [
    BeamSearchSequence(
        tokens=r.tokens,                                        # [20042, 28738, 36911]
        cum_logprob=r.cum_logprob,                              # -42.695526 (unused downstream)
        beam_score=r.beam_score,                                # -14.231842
        finish_reason=FINISH_LENGTH(length=len(r.tokens)).to_json(),  # fresh dict per beam
    )
    for r in results
]
return BeamSearchOutput(sequences=sequences)
```

- **After (`PackedBeamOutput`):**
  - `pack_beam_search_output()` reuses `group.packed_final` directly in `O(1)`, attaches **one shared `finish_reason` dict** for the whole group, and drops unused `cum_logprob`.
  - Since every device-history beam has the same fixed length `seq_len`, `beam_completion_tokens()` becomes a single integer multiply: `packed.num_beams * packed.seq_len` (`3 * 3 = 9`).
  - `msgpack_encode()` does **zero per-beam traversal** — it writes a binary length header and `memcpy`s the two contiguous byte buffers (`36` B + `24` B) directly into the ZMQ buffer.

```python
# New pack_beam_search_output()
packed = group.packed_final
packed.finish_reason = FINISH_LENGTH(length=packed.seq_len).to_json()
return packed
```

What actually goes across **ZMQ Hop 1 (`BatchTokenIDOutput`)**:

```json
{
  "rids": ["req-0"],
  "finished_reasons": [{ "type": "length", "length": 3 }],
  "completion_tokens": [9],
  "beam_search_output": [
    {
      "__type__": "PackedBeamOutput",
      "tokens_bytes": "<36 raw bytes: int32[3, 3] -> [[20042, 28738, 36911], [20042, 28738, 36912], [20042, 28738, 36915]]>",
      "scores_bytes": "<24 raw bytes: float64[3]  -> [-14.231842, -14.510291, -14.700820]>",
      "num_beams": 3,
      "seq_len": 3,
      "finish_reason": { "type": "length", "length": 3 },
      "texts": null
    }
  ]
}
```

### Where did we save time?

- **Scheduler Python packing.** Instead of allocating `n` `BeamSearchSequence` structs + `n` `finish_reason` dicts + running a Python loop for `completion_tokens`, we do `O(1)` work per request (no per-beam allocations, no GC pressure).
- **IPC serialization (`sock_send` / `msgpack_encode`).** Instead of walking and framing `n` nested structs/lists/dicts, `msgpack` `memcpy`s two flat byte buffers.
- **Why this mattered so much in the profiler trace:** When a production wave returns `n = 2,000` beams across `8–10` concurrent requests (`16,000–20,000` sequences in one `stream_output` call), the old path allocated ~40k–60k Python objects and serialized them synchronously on the scheduler thread, creating a **>22 ms** GPU stall under `scheduler.stream_output`. With `PackedBeamOutput`, that drops to **~1 ms**.

---

## ZMQ Hop 1 → `DetokenizerManager` → ZMQ Hop 2 (Optimization 3)

`DetokenizerManager` reads `BatchTokenIDOutput` from ZMQ in `handle_batch_token_id_out()`, calls `decode_beam_search_output()` to decode token IDs into strings, and forwards the result inside a `BatchStrOutput` over **ZMQ Hop 2 (`DetokenizerManager → TokenizerManager`)**.

*(Note: if `--skip-tokenizer-init` is enabled, this entire process is skipped and `Scheduler` sends `BatchTokenIDOutput` directly to `TokenizerManager`.)*

- **Before (`BeamSearchOutput`):**
  - `msgpack` had to deserialize and reconstruct all `n` `BeamSearchSequence` structs (and their token lists + finish-reason dicts) just to read the tokens.
  - `decode_beam_search_output()` ran `trim_matched_stop()` on every single beam (checking if each beam stopped on a stop token and slicing it), even though device-history beams are fixed-length and never stop early.
  - After `tokenizer.batch_decode()`, it assigned `beam.text = text` on every `BeamSearchSequence` and re-serialized all `n` nested structs into `BatchStrOutput` for ZMQ Hop 2.

```python
# Old decode_beam_search_output()
trimmed_tokens = [
    trim_matched_stop(beam.tokens, beam.finish_reason, header.no_stop_trim)
    for beam in beam_output.sequences
]
beam_texts = tokenizer.batch_decode(
    trimmed_tokens,
    skip_special_tokens=header.skip_special_tokens,
    spaces_between_special_tokens=header.spaces_between_special_tokens,
)
for beam, text in zip(beam_output.sequences, beam_texts):
    beam.text = text
```

- **After (`PackedBeamOutput`):**
  - `msgpack` decodes a single `PackedBeamOutput` — zero per-beam struct reconstruction.
  - Skips per-beam `trim_matched_stop()` completely (every beam finished by length).
  - Interprets `tokens_bytes` as `int32[3, 3]` with `np.frombuffer`, calls `tokenizer.batch_decode()`, and writes the resulting `List[str]` directly to `beam_output.texts`.
  - Forwards `tokens_bytes` and `scores_bytes` **untouched** as raw bytes inside `BatchStrOutput`.

```python
# New decode_beam_search_output()
rows = (
    np.frombuffer(beam_output.tokens_bytes, dtype="<i4")
    .reshape(beam_output.num_beams, beam_output.seq_len)
    .tolist()
)
beam_output.texts = tokenizer.batch_decode(
    rows,
    skip_special_tokens=header.skip_special_tokens,
    spaces_between_special_tokens=header.spaces_between_special_tokens,
)
```

What actually goes across **ZMQ Hop 2 (`BatchStrOutput`)**:

```json
{
  "rids": ["req-0"],
  "finished_reasons": [{ "type": "length", "length": 3 }],
  "output_strs": ["..."],
  "completion_tokens": [9],
  "beam_search_output": [
    {
      "__type__": "PackedBeamOutput",
      "tokens_bytes": "<same 36 raw bytes: int32[3, 3]>",
      "scores_bytes": "<same 24 raw bytes: float64[3]>",
      "num_beams": 3,
      "seq_len": 3,
      "finish_reason": { "type": "length", "length": 3 },
      "texts": [
        "<decoded text of beam 0>",
        "<decoded text of beam 1>",
        "<decoded text of beam 2>"
      ]
    }
  ]
}
```

### Where did we save time?

- **ZMQ receive + re-send.** Avoids deserializing and re-serializing `n` nested `BeamSearchSequence` structs on this hop; `tokens_bytes` and `scores_bytes` pass straight through as opaque bytes.
- **No per-beam stop-trimming.** Skips `n` calls to `trim_matched_stop()` because fixed-length device-history beams never hit stop tokens.

---

## ZMQ Hop 2 → `TokenizerManager` → HTTP Response (Optimization 4)

Inside the HTTP server process, `TokenizerManager._handle_batch_output()` receives `BatchStrOutput` from ZMQ, calls `try_build_beam_search_out_dict()` → `_build_beam_search_out_dict()`, appends the result dict to `state.out_list`, and wakes the waiting HTTP coroutine via `state.event.set()`.

`_wait_one_response()` wakes up, calls `build_beam_search_out(out)` to promote beam 0 to the top level while keeping all beams under `meta_info.beam_results`, and yields the Python `dict` to `http_server.serve_generate_request()`, which returns it as JSON via `orjson_response(ret)`.

- **Before (`BeamSearchOutput`):**
  - `msgpack` had to deserialize and reconstruct all `n` `BeamSearchSequence` structs a **second** time on receive.
  - `_build_beam_search_out_dict()` looped through `beam_search_output.sequences`, copying each `beam_seq.tokens` list (`beam_seq.tokens.copy()`) and populating each beam's dict one by one.

```python
# Old _build_beam_search_out_dict()
beam_results = []
for idx, beam_seq in enumerate(beam_search_output.sequences):
    beam_out_dict = {
        "output_ids": beam_seq.tokens.copy(),
        "text": beam_seq.text if beam_seq.text else "",
        "meta_info": ...,  # finish_reason + sequence_score (plus full meta_info on idx == 0)
    }
    beam_results.append(beam_out_dict)
```

- **After (`PackedBeamOutput`):**
  - `msgpack` decodes a single `PackedBeamOutput` (no per-beam struct allocation).
  - `_build_beam_search_out_dict()` unpacks `tokens_bytes` (`<i4`) and `scores_bytes` (`<f8`) in bulk via `np.frombuffer(...).tolist()` — only at the very end when building the final user-facing JSON dicts — and shallow-copies the shared `finish_reason` dict so beam entries don't alias each other.

```python
# New _build_beam_search_out_dict()
tokens = (
    np.frombuffer(beam_search_output.tokens_bytes, dtype="<i4")
    .reshape(k, seq_len)
    .tolist()
)
scores = np.frombuffer(beam_search_output.scores_bytes, dtype="<f8").tolist()
copy_fr = _finish_reason_copier(beam_search_output.finish_reason)

beam_results = [
    {
        "output_ids": tokens[idx],
        "text": texts[idx],
        "meta_info": (
            first_meta
            if idx == 0
            else {"finish_reason": copy_fr(), "sequence_score": scores[idx]}
        ),
    }
    for idx in range(k)
]
```

And the final **HTTP Response JSON** (`SGLangORJSONResponse`) returned to `curl` is **byte-for-byte identical** to before:

```json
{
  "text": "<decoded text of top beam>",
  "output_ids": [20042, 28738, 36911],
  "meta_info": {
    "id": "...",
    "prompt_tokens": 252,
    "completion_tokens": 9,
    "e2e_latency": 0.123,
    "finish_reason": { "type": "length", "length": 3 },
    "sequence_score": -14.231842,
    "beam_results": [
      {
        "output_ids": [20042, 28738, 36911],
        "text": "<decoded text of beam 0>",
        "meta_info": {
          "id": "...",
          "prompt_tokens": 252,
          "completion_tokens": 9,
          "finish_reason": { "type": "length", "length": 3 },
          "sequence_score": -14.231842
        }
      },
      {
        "output_ids": [20042, 28738, 36912],
        "text": "<decoded text of beam 1>",
        "meta_info": {
          "finish_reason": { "type": "length", "length": 3 },
          "sequence_score": -14.510291
        }
      },
      {
        "output_ids": [20042, 28738, 36915],
        "text": "<decoded text of beam 2>",
        "meta_info": {
          "finish_reason": { "type": "length", "length": 3 },
          "sequence_score": -14.700820
        }
      }
    ]
  }
}
```

### Where did we save time?

- **ZMQ receive in the HTTP process.** Skips reconstructing `n` `BeamSearchSequence` structs from `msgpack` on the asyncio event-loop thread.
- **Deferred unpacking.** Per-beam Python dicts are only materialized once—right before `orjson` serializes the HTTP response—instead of being built, serialized, and rebuilt across all three processes (`Scheduler → DetokenizerManager → TokenizerManager`).

---

## End-to-End Summary

| Stage | Before | After | Key Win |
| --- | --- | --- | --- |
| **1. `finalize_packed()`** (Scheduler) | Copy `int64[2000, 3]` (48 KB) to CPU, build 2,000 `BeamResult`s, Python sort | GPU slice `[:3]` + `int32` cast (36 B D2H), vectorized `<f8` scores, `O(beam_width)` sorted check | Smaller D2H transfer, no `BeamResult` churn or redundant sort |
| **2. `stream_output()` / ZMQ #1** (Scheduler → Detokenizer) | Allocate `n` `BeamSearchSequence`s + `n` finish dicts, msgpack-encode every struct | Reuse `PackedBeamOutput`, 1 shared `finish_reason`, `memcpy` raw `bytes` | Eliminates scheduler CPU/GC stall (>22 ms → ~1 ms at wide beam) |
| **3. `decode_beam_search_output()` / ZMQ #2** (Detokenizer → Tokenizer) | Decode `n` structs, `trim_matched_stop()` per beam, re-encode `n` structs | Decode 1 `PackedBeamOutput`, skip stop-trim, batch-decode `tokens_bytes`, forward raw bytes | Less msgpack CPU + no redundant stop checks |
| **4. `_build_beam_search_out_dict()`** (Tokenizer → HTTP) | Decode `n` structs again, copy token lists into response dicts | Decode 1 `PackedBeamOutput`, bulk `np.frombuffer().tolist()`, build exact same JSON | Faster event loop + exact output parity |
