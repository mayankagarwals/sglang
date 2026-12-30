# SGLang wide-beam search output serialization

Optimized wide-beam search output serialization in SGLang through GPU-side token compaction and packed ZMQ IPC buffers, improving H200 inference throughput by 27% and reducing P95 latency by 25% on LinkedIn's Hiring Assistant workload while preserving exact output parity. (PR)


## How to measure 
```
 modal run benchmark_pr_58013_modal.py  --output pr58013_results.json
```
A run's json in output file is stored in pr58013_results.json
Moreover, raw terminal output from running command can be seen in notes/sample-output-terminal.txt


We also run it in parity mode using 
```
modal run benchmark_pr_58013_modal.py  --output pr58013_parity.json --parity-controls
```
Both the parity json and terminal output (sample_output-terminal-parity.txt) are available in notes

## Approximate E2E flow

```text
http_server.generate_request
       ↓
TokenizerManager.generate_request
       ↓
Scheduler.ingest_requests
       ↓
get_next_batch_to_run
       ↓
run_batch
    ├── model_worker.forward_batch_generation
    └── _relay_forward_payload
            └── BeamCoordinator.maybe_select_and_relay
                    └── Select winning beams
       ↓
process_batch_result_decode
    └── BeamCoordinator.commit_decode
            ├── group.commit_pending()
            └── _finish_group()                 🟢 Changed
                    └── finalize_packed()       🟢 New
                          creates PackedBeamOutput
       ↓
stream_output
    └── pack_beam_search_output()               🟢 Changed
    puts PackedBeamOutput/BeamSearchOutput in BatchTokenIDOutput.beam_search_output (whose type is List[Optional[BeamSearchOutputItem]]) and sends BatchTokenIDOutput over ZMQ.  
       ↓
       ZMQ
       ↓
DetokenizerManager
    └── decode_beam_search_output()             🟢 Changed
      consume and create BatchStrOutput
       ↓
       ZMQ
       ↓
TokenizerManager
    └── _build_beam_search_out_dict()           🟢 Changed
    Gets either BatchTokenIDOutput (if detokenizer skipped) or BatchStrOutput. creates http response dict from this
       ↓
_wait_one_response
       ↓
HTTP Response
```

We don't need to understand the rest of the code in depth. A `ScheduleBatch` object (what `running_batch` refers to) holds a list of `req` objects, each with a beam group attached. Each `req` object stays alive while its request runs.

### Payload & dtype trace (Request → HTTP Response)

Using the Hiring Assistant shape with `n = 3` (`252` prompt tokens, `beam_width = 2000`, `max_new_tokens = 3`, returning the top `3` beams so `completion_tokens = 3 × 3 = 9`):

#### 0. Input (`POST /generate`)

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

#### 1. Scheduler — `process_batch_result_decode()`

- **Type received:** `(batch: ScheduleBatch, result: GenerationBatchResult)`
  - `result` carries the GPU forward step metadata (`logits_output`, `next_token_ids`, `copy_done`).
  - The full `beam_width = 2000` winning tensors are on GPU inside `req.beam_group` (staged during `run_batch`):

```python
group._device_final_tokens        # torch.Tensor, dtype=int64,   device=cuda, shape=[2000, 3] (48,000 B on GPU)
# [[20042, 28738, 36911],
#  [20042, 28738, 36912],
#  [20042, 28738, 36915],
#  ... 1,997 more rows ...]

group._device_final_cum_logprobs  # torch.Tensor, dtype=float32, device=cuda, shape=[2000]
# [-42.695526, -43.530873, -44.102460, ...]   # ÷ 3 -> -14.231842, -14.510291, -14.700820
```

- **Before (`finalize()`):**
  - Copied all `2,000` rows of `int64[2000, 3]` (`48,000` B) to CPU and converted both tensors to Python lists via `.tolist()`.
  - Built `2,000` `BeamResult` objects in a Python loop (normalizing `cum / 3` one by one) and ran `results.sort(...)` even though GPU `topk(sorted=True)` already sorted them.
- **After (`finalize_packed()`):**
  - Normalizes scores in one vectorized NumPy divide (`<f8`) and checks order in `O(beam_width)`, only sorting if out of order.
  - Slices tokens to `[:3]` and casts `int64 → int32` **on the GPU** before copying to CPU (`48,000` B → `36` B D2H).
  - Stores a single `PackedBeamOutput` (`msgspec.Struct`) with zero `BeamResult` objects:
    - `tokens_bytes`: `bytes` — flat little-endian `int32` (`<i4`), shape `(3, 3)` → `36` bytes
    - `scores_bytes`: `bytes` — flat little-endian `float64` (`<f8`), shape `(3,)` → `24` bytes

#### 2. Scheduler → DetokenizerManager (ZMQ #1)

- **Type sent:** `BatchTokenIDOutput` (`msgspec.Struct`, msgpack-encoded)
- **Before (`BeamSearchOutput`):**
  - `pack_beam_search_output()` looped over `final_results[:3]` to allocate `3` `BeamSearchSequence` structs and `3` separate `finish_reason` dicts (plus unused `cum_logprob`).
  - `beam_completion_tokens()` summed `len(seq.tokens)` across every struct in Python.
  - `msgpack_encode()` traversed and framed every nested struct, list, float, and dict on the scheduler thread. *(At `n = 2000` across 8–10 concurrent requests, that was 16k–20k structs and stalled `stream_output` for >22 ms.)*
- **After (`PackedBeamOutput`):**
  - `pack_beam_search_output()` reuses `group.packed_final` in `O(1)`, attaches **one shared `finish_reason` dict**, and omits unused `cum_logprob`.
  - `beam_completion_tokens()` is just `num_beams * seq_len` (`3 * 3 = 9`).
  - `msgpack_encode()` does no per-beam traversal — it writes a binary header and `memcpy`s the two byte blobs (`36` B + `24` B) directly into ZMQ.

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

#### 3. DetokenizerManager → TokenizerManager (ZMQ #2)

- **Type sent:** `BatchStrOutput` (`msgspec.Struct`, msgpack-encoded)
- **Before (`BeamSearchOutput`):**
  - Msgpack reconstructed all `BeamSearchSequence` structs on receive.
  - `decode_beam_search_output()` ran `trim_matched_stop()` on every beam, called `tokenizer.batch_decode()`, set `beam.text` on each struct, and re-serialized every nested struct into `BatchStrOutput`.
- **After (`PackedBeamOutput`):**
  - Msgpack decodes one `PackedBeamOutput` (no per-beam struct reconstruction).
  - Skips per-beam stop-token trimming (fixed-length device-history beams always finish by length), views `tokens_bytes` as `int32[3, 3]` via `np.frombuffer`, runs `tokenizer.batch_decode()`, and attaches `texts` (`List[str]`).
  - Forwards `tokens_bytes` and `scores_bytes` untouched as raw bytes.

```json
{
  "rids": ["req-0"],
  "finished_reasons": [{ "type": "length", "length": 3 }],
  "output_strs": ["<decoded leader placeholder>"],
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

*(If `--skip-tokenizer-init` is enabled, DetokenizerManager is skipped and TokenizerManager receives `BatchTokenIDOutput` directly without `texts`.)*

#### 4. TokenizerManager → HTTP Response

- **Type returned:** Python `dict` (built by `_build_beam_search_out_dict()` + `build_beam_search_out()`) → JSON (`SGLangORJSONResponse` via `orjson_response()`)
- **Before:** Msgpack reconstructed all `BeamSearchSequence` structs a second time, and `_build_beam_search_out_dict()` iterated over them, copying each `beam_seq.tokens` list into a response dict.
- **After:** Msgpack decodes one `PackedBeamOutput`; `_build_beam_search_out_dict()` unpacks `tokens_bytes` (`<i4` → `List[List[int]]`) and `scores_bytes` (`<f8` → `List[float]`) in bulk via `np.frombuffer(...).tolist()`, pairs them with `texts` and shallow copies of the single `finish_reason` dict, and produces the **exact same HTTP JSON** (full output parity):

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

### Example at the third decode step

```python
beam_width = 256
n = 10
max_new_tokens = 3
device_history = True  # Trie head enabled
```

At the third decode step, `commit_pending()` sets the following tensors on the beam group for the 256 beams.

```python
# Each token row matches the score at the same index below, highest score first.
group._device_final_tokens = tensor([
    [101, 205, 309],
    [101, 205, 310],
    [101, 207, 311],
    ...
])  # shape [256, 3]

# select_final_topk() uses topk(sorted=True), so the highest scores come first.
group._device_final_cum_logprobs = tensor([
    -0.6,
    -0.9,
    -1.2,
    ...
])  # shape [256]
```

## Optimization 1 — `BeamGroup.finalize_packed()`

The old path used `finalize()`.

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

The new path uses `finalize_packed()`.

```python
scores = gpu_scores.cpu().numpy().astype(np.float64) / 3

tokens = gpu_tokens[:10].int().cpu().numpy()

return PackedBeamResults(
    tokens_bytes=tokens.tobytes(),
    scores_bytes=scores[:10].tobytes(),
    num_beams=10,
    seq_len=3,
)
```

`.tobytes()` returns only the raw bytes. We attach `num_beams=10` and `seq_len=3` so the receiver can reshape the token buffer to `(10, 3)`.

Both cum_logprob and matched_token being sent before are not needed in this path. Details are not necessary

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

## Optimization 2 — Columnar output over ZMQ

### Before — row-oriented representation

The legacy IPC payload stores one `BeamSearchSequence` record per returned beam.

```python
BeamSearchOutput(
    sequences=[
        BeamSearchSequence(
            tokens=[101, 205, 309],
            cum_logprob=-0.6,
            beam_score=-0.2,
            finish_reason={"type": "length", "length": 3},
        ),
        BeamSearchSequence(
            tokens=[101, 205, 310],
            cum_logprob=-0.9,
            beam_score=-0.3,
            finish_reason={"type": "length", "length": 3},
        ),
        ...
    ]
)
```

### After — columnar representation

```python
BeamSearchOutput(
    col_tokens_bytes=...,       # int32[10, 3]
    col_scores_bytes=...,       # float64[10]
    col_num_beams=10,
    col_seq_len=3,
    col_shared_finish_reason={
        "type": "length",
        "length": 3,
    },
)
```

The layout groups tokens and scores into separate buffers with shared metadata.

```text
Tokens
┌───────────────────────────────┐
│ 101 205 309 │ 101 205 310 │ … │
└───────────────────────────────┘

Scores
┌───────────────────────────────┐
│    -0.2     │    -0.3     │ … │
└───────────────────────────────┘

Shared metadata
    num_beams = 10
    seq_len   = 3
    finish_reason = length
```

### Where did we save time?

- **Scheduler packing.** `pack_beam_search_output()` reuses the result from `finalize_packed()` and attaches one shared finish reason. That skips constructing 10 `BeamSearchSequence` objects and 10 separate finish-reason dictionaries.
- **IPC encoding and decoding.** Both ZMQ hops carry the tokens and scores as two byte fields, avoiding field-by-field serialization and reconstruction of 10 nested beam records. The detokenizer adds the decoded texts and forwards the same token and score buffers to the tokenizer.
- **Detokenizer work.** The packed path skips the per-beam stop-token trimming checks because these beams all finish at the length limit.
- **Wire payload.** The packed message carries one finish reason for the group and omits the 10 raw cumulative log probabilities. That reduces the data the serializer encodes and ZMQ transfers on each hop. In this example, the token and score buffers total 200 bytes (120 for tokens and 80 for scores), plus metadata and message framing. The time saved depends on the serialized message size and IPC costs.

## Workloads and measured impact

The benchmarks use two production-derived generative retrieval shapes. Both generate three-token identifiers with wide beam search, but their models, prompts, and trie structures differ.

| Workload | Model | Input tokens | Beam width | Trie shape |
| --- | --- | ---: | ---: | --- |
| Qualification Retrieval | Qwen3-0.6B | 1,653 | 1,800 | 256 codes per level, dense branching |
| Hiring Assistant sourcing | Qwen3-1.7B | 252 | 2,000 | 8,192 codes per level, sparse branching |

The headline figures describe relative changes against the baseline. **27% higher throughput** means completing 1.27 times as many requests per second. **25% lower P95 latency** means the 95th-percentile request latency is 0.75 times the baseline. P95 is the latency at or below which 95% of measured requests completed.


## GPU-side token compaction

1. **Slicing** transfers only the valid token IDs instead of the entire padded tensor.
2. **Casting** converts token IDs from `int64` to `int32`, halving the bytes per token.
   - `int32` can represent values from `-2^31` through `2^31 - 1`. LLM vocabularies typically contain 32K–256K tokens.
   - The `torch.topk()` Python API returns `int64` indices, so the packed path casts them to `int32`.
