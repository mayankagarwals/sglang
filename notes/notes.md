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
       ↓
stream_output
    └── pack_beam_search_output()               🟢 Changed
       ↓
       ZMQ
       ↓
DetokenizerManager
    └── decode_beam_search_output()             🟢 Changed
       ↓
       ZMQ
       ↓
TokenizerManager
    └── _build_beam_search_out_dict()           🟢 Changed
       ↓
_wait_one_response
       ↓
HTTP Response
```

We don't need to understand the rest of the code in depth. A `ScheduleBatch` object (what `running_batch` refers to) holds a list of `req` objects, each with a beam group attached. Each `req` object stays alive while its request runs.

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
token_rows = self._device_final_tokens.tolist()
cum_logprobs = self._device_final_cum_logprobs.tolist()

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

- **GPU-to-CPU transfer.** On the already-sorted path, slice to the 10 requested beams and cast their token IDs to `int32` on the GPU. In this example, the token transfer drops from 6,144 bytes (`256 × 3` `int64` IDs) to 120 bytes (`10 × 3` `int32` IDs).
- **Python object creation.** Skip creating 256 Python token lists and 256 scheduler-local `BeamResult` objects. `finalize_packed()` builds one packed result with a token buffer and a score buffer.
- **Score normalization.** All 256 cumulative log probabilities still move to the CPU. One NumPy operation normalizes them in place of 256 individual Python calculations.
- **Sorting.** Check the score order in a single pass and sort only if a score is out of order.

### Why can we skip sorting?

Every trie-constrained sequence has the same length.

```python
beam_score = cum_logprob / (num_tokens_generated ** length_penalty)
```

Dividing every score by the same positive number preserves their ranking.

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
