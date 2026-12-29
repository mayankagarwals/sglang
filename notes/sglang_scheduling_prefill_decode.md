# How SGLang Schedules Prefill and Decode

> **Self-Contained Cafe Edition — Designed to Read Away From Your Laptop**
> Grounded in SGLang's production scheduler (`python/sglang/srt/managers/` and `python/sglang/srt/mem_cache/`).
> Every concept is built from first principles, illustrated with diagrams and concrete step-by-step traces, and backed by a full glossary and self-check quiz at the end.

---

## Table of Contents

1. [Why LLM Scheduling Is Hard](#1-why-llm-scheduling-is-hard)
2. [The Three Memory Structures Behind Every Decision](#2-the-three-memory-structures-behind-every-decision)
3. [Request Lifecycle & Scheduler State](#3-request-lifecycle--scheduler-state)
4. [Normal vs. Overlap Scheduling (Hiding CPU Overhead)](#4-normal-vs-overlap-scheduling-hiding-cpu-overhead)
5. [Coffee-Table Walkthrough: Tracing 2 Requests Across Steps `t = 1..6`](#5-coffee-table-walkthrough-tracing-2-requests-across-steps-t--16)
6. [The Central Arbitrator: `get_next_batch_to_run()`](#6-the-central-arbitrator-get_next_batch_to_run)
7. [Prefill Scheduling Deep Dive](#7-prefill-scheduling-deep-dive)
   - [7.1 Queue Ranking (`SchedulePlanner` & 9 Policies)](#71-queue-ranking-scheduleplanner--9-policies)
   - [7.2 Three Clever Cache Tricks](#72-three-clever-cache-tricks)
   - [7.3 Admission Control & Memory Budgeting (`PrefillAdder`)](#73-admission-control--memory-budgeting-prefilladder)
   - [7.4 Worked Numerical Admission Example](#74-worked-numerical-admission-example)
   - [7.5 Chunked Prefill & Mixed-Chunk Batching](#75-chunked-prefill--mixed-chunk-batching)
   - [7.6 Priority Preemption & Prefill Throttling/Delayers](#76-priority-preemption--prefill-throttlingdelayers)
8. [Decode Scheduling Deep Dive](#8-decode-scheduling-deep-dive)
   - [8.1 Continuous Batching & `update_running_batch()`](#81-continuous-batching--update_running_batch)
   - [8.2 Memory Pressure, Retraction & Victim Selection](#82-memory-pressure-retraction--victim-selection)
   - [8.3 Adaptive Conservativeness (`NewTokenRatioTracker`)](#83-adaptive-conservativeness-newtokenratiotracker)
   - [8.4 Result Processing & Cache Checkpointing](#84-result-processing--cache-checkpointing)
9. [Scaling Beyond One GPU & Disaggregated Serving](#9-scaling-beyond-one-gpu--disaggregated-serving)
10. [Special Workloads: Beam Search, Speculative Decoding & Hybrid Caches](#10-special-workloads-beam-search-speculative-decoding--hybrid-caches)
11. [Self-Contained Glossary](#11-self-contained-glossary)
12. [Cafe Self-Check Quiz (With Compact Answers)](#12-cafe-self-check-quiz-with-compact-answers)
13. [Printable Tuning Cheat Sheet & Codebase Map](#13-printable-tuning-cheat-sheet--codebase-map)

---

## 1. Why LLM Scheduling Is Hard

**What breaks with naive batching?**
Suppose you group 8 user prompts into a batch and run them until all 8 finish. Request 1 finishes in 10 output tokens while Request 8 generates 500 tokens. For 490 steps, 7 of your 8 GPU slots sit wasted—and new users arriving at step 2 wait behind Request 8's entire run.

Modern LLM serving fixes this with **continuous (iteration-level) batching**: the scheduler re-evaluates what to run on *every single forward pass*. Finished requests leave immediately, and waiting requests join on the very next iteration.

Even with continuous batching, LLM inference creates a fundamental tug-of-war between **two opposite phases** sharing the same GPU and memory:

| Property | **Prefill (`ForwardMode.EXTEND`)** | **Decode (`ForwardMode.DECODE`)** |
|---|---|---|
| **What it computes** | All `L` uncached prompt tokens in parallel | 1 new token per active request (autoregressive) |
| **Hardware bottleneck** | **Compute-bound** (big matrix multiplies) | **Memory-bandwidth-bound** (streaming weights & KV cache) |
| **User-facing metric** | **TTFT** (Time To First Token) | **ITL / TPOT** (Inter-Token Latency) |
| **KV-cache impact** | Allocates a burst of `L` token slots upfront | Grows by 1 token slot per request per step |
| **Execution style** | Often eager (or bucketed prefill graphs) | Heavily **CUDA Graph** accelerated |

- If you run a huge 16,000-token prefill in one shot, every currently streaming decode user freezes for hundreds of milliseconds (terrible ITL).
- If you never interrupt decode to admit new prefills, incoming users stall (terrible TTFT), and as active decode requests finish, your decode batch shrinks and under-utilizes the GPU.
- If you admit *too many* prefills aggressively, all those requests start generating tokens simultaneously and **run out of KV-cache memory** mid-generation!

**SGLang's scheduler** is the traffic controller that solves all three tensions at once.

### Where the Scheduler Lives in SGLang

SGLang splits serving into **three separate OS processes** communicating over ZeroMQ (ZMQ) IPC sockets. Why separate processes instead of Python threads? Because Python's Global Interpreter Lock (GIL) would make text tokenization/detokenization compete with GPU kernel launching. Separate processes also pipeline work: while the GPU executes step `N+1`, the Detokenizer process decodes text for step `N`.

```text
  HTTP Client
       |
       v
+--------------------+    ZMQ (tokenized reqs)     +----------------------+
|  TokenizerManager  | --------------------------> |      Scheduler       |
|  (HTTP / asyncio)  |                             | (1 process / TP rank)|
+--------------------+                             |  - waiting_queue     |
       ^                                           |  - running_batch     |
       | ZMQ (decoded text)                        |  - RadixCache        |
       |                                           |  - ModelRunner -> GPU|
+--------------------+    ZMQ (token IDs / packed) +----------------------+
| DetokenizerManager | <--------------------------
+--------------------+
```

---

## 2. The Three Memory Structures Behind Every Decision

Before reading a single scheduling algorithm, picture the **three memory structures** sitting inside SGLang's Scheduler. Almost every scheduling rule exists to keep these three structures consistent and full—without overflowing them.

### 1. Physical KV Cache Pool (`token_to_kv_pool_allocator`)
At startup, SGLang reserves a large, fixed fraction of GPU memory (`--mem-fraction-static`) for model weights plus a giant pool of fixed-size **KV-cache token slots** (grouped into pages of `--page-size` tokens, e.g., 16 tokens/page). Each physical slot holds the Key and Value vectors for 1 token across all transformer layers.

### 2. Request-to-Token Page Table (`req_to_token_pool`)
Just like an operating system maps contiguous *virtual* addresses to scattered *physical* RAM pages, `req_to_token_pool` is a 2D GPU tensor of shape `[max_running_requests, max_context_len]`:
- Each active request gets one row index: **`req_pool_idx`**.
- Entry `req_to_token[req_pool_idx, pos]` stores the physical KV slot holding token `pos` of that request.
- This lets two requests share the exact same physical KV slots for a shared system prompt, while allocating completely separate scattered slots for their unique suffixes!

### 3. RadixCache Prefix Tree (`tree_cache`)
When requests finish (or finish prefill), SGLang does **not** immediately throw away their KV slots. Instead, it indexes them in a **Radix Tree** (compressed prefix trie) keyed by token IDs. Every tree node holds:
- `key`: a slice of token IDs (e.g., `[SysPrompt_0..499]`)
- `value`: the physical KV slot indices storing that slice
- **`lock_ref`**: an integer count of active requests currently using this prefix!

```text
  RADIX CACHE (Prefix Tree)               REQ_TO_TOKEN_POOL (Page Table)
  =========================               ==============================
          [Root]                          Row 0 (Req A, len 5):
            |                               [10, 11, 12, 40, 41]
   [System Prompt: 0..2]                     \___shared___/  \_own_/
   slots=[10,11,12]  lock_ref=2  (PINNED!)
       /             \                    Row 1 (Req B, len 4):
  [User A: 3..4]   [Old User C: 3..5]       [10, 11, 12, 55]
  slots=[40,41]    slots=[70,71,72]          \___shared___/  \own/
  lock_ref=1       lock_ref=0 (EVICTABLE!)
  (PINNED)             |                  PHYSICAL KV POOL (Allocator)
                       |                  ============================
                       +---- LRU Heap --> Free slots: [80, 81, ..., 999]
                             (reclaimable Evictable:  [70, 71, 72] (from C)
                              on demand!) Pinned:     [10,11,12,40,41,55]
```

### The Fundamental Memory Equation

This single rule governs all of SGLang's capacity math:

- **`lock_ref > 0` (Pinned):** Used by an active or admitted request. **Cannot be evicted.**
- **`lock_ref == 0` (Evictable):** Cached from completed requests. Kept alive for free prefix reuse, **but** counted as reclaimable free memory via Least-Recently-Used (LRU) eviction whenever a new request needs KV space!

Therefore, the Scheduler's **usable KV budget** at any moment is:

```text
  Usable KV Budget  =  allocator.available_size()  +  tree_cache.evictable_size()
                       (truly free physical slots)    (unlocked RadixTree leaves)
```

> **Key Intuition:** Notice what happens when Request D arrives and matches `[Old User C]` (slots `70, 71, 72`). Before checking if Request D's uncached suffix fits in memory, the scheduler **temporarily locks** `Old User C`'s node (`lock_ref: 0 -> 1`). That immediately subtracts 3 tokens from `evictable_size()` so the scheduler never foolishly counts Request D's own needed prefix as "free space it can evict"!

---

## 3. Request Lifecycle & Scheduler State

Inside `Scheduler` (`scheduler.py`), every live request belongs to **exactly one** ownership list at any instant (enforced by `ReqList` / `ListKind` invariants):

| Scheduler Field | Role |
|---|---|
| `waiting_queue` | Newly arrived (or retracted) requests waiting for prefill admission. |
| `chunked_reqs` (`self.chunked_req`) | Holds at most **one** long prompt currently mid-chunked-prefill. |
| `prefill_launched_reqs` | Requests whose final prefill chunk was launched, waiting to merge into decode. |
| `running_batch` / `running_reqs` | The active continuous-batching decode batch generating tokens step by step. |
| `last_batch` | The batch launched in the previous iteration (needed for merging & overlap). |
| `inflight_steps` | FIFO queue of `(batch.copy(), result)` already launched on GPU but not yet retired on CPU. |

### Request Lifecycle State Machine

```text
                       ZMQ Arrival (ingest_requests)
                                    |
                                    v
                          +-------------------+
            +-----------> |   waiting_queue   | <---- Retracted on Decode OOM
            |             +-------------------+       or Priority Preemption
            |                       |
   Needs more chunks                | PrefillAdder admits req
   (extend_len > chunk_budget)      | (locks matched RadixCache prefix)
            |                       v
            |         +---------------------------+
            |         | Split into chunks?        |
            |         +---------------------------+
            |             /                 \
            |           Yes                  No (whole prompt, or final chunk)
            |           /                     \
            |          v                       v
            |  +---------------+      +-----------------------+
            +--| chunked_reqs  |      | prefill_launched_reqs |
               | (keeps KV row |      +-----------------------+
               |  across steps)|                  |
               +---------------+                  | get_next_batch_to_run()
                                                  | merges -> running_batch
                                                  | (checkpoints RadixCache)
                                                  v
                                        +-------------------+
                                        |   running_batch   | <--- Decode loop
                                        |   (DECODE mode)   |     (+1 tok/step)
                                        +-------------------+
                                                  |
                                                  | EOS / max_new_tokens / abort
                                                  v
                                        +-------------------+
                                        |stream_then_release|
                                        |  1. Send via ZMQ  |
                                        |  2. Checkpoint KV |
                                        |  3. Unlock Radix  |
                                        |  4. Free row idx  |
                                        +-------------------+
```

---

## 4. Normal vs. Overlap Scheduling (Hiding CPU Overhead)

### Why Normal Scheduling Leaves GPU Bubbles

In the simple serial loop (`event_loop_normal`, enabled only if you pass `--disable-overlap-schedule`), every iteration runs synchronously:

```python
while True:
    self.ingest_requests()                      # 1. Drain ZMQ -> waiting_queue
    plan = self.get_next_batch_to_run(          # 2. Pick PREFILL/MIXED/DECODE
        running_batch=self.running_batch,
        last_batch=self.last_batch,
    )
    self.running_batch = plan.running_batch
    batch = plan.batch_to_run

    if batch:
        result = self.run_batch(batch)          # 3. Launch GPU forward
        self.process_batch_result(batch, result)# 4. Sync D2H, EOS, stream ZMQ
    else:
        self.on_idle()

    self.last_batch = batch
```

**What goes wrong?** Modern GPUs execute a small decode step in 5–15 ms, while Python scheduling + waiting for Device-to-Host (D2H) copy of token IDs + checking stop conditions + ZMQ serialization easily takes 1–5 ms on the CPU. In `event_loop_normal`, the GPU sits **completely idle** during all of step 4 and step 2!

### How Overlap Scheduling (`event_loop_overlap`, the default) Eliminates Bubbles

The core insight is **1-step-ahead pipelining**: do not wait for batch `N`'s tokens to come back to the CPU before scheduling and launching batch `N+1`!

SGLang orchestrates this across **three separate CUDA streams** (hardware command queues on the GPU that can run concurrently when independent):

1. **`schedule_stream`**: Builds batch metadata, writes page-table slots, and copies new prefill input IDs from CPU to GPU.
2. **`forward_stream`**: Runs the actual transformer model + sampling. Before starting step `N`, it waits on `schedule_stream` so metadata is ready.
3. **`copy_stream`**: Copies sampled token IDs (and optional logprobs) from GPU back to CPU (`_copy_result_to_cpu`), recording a `copy_done` CUDA event. Crucially, `forward_stream` **never waits on `copy_stream`**, so step `N+1`'s GPU compute runs in parallel with step `N`'s D2H transfer!

```text
NORMAL LOOP (--disable-overlap-schedule):
CPU: [Sched 1]          [Post 1][Sched 2]          [Post 2][Sched 3]
GPU:          [==Fwd 1==]                [==Fwd 2==]                [==Fwd 3==]
                         ^^^^^^ GPU IDLE BUBBLE ^^^^^^

OVERLAP LOOP (default):
CPU (sched): [Sched 1][Sched 2][Post 1][Sched 3][Post 2][Sched 4][Post 3]
GPU (fwd):            [====Fwd 1====][====Fwd 2====][====Fwd 3====][====Fwd 4====]
GPU (copy):                          [D2H 1]        [D2H 2]        [D2H 3]
                      ^--- Zero GPU bubbles! Post(N-1)+Sched(N+1) hide in Fwd(N)
```

### The Chicken-and-Egg Puzzle: How Does Step `N+1` Know Step `N`'s Output Token?

Wait—think about decode! Step `N+1`'s input token for Request A **is** the output token sampled at the end of Step `N`. If the CPU schedules and launches Step `N+1` *before* Step `N` finishes on the GPU, the CPU literally **does not know** what token ID to feed into Step `N+1`!

SGLang solves this cleanly with **`FutureMap`** (`overlap_utils.py`) — a GPU-resident relay array of shape `[req_pool_size]`:

1. At the end of `run_batch(N)` on `forward_stream`, `_relay_forward_payload()` writes the sampled GPU token IDs straight into `FutureMap`, indexed by each request's `req_pool_idx`:
   `future_map.output_tokens_buf[batch.req_pool_indices] = next_token_ids`
2. On the CPU, when scheduling batch `N+1`, `batch.input_ids` is left as `None` (a placeholder).
3. At the start of `run_batch(N+1)` on the **same `forward_stream`** (so GPU stream ordering guarantees step `N` has already finished writing!), `resolve_forward_inputs()` gathers the tokens entirely on the GPU without ever touching the CPU:
   `batch.input_ids = future_map.output_tokens_buf[batch.req_pool_indices]`

```python
# Simplified event_loop_overlap() in scheduler.py
while True:
    self.ingest_requests()

    # Escape hatch: drain step N-1 early if step N needs CPU-side state
    process_last_batch_early = self.should_process_last_batch_early(self.last_batch)
    if process_last_batch_early:
        pop_and_process()

    # Build batch N on CPU WHILE GPU executes batch N-1
    plan = self.get_next_batch_to_run(self.running_batch, self.last_batch)
    self.running_batch, batch = plan.running_batch, plan.batch_to_run

    # Launch batch N onto forward_stream (non-blocking)
    if batch:
        batch_result = self.run_batch(batch)
        self._apply_war_barrier()  # Fence step N+1 writes behind step N reads
        self.inflight_steps.push(InflightStep(batch.copy(), batch_result))

    # Process batch N-1's results on CPU WHILE GPU executes batch N!
    if self.last_batch and not process_last_batch_early:
        pop_and_process()
    elif batch is None:
        self.on_idle()

    self.last_batch = batch
```

### Four Crucial Safety Guards in Overlap Mode

1. **WAR (Write-After-Read) Barrier (`_apply_war_barrier`):** Because `schedule_stream` starts preparing step `N+1` while `forward_stream` is still reading shared buffers for step `N`, the scheduler makes `schedule_stream` wait on `shared_read_done_event` (recorded after step `N`'s shared reads) so step `N+1` never overwrites data step `N` is still reading.
2. **2-Iteration Tensor Keep-Alive (`record_batch_in_overlap`):** Python might garbage-collect a temporary tensor from step `N` as soon as the CPU loop moves to step `N+1`, letting PyTorch's GPU caching allocator reuse that memory *while step `N`'s kernel is still running*! SGLang pins each batch and its field snapshot in a 2-slot ring buffer (`batch_record_buf`) so tensors outlive their GPU kernels.
3. **Skip-Finishing Optimization (`_reqs_finishing_inflight`):** Suppose Request A has `max_new_tokens = 3` and step `N` (still in flight on GPU) is generating its 3rd token. Without care, step `N+1` wouldn't know Request A is done yet and would wastefully run a 4th token! SGLang checks `req.next_output_finishes_by_length()` and skips Request A from step `N+1` ahead of time.
4. **Early Processing Escape Hatch (`should_process_last_batch_early`):** Sometimes step `N+1` *genuinely* needs CPU results from step `N`—for example, a structured-output grammar finite-state machine (FSM) that must mask logits based on token `N`, a custom Python logit processor, or `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=1` (to stream the first token immediately after prefill for lowest TTFT). In those cases, the loop drains `pop_and_process()` *before* scheduling step `N+1`.

---

## 5. Coffee-Table Walkthrough: Tracing 2 Requests Across Steps `t = 1..6`

To make everything concrete, let's trace **two requests** through `event_loop_overlap()` by hand—no laptop required!

- **Request R1** arrives at `t = 1`: 100-token prompt (`[Sys_0..79, Q1_80..99]`), `max_new_tokens = 3`, `ignore_eos = True`.
- **Request R2** arrives at `t = 2`: 110-token prompt (`[Sys_0..79, Q2_80..109]`), shares the 80-token prefix with R1! `max_new_tokens = 2`, `ignore_eos = True`.
- Assume `page_size = 1`, `chunked_prefill_size = 4096`, `enable_mixed_chunk = False`, empty initial RadixCache.

```text
STEP t = 1  (R1 arrives in waiting_queue)
---------------------------------------------------------------------------
CPU Sched : R1 matches 0 tokens in RadixCache. PrefillAdder admits R1.
            Allocates row 0 + 100 KV slots. Builds Batch 1 (EXTEND: R1).
GPU Fwd   : Launches Batch 1 (prefills 100 tokens of R1 -> samples tok #1).
            Writes tok #1 into FutureMap[row 0]. Starts async D2H copy.
CPU Post  : last_batch is None -> nothing to retire yet.
State     : last_batch = Batch 1 (EXTEND: R1), inflight = [Batch 1].

STEP t = 2  (R2 arrives in waiting_queue WHILE Batch 1 is still on GPU!)
---------------------------------------------------------------------------
CPU Sched : 1. get_next_batch_to_run() merges last_batch (Batch 1: R1) into
               running_batch! R1 is now in running_batch (seq_len=100).
            2. Prefill-first! Checks waiting_queue -> sees R2!
               NOTE: Batch 1 hasn't run process_batch_result yet, so R1's
               prefix isn't in RadixCache yet! (If R2 arrived at t=3, it
               would hit 80 tokens!) Here R2 matches 0, admitted whole.
            3. Allocates row 1 + 110 KV slots. Builds Batch 2 (EXTEND: R2).
GPU Fwd   : Launches Batch 2 (prefills R2 -> samples R2 tok #1 -> FutureMap[1]).
CPU Post  : NOW retires inflight Batch 1 (R1 prefill) WHILE Batch 2 runs!
            - copy_done.synchronize() -> reads R1 tok #1 on CPU.
            - R1.output_ids = [tok1] (1 of 3; not finished).
            - checkpoint_kv_cache(R1) -> inserts R1's 100-token prefix into
              RadixCache with lock_ref = 1 (PINNED, shareable by future reqs!).
            - Streams R1 tok #1 over ZMQ to Detokenizer!

STEP t = 3  (waiting_queue is empty)
---------------------------------------------------------------------------
CPU Sched : 1. Merges last_batch (Batch 2: R2) into running_batch!
               running_batch now holds [R1 (row 0), R2 (row 1)].
            2. waiting_queue empty -> calls update_running_batch()!
            3. Allocates 1 KV slot each for R1 & R2. seq_lens -> [101, 111].
               Builds Batch 3 (DECODE: R1, R2; input_ids=None).
GPU Fwd   : resolve_forward_inputs() gathers FutureMap[[0, 1]] on GPU!
            Runs DECODE for [R1, R2] -> samples R1 tok #2, R2 tok #2.
            Writes [R1 tok #2, R2 tok #2] into FutureMap[[0, 1]].
CPU Post  : Retires Batch 2 (R2 prefill) WHILE Batch 3 runs!
            - R2.output_ids = [tok1] (1 of 2; not finished).
            - Checkpoints R2's prefix into RadixCache; streams R2 tok #1.

STEP t = 4  (Notice skip-finishing in action!)
---------------------------------------------------------------------------
CPU Sched : 1. update_running_batch() checks _reqs_finishing_inflight():
               - R2 has 1 output_id + 1 inflight step (Batch 3) == max_new(2)!
                 So R2 is EXCLUDED from Batch 4! Zero wasted GPU forward!
               - R1 has 1 output_id + 1 inflight step == 2 < 3 -> stays!
            2. Builds Batch 4 (DECODE: R1 only; seq_len -> 102).
GPU Fwd   : Runs DECODE for R1 -> samples R1 tok #3 -> FutureMap[0].
CPU Post  : Retires Batch 3 (DECODE: R1, R2):
            - R1.output_ids = [tok1, tok2] -> streams R1 tok #2.
            - R2.output_ids = [tok1, tok2] -> FINISHED (len == 2)!
            - stream_then_release(R2): sends R2 tok #2 over ZMQ, checkpoints
              R2's full KV into RadixCache, unlocks R2's leaf (lock_ref=0 ->
              now EVICTABLE!), frees row 1.

STEP t = 5
---------------------------------------------------------------------------
CPU Sched : 1. filter_batch() drops finished R2 from running_batch.
            2. _reqs_finishing_inflight(): R1 has 2 output_ids + 1 inflight
               step (Batch 4) == max_new(3)! R1 is EXCLUDED too!
            3. running_batch is empty -> batch_to_run = None!
GPU Fwd   : Nothing launched.
CPU Post  : Retires Batch 4 (DECODE: R1):
            - R1.output_ids = [tok1, tok2, tok3] -> FINISHED!
            - stream_then_release(R1): sends R1 tok #3, checkpoints full KV,
              unlocks R1's leaf (lock_ref -> 0, EVICTABLE), frees row 0.

STEP t = 6  (Server idle)
---------------------------------------------------------------------------
CPU Sched : batch = None, last_batch = None -> calls on_idle().
            Both R1 and R2's prefixes remain warm in RadixCache for future
            requests (evictable via LRU if memory is needed)!
```

Notice how clean that was:
- **Zero wasted GPU steps** on finishing requests (thanks to `_reqs_finishing_inflight`).
- **Zero CPU/GPU bubbles** during `t = 2, 3, 4` (retiring step `N-1` overlapped executing step `N`).
- **Zero CPU blocking** for next tokens (thanks to `FutureMap`).

---

## 6. The Central Arbitrator: `get_next_batch_to_run()`

Every single scheduler iteration calls **`get_next_batch_to_run(running_batch, last_batch)`** (`scheduler.py:4991`). If you memorize this one flowchart, you understand SGLang's top-level scheduling control flow:

```text
                       get_next_batch_to_run(running_batch, last_batch)
                                             |
                                             v
               +-----------------------------------------------------------+
               | 1. Handle pending chunked abort & HiCache async events    |
               | 2. If self.chunked_req is active:                         |
               |      exclude it from merge; stash_chunked_request()       |
               +-----------------------------------------------------------+
                                             |
                                             v
               +-----------------------------------------------------------+
               | 3. If last_batch was EXTEND (prefill or mixed):           |
               |      filter finished/chunked reqs out of last_batch       |
               |      move newly completed prefills -> running_reqs        |
               |      merge last_batch into running_batch                  |
               | 4. Always filter_batch() on running_batch (drop finished) |
               +-----------------------------------------------------------+
                                             |
                                             v
                        +----------------------------------------+
                        | Should defer prefill?                  |
                        | (_should_defer_prefill:                |
                        |  prefill_decode_interval > 0 AND       |
                        |  running_bs >= min_bs AND decoding)    |
                        +----------------------------------------+
                                 /                      \
                              Yes                        No
                              /                            \
                             v                              v
                     new_batch = None          get_new_batch_prefill(running_batch)
                     (join DP delayer          - Rank waiting_queue (SchedulePlanner)
                      if needed)               - Admit via PrefillAdder
                                               - Resume chunked_req first
                                               - Optionally mix running_batch
                                                 if --enable-mixed-chunk
                                                             |
                                 +---------------------------+
                                 |
                                 v
                        +-------------------+
                        | new_batch != None?|
                        +-------------------+
                           /             \
                        Yes               No
                        /                   \
                       v                     v
              ret = new_batch       If running_batch non-empty:
              (EXTEND or MIXED)       ret = update_running_batch(running_batch)
                                      (check KV -> maybe retract -> DECODE)
                                    Else:
                                      ret = None (idle)
                       \                     /
                        +-------------------+
                                  |
                                  v
               +-----------------------------------------------------------+
               | 5. DP-Attention MLP Sync (maybe_prepare_mlp_sync_batch)   |
               |    - Emits IDLE batch if peers have work & local is None  |
               |    - Converts DECODE -> 1-tok EXTEND if peers run EXTEND  |
               |      and prefill CUDA graphs are compatible               |
               | 6. Arm prefill_decode_interval if batch is EXTEND         |
               +-----------------------------------------------------------+
                                  |
                                  v
                    return NextBatchPlan(ret, running_batch)
```

### Three Subtle Invariants Worth Noting

1. **Why `running_batch.filter_batch()` runs on *every* step:** In overlap mode, a prefill batch `N` merges into `running_batch` at the start of step `N+1` *before* `process_batch_result(N)` has run. If a request finished immediately on its first token, `process_batch_result(N)` marks it finished at the end of step `N+1`, so step `N+2` must filter it out even if step `N+2` schedules another prefill.
2. **Why `running_batch.batch_is_full` exists:** Suppose 500 requests sit in `waiting_queue`, and the KV pool is full. Without a latch, every single decode step would scan and prefix-match the waiting queue just to reject all 500 requests! Instead, when prefill admission runs out of memory or request slots, it sets `running_batch.batch_is_full = True`, short-circuiting `get_new_batch_prefill()` in O(1) until any request finishes or retracts (shrinking `running_batch`), which clears `batch_is_full = False`. *(Exception: reset each pass if priority preemption or hybrid SWA is active, or if `running_batch` is empty.)*
3. **Why Prefill Wins Ties (Prefill-First Bias):** Continuous batching wants `running_batch` to stay full so decode steps achieve high GPU throughput, while keeping TTFT low. Decode ITL is protected not by starving prefill, but by **chunking prefill**, **mixing decode into prefill chunks**, **`--prefill-decode-interval`**, and **`--enable-prefill-delayer`**.

---

## 7. Prefill Scheduling Deep Dive

Prefill scheduling is cleanly separated into **Policy** (`SchedulePlanner`: *which* requests go first?) and **Mechanism** (`PrefillAdder`: *how many* requests and chunk tokens actually fit?). Nothing inside `PrefillAdder` knows or cares which scheduling policy is active.

### 7.1 Queue Ranking (`SchedulePlanner` & 9 Policies)

Before `PrefillAdder` admits anything, `SchedulePlanner.calc_priority()` (`schedule_policies/planner.py`) orders `waiting_queue` using one of 9 rankers (`schedule_policies/rankers/`):

| `--schedule-policy` | Prefix Match? | Priority Flag? | How It Ranks `waiting_queue` | Best Workload |
|---|---|---|---|---|
| **`fcfs`** *(default)* | No | Yes | Arrival order (`wait_queue_entry_time`). | Strict fairness, lowest CPU overhead. |
| **`lpm`** | Full queue | Yes | Longest cached prefix first (`-num_matched_prefix_tokens`). Uses **Bounded LPM** or FCFS fallback when queue > 128. | Multi-turn chat, agents, RAG, shared system prompts (maximizes RadixCache hits). |
| **`dfs-weight`** | Full queue | No | Depth-first tree order weighted by subtree size (`dfs_weight_order`). | Deep branching trees (Tree-of-Thought, multi-branch tool rollouts) to avoid thrashing sibling KV caches. |
| **`hrrn`** | Full queue | No | Highest Response Ratio Next: `1 + waited_tokens / uncached_len` using token-based aging. | Good short-prompt TTFT without starving long prompts. |
| **`shortest-prefill-first`** | Full queue | Yes | Ascending `uncached_work - aging_factor * waited_tokens`. Can also cap an active `chunked_req`! | Minimizing median TTFT under mixed prompt lengths. |
| **`uniboost`** | Head window (64) | No | `Phi = arrival - ln(1/(1 - exp(-gamma*alpha*work))) / gamma`. Boosts short prompts; boost decays to 0 for long prompts (no starvation). Optional `--enable-uniboost-gamma-ada` adapts `gamma` online to tail latency. | Production SLOs needing strong P99 TTFT + fast short jobs with zero starvation. |
| **`lof`** | No | Yes | Longest Output First (`-max_new_tokens`). | Offline throughput batching (starts long-decoding stragglers early). |
| **`routing-key`** | No | No | Prefers requests whose `routing_key` is most frequent in `running_batch`. | Adapter/LoRA or routed-locality workloads. |
| **`random`** | No | No | Uniform random shuffle. | Baselines / ablation benchmarks. |

### 7.2 Three Clever Cache Tricks

Three production pathologies are quietly prevented inside `SchedulePlanner`:

1. **In-Batch Prefix Caching (Preventing Cold-Start Stampedes):**
   - *What breaks without it:* 10 requests with the same 4,000-token system prompt arrive at once on a **cold** cache. All 10 match 0 tokens, get packed into the *same* prefill batch, and wastefully compute the exact same 4,000-token KV cache **10 times in parallel**!
   - *SGLang's fix (`_compute_prefix_matches`):* Any waiting request with <= 32 cached tokens (`IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD`) has its first 32 tokens inserted into a temporary simulated radix tree (`_in_batch_prefix_tree`). Only the **first** leader of each group stays at the front; all followers sharing >= 32 tokens are put in `temporary_deprioritized` (pushed to the back for this single pass). On the very next iteration—after the leader finishes prefill and checkpoints the prompt—all 9 followers get a full RadixCache hit!
2. **Bounded LPM (`BoundedLpmAdmission`, `bounded_lpm.py`):**
   - *What breaks without it:* On a backlog of 1,000 waiting requests, matching all 1,000 against RadixCache every step wastes CPU, and newly arriving high-prefix requests can overtake old low-prefix requests forever (starvation).
   - *SGLang's fix:* Once `len(waiting_queue) > 128` (`WAITING_QUEUE_PREFIX_MATCH_MAX`), Bounded LPM freezes a **64-request window** (`BOUNDED_LPM_WINDOW_SIZE = 64`) at the head of the queue, ranks and drains *only* those 64 requests (with at most one 64-req fallback batch if a member is blocked on LoRA or L3 prefetch), and only then selects the next 64.
3. **Waiting-Prefix LRU Refresh (`_touch_waiting_prefixes`):**
   - *What breaks without it:* Under FCFS (or in the unranked tail of a long queue), a waiting request's warm prefix in RadixCache has `lock_ref == 0`, so LRU eviction might evict the *next* waiting request's prefix before it ever gets admitted!
   - *SGLang's fix:* Every 32 scheduling passes, SGLang touches waiting requests' prefixes in **reverse admission order** (tail first, head last) so that if LRU must evict, it evicts requests furthest back in the queue first.

### 7.3 Admission Control & Memory Budgeting (`PrefillAdder`)

With `waiting_queue` sorted, `_get_new_batch_prefill_raw()` creates a `PrefillAdder` (`scheduler_components/prefill_admission.py`):
- **Rule 0 (Active chunk goes first):** If `self.chunked_req` exists, `adder.add_chunked_req()` runs *before* scanning `waiting_queue`. If it gets zero memory ("parked"), **no other request is admitted** this pass (`chunk_parked = True`).
- **Four independent budgets** are then checked for every candidate `req` (after skipping incompatible LoRAs, mismatched pooling modes, or unfinished HiCache L3 prefetches):

#### Budget 1: Request Row & Concurrency Cap (`get_num_allocatable_reqs`)
```python
slot_budget = min(pp_max_micro_batch_size, get_max_running_requests()) - running_bs
row_budget  = req_to_token_pool.available_size() + num_held_rows \
              - pending_beam_member_rows(running_batch) \
              - pending_beam_member_rows(admitted_reqs)
allocatable = min(slot_budget, row_budget)
# For beam search: allocatable = min(allocatable, row_budget // beam_width)
```
Hitting this cap sets `running_batch.batch_is_full = True`. (`--prefill-max-requests`, if set, also caps requests per prefill batch.)

#### Budget 2: Compute Token Budgets (`rem_input_tokens` & `rem_chunk_tokens`)
- `rem_input_tokens` starts at `max_prefill_tokens - num_mixed_decode_tokens` (default `16384`, auto-raised >= `chunked_prefill_size`).
- `rem_chunk_tokens` starts at `chunked_prefill_size - num_mixed_decode_tokens`.
- *(Without chunking, the first candidate is always allowed even if it exceeds `max_prefill_tokens`, preventing deadlock on a single huge prompt.)*

#### Budget 3: KV-Cache Memory Budget (`PrefillBudget`, `mem_cache/prefill_budget.py`)
`PrefillBudget` tracks two offsets against `avail_and_evict = allocator.available_size() + tree_cache.evictable_size()`:

```text
remaining_current = avail_and_evict - current_offset  # KV needed NOW
remaining_total   = avail_and_evict - total_offset    # KV NOW + FUTURE decode
```

At pass start, `PrefillAdder` pre-charges `total_offset` for every currently running request's expected remaining decode tokens:

```python
CLIP = 4096   # SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION
ratio = 1.0 if r.sampling_params.ignore_eos else self.new_token_ratio  # init 0.7
rem_new = r.sampling_params.max_new_tokens - len(r.output_ids)
running_offset(r) = min(rem_new, CLIP) * ratio
```
*(Why clip at 4096? A user passing `max_new_tokens=65536` who usually stops after 300 tokens shouldn't block the entire GPU. Clipping only affects admission estimation—the request can still generate all 65,536 tokens!)*

For each candidate `req`, SGLang executes `with self._lock_node(req.last_node):` (temporarily removing `req`'s own cached prefix from `evictable_size()`!) and computes its charge:

```python
total_tokens = (
    (len(req.full_untruncated_fill_ids) - req.prefix_len)  # uncached prompt
    + min(req.sampling_params.max_new_tokens, CLIP)        # decode headroom
    + per_req_token_overhead                               # +1 alignment page
    + request_slot_reserve
)
```
- **Standard requests:** Admitted if `total_tokens < remaining_total`.
- **Exact-length requests (`ignore_eos=True`, non-beam):** Because `ignore_eos` requests decode an *exact* known number of tokens, charging all of them simultaneously can be overly pessimistic. If the simple check fails, `PrefillBudget` runs **`DecodeProjection.peak_tokens()`**: it simulates all running + admitted exact-length requests finishing **fewest-tokens-left-first**, releasing their private KV and shared RadixTree nodes upon finish, to find the exact peak KV usage!

#### Budget 4: Committing Admission (`_commit_prefill_admission`)
When admitted, `req.lock = tree_cache.lock(req.last_node)` permanently pins the prefix until finish/retraction, `memory_budget.reserve()` updates `current_offset` & `total_offset` (charging `max_new_tokens = 0` for non-final chunks; decode headroom is charged when the final chunk lands), and `rem_input_tokens` / `rem_chunk_tokens` are decremented.

### 7.4 Worked Numerical Admission Example

Trace this with a pen! Suppose:
- `page_size = 16`, `chunked_prefill_size = 2048`, `enable_mixed_chunk = True`.
- `allocator.available_size() = 6,000`, `tree_cache.evictable_size() = 4,000` (usable budget = `10,000` tokens).
- `running_batch` has **4** requests, each with `max_new_tokens = 500`, `len(output_ids) = 100`, `ignore_eos = False`.
- Current `new_token_ratio = 0.7`.

1. **Initialize `PrefillAdder`:**
   - `num_mixed_decode_tokens = 4` -> `rem_chunk_tokens = 2048 - 4 = 2044`.
   - Running decode reserve: `4 * (500 - 100) * 0.7 = 1,120` tokens.
   - `total_offset = 4 + 1,120 = 1,124` -> `remaining_total = 10,000 - 1,124 = 8,876`.
2. **Candidate A:** 1,200-token prompt, **400-token RadixCache hit** (currently evictable!), `max_new_tokens = 200`.
   - Temporarily lock `A.last_node` -> `evictable_size` drops `4,000 -> 3,600`! Now `remaining_total = 9,600 - 1,124 = 8,476`.
   - Uncached `extend_len = 1200 - 400 = 800`.
   - `total_tokens = 800 + 200 + 16 = 1,016 < 8,476` -> **ADMITTED WHOLE!**
   - Remaining budgets: `rem_chunk_tokens = 2044 - 800 = 1,244`; `remaining_total = 8,476 - 1,016 = 7,460`.
3. **Candidate B:** 3,000-token prompt, 0 cache hit, `max_new_tokens = 300`.
   - KV check: `total_tokens = 3000 + 300 + 16 = 3,316 < 7,460` (fits KV pool!).
   - Chunk check: `ceil_paged(3000) = 3,008 > rem_chunk_tokens (1,244)`.
   - No `chunked_req` exists yet -> **SPLIT B!** `extend_len = floor(1244 / 16) * 16 = 1,232`.
   - **ADMITTED AS CHUNK 1** (`B` becomes `new_chunked_req`, `extend_end = 1,232`).
   - Remaining chunk budget: `rem_chunk_tokens = 1244 - 1232 = 12`.
4. **Candidate C:** 256-token prompt, 0 hit.
   - `256 > 12` AND `has_chunked_req = True` (only 1 unfinished chunked req allowed!) -> returns `AddReqResult.OTHER` -> loop stops!

**Final Batch Built:** `ForwardMode.MIXED` = `A (800)` + `B chunk 1 (1,232)` + `4 running decode reqs (4)` = **2,036 forward tokens**. Next iteration, `A` merges into `running_batch` (now 5 decode reqs), and `B` resumes at `prefix_len = 1,232`!

### 7.5 Chunked Prefill & Mixed-Chunk Batching

| Aspect | Pure Chunked Prefill (`--chunked-prefill-size N`) | Mixed-Chunk (`+ --enable-mixed-chunk`) |
|---|---|---|
| **Batch `ForwardMode`** | `ForwardMode.EXTEND` (prefill only) | `ForwardMode.MIXED` (prefill + decode together) |
| **Max active chunked reqs** | **1** (`self.chunked_req`) | **1** |
| **KV persistence across chunks** | `stash_chunked_request()` keeps `req_pool_idx` + KV pages | Same |
| **Middle-chunk output** | Discarded (`is_middle_chunk`); no token emitted until final chunk | Same (decode rows + final-chunk prefills emit normally) |
| **Decode ITL impact** | Decode pauses for 1 chunk duration (bounded by `N`) | Decode runs **in the exact same forward pass**! |
| **Automatic fallback** | Always active when `chunked_prefill_size > 0` | Gracefully skips mixing (runs pure `EXTEND`) if `return_logprob`, `input_embeds`, or beam members exist in `running_batch`, or if `running_batch.check_decode_mem()` fails (decode rows simply sit out 1 step without retracting!). |

- **How `mix_with_running()` works (`schedule_batch.py:1431`):** Runs `running_batch.prepare_for_decode()` (allocating 1 KV slot per active decode request), re-views each decode row as a 1-token extend (`prefix_len = seq_len - 1, extend_len = 1`), concatenates `out_cache_loc`, and stores `mix_running_indices` so `resolve_forward_inputs()` pulls decode tokens from `FutureMap` on GPU.
- **Short-Job Chunk Capping (`chunked_req_limit`):** Under `shortest-prefill-first` or `uniboost`, a 32K-token chunked request would normally eat the whole chunk budget across several passes while a 100-token prompt waits behind it. `SchedulePlanner.chunked_req_limit()` reserves room for waiting prompts ranked *ahead* of `chunked_req`, capping `chunked_req`'s slice to `budget - reserved` so short prompts piggyback into the same batch!

### 7.6 Priority Preemption & Prefill Throttling/Delayers

- **Priority Preemption (`PrefillAdder.preempt_to_schedule`):** When `--enable-priority-scheduling` is enabled and `running_batch.batch_is_full` blocks a high-priority waiting request, SGLang scans running requests lowest-priority-first. If victims have `priority_diff > threshold` (default `10`) and freeing them yields enough tokens, it retracts them back to `waiting_queue` and admits the high-priority request.
- **`--prefill-decode-interval K` (+ `--prefill-decode-interval-min-bs M`):** After every `EXTEND` batch, forces `K` decode-only steps before checking prefill again—provided `running_bs >= M` and at least one request is decoding (so an idle GPU never waits).
- **`--min-free-slots-delay N`:** Holds new prefills until at least `N` request slots free up, batching refills together instead of trickling 1 request in at a time.
- **`--enable-prefill-delayer` (`prefill_delayer.py`):** Primarily for **DP-Attention** (where one rank prefilling stalls decoding peers):
  - **`legacy` mode:** Delays a rank's prefill inside `PrefillAdder` up to `--prefill-delayer-max-delay-passes` (default `30`), with a KV low-watermark override or opt-in queue-ratio trigger (`--prefill-delayer-queue-min-ratio`, wall-clock cap `5000 ms`).
  - **`coalesce` mode:** Runs a deterministic DP-wide state machine (`decide_coalesce`) once per pass: enforces the decode interval -> fires immediately if no decode exists, KV >= `0.9`, TTFT cap (`200` ticks) hit, or partial-chunk cap (`100` ticks) hit -> otherwise waits to **align** all DP ranks and **fill** >= `90%` of `chunk * num_prefillable` (releasing early if pending work stalls for `10` ticks).

---

## 8. Decode Scheduling Deep Dive

When `get_next_batch_to_run()` produces no prefill batch and `running_batch` is non-empty, it calls **`update_running_batch(running_batch)`** (`scheduler.py:5966`).

### 8.1 Continuous Batching & `update_running_batch()`

```text
  update_running_batch(batch)
       |
       +-- 1. Exclude _reqs_finishing_inflight(batch)
       |      (overlap mode: reqs whose in-flight step already hits max_new_tokens)
       |      If batch now empty -> clear batch_is_full, return empty batch.
       |
       +-- 2. Check KV memory: ok = batch.check_decode_mem()
       |      Computes exact new pages needed for next step:
       |        num_tokens = sum(ceil_align(target, page_size)
       |                         - ceil_align(alloc, page_size)) + beam_members
       |      Calls allocator + RadixCache LRU eviction (evict_to_free_tokens).
       |
       +-- 3. Smart Overlap Grace Period:
       |      If NOT ok AND finishing_reqs is non-empty:
       |        return None  (skip decode for 1 step! Finishing reqs will free KV
       |                      when process_batch_result runs at end of this loop,
       |                      avoiding an unnecessary retraction!)
       |
       +-- 4. Branch on memory availability:
       |      [NOT ok] -> retract_decode(batch, request_retirer)
       |                  - Evict & requeue victims to waiting_queue
       |                  - Snap new_token_ratio UP to conservative estimate
       |      [ok]     -> new_token_ratio_tracker.decay_step()
       |                  - Slowly become more optimistic again
       |
       +-- 5. If batch shrank -> batch.batch_is_full = False
       |
       +-- 6. batch.prepare_for_decode()
              - Append beam member rows (if beam search)
              - alloc_for_decode(token_per_req=1) -> out_cache_loc
              - seq_lens += 1, seq_lens_cpu += 1, orig_seq_lens += 1
```

### 8.2 Memory Pressure, Retraction & Victim Selection

**What breaks without retraction?** Because prefill admission optimistically reserves `new_token_ratio < 1.0` of `max_new_tokens` (otherwise concurrency would be way too low), a sudden wave of long-generating responses can exhaust the entire KV pool—even after evicting *every* unlocked RadixCache leaf!

When `check_decode_mem()` still returns `False`, SGLang runs **`retract_decode()`** (`schedule_batch.py:372`):

1. **Which request gets sacrificed? (`decode_retraction_order`):**
   - **Default (`--retraction-policy length`):** Sorts running requests descending by `(len(output_ids), -len(origin_input_ids))` and **pops from the tail**. That means SGLang retracts the request with the **FEWEST generated output tokens first**, breaking ties by **LONGEST input prompt first**!
     - *Why?* Retracting a request that only generated 3 tokens throws away almost zero decode progress, and preferring a longer prompt frees the largest chunk of KV memory per victim!
   - **Priority (`--retraction-policy priority`):** Retracts **lowest-priority** requests first, using the length key as tie-breaker.
   - **Beam Search (`beam_retraction_order`):** Retracts entire beam groups atomically.

2. **What happens to a retracted victim (`RequestRetirer.retract`):**
   - Frees all its physical KV slots and `req_to_token` row **without** checkpointing into RadixCache.
   - Immediately evicts `remaining_reqs * SGLANG_RETRACT_DECODE_STEPS` (default `20` steps) from RadixCache so newly unlocked prefix nodes become usable right away.
   - Calls `req.reset_for_retract()` and pushes it back into `waiting_queue`!
   - **Does the user lose generated tokens? NO!** The request keeps its already-generated `output_ids` appended to `origin_input_ids`. When re-admitted later, it simply **re-prefills** `origin_input_ids + output_ids` in one fast compute-bound pass and seamlessly continues decoding from where it left off! (`retracted_stain = True` ensures cache-hit metrics don't double-count the re-prefill.)
   - **Safety Valve:** Always keeps at least 1 request; if even the sole remaining request cannot fit in memory, SGLang gracefully aborts it with HTTP `500` rather than crashing the server.

### 8.3 Adaptive Conservativeness (`NewTokenRatioTracker`)

How does SGLang know how aggressively to admit new prefills without constantly triggering retractions? It uses an **AIMD-like feedback controller** (`new_token_ratio_tracker.py`) reminiscent of TCP congestion control:

```text
  new_token_ratio
  1.0 |
      |
  0.7 |*  <-- init = min(0.7 * schedule_conservativeness, 1.0)
      | \     (DP-Attn multiplies schedule_conservativeness by 0.3 at startup)
      |  \
      |   \   Linear decay on every clean decode step:
      |    \  step_decay = (init - min_ratio) / 600
      |     \
  0.4 |      \       *  <-- Retraction! Ratio jumps to:
      |       \     /|      min(1.0, (sum(dec) + 20 * bs) / (sum(max_new) + 1))
      |        \   / |
      |         \ /  |\
 0.098|          *   | \_______  <-- Floor: min_ratio = init * 0.14
      +--------------------------------------------------------------> decode steps
```

- **Smooth sailing (no retractions):** Linearly decays from `0.70` down to `0.098` over 600 decode steps, steadily increasing concurrency and GPU throughput.
- **Hit KV wall (retraction):** Instantly snaps up to the surviving batch's actual decode ratio (plus a 20-step safety buffer), immediately throttling new prefills until memory drains.
- **Manual knob:** Raising `--schedule-conservativeness` (default `1.0`) scales both the starting ceiling and the floor.

### 8.4 Result Processing & Cache Checkpointing

After GPU forward finishes (or one iteration later in overlap mode), `process_batch_result()` (`batch_result_processor.py`) retires the step:

1. **Wait for D2H:** `result.copy_done.synchronize()` ensures `copy_stream`'s async copy of `next_token_ids` has landed in host RAM.
2. **Commit & Check Finish:**
   - **Prefill (`process_batch_result_prefill`):** Ignores middle chunks (`req is batch.chunked_req`). For completed prefills, appends token #1 and checks finish conditions. If still decoding, calls **`checkpoint_kv_cache(req, tree_cache)`** — inserting the prompt prefix into RadixCache while keeping it **locked** (`lock_ref >= 1`) so future requests can *immediately* share it!
   - **Decode (`process_batch_result_decode`):** Appends `row_output_ids` and calls `req.update_finish_state()` (checking EOS, stop strings/IDs, `max_new_tokens`, grammar rejection).
3. **Stream First, Release Second (`stream_then_release`):**
   - Sends token outputs over ZMQ to the DetokenizerManager via `output_streamer.stream_output()`.
   - Inside a batched `free_group_begin() / free_group_end()`, calls `request_retirer.release(req, checkpoint=True)` for every finished request:
     1. Inserts the full prompt+output KV into `tree_cache`.
     2. **Unlocks** its leaf node (`lock_ref -= 1` -> if `0`, becomes evictable by LRU while staying warm for prefix reuse!).
     3. Frees its `req_to_token_pool` row and `sampling_params_pool` entry.
4. **Cleanup:** Flushes pending HiCache host backups and updates metrics. On the next iteration, `get_next_batch_to_run()` calls `filter_batch()` to remove finished requests from `running_batch`.

---

## 9. Scaling Beyond One GPU & Disaggregated Serving

### 9.1 Tensor Parallelism (TP) Lockstep

When `--tp-size > 1`, **every TP rank runs its own `Scheduler` process**, and all TP ranks must choose the **exact same batch in the exact same order** before entering collective GPU ops (AllReduce/AllGather).
- TP rank 0 receives ZMQ requests and broadcasts them to peer TP ranks during `ingest_requests()`.
- Every policy decision must therefore be **rank-invariant**: Bounded LPM, waiting-prefix refresh, and UniBoost use deterministic step/token counters (`forward_ct`, `processed_tokens_counter`) rather than wall-clock timestamps that could skew by a microsecond between ranks and cause a deadlock!

### 9.2 Data-Parallel Attention (DP-Attn) & MLP Sync

Large MoE / MLA models (like DeepSeek) often replicate attention across DP ranks (`--enable-dp-attention`), giving each DP rank its **own KV cache, waiting queue, and running batch**, while MLP/MoE layers execute shared All-to-All collectives across **all** DP ranks.

**What breaks without coordination?** If DP rank 0 runs a forward pass while DP rank 1 has an empty queue and skips `run_batch()`, DP rank 0 hangs forever inside the MoE All-to-All! And if rank 0 runs `EXTEND` while rank 1 runs `DECODE`, CUDA graphs break.

`SchedulerDPAttnAdapter` (`scheduler_components/dp_attn.py`) fixes both every iteration:
1. **Metadata All-Gather (`MLPSyncBatchInfo.all_gather`):** All DP ranks exchange a 16-column integer row (`num_tokens`, decode/prefill CUDA graph compatibility votes, `is_extend_in_batch`, `local_forward_mode`, TBO/GC/shutdown votes).
2. **Dummy `IDLE` Batch:** If any DP rank has tokens (`max(global_num_tokens) > 0`), any empty rank builds a 0-token **`ForwardMode.IDLE`** batch so it joins the collective cleanly.
3. **Heterogeneous `DECODE -> 1-Token EXTEND` Conversion (`maybe_convert_decode_to_extend`):** If rank 0 runs `EXTEND` while rank 1 runs `DECODE`, and prefill CUDA graphs are globally compatible (with no idle rank), rank 1 re-wraps its decode rows as 1-token `EXTEND` rows (`prefix_len = seq_len - 1, extend_len = 1`). Every DP rank now stays mode-homogeneous and replays **prefill CUDA graphs** instead of falling back to slow eager mode!

### 9.3 Pipeline Parallelism (PP)

With `--pp-size > 1`, `event_loop_pp()` (`scheduler_pp_mixin.py`) keeps up to `pp_size` **micro-batches** in flight across pipeline stages (each capped by `pp_max_micro_batch_size`), passing intermediate activations (`PPProxyTensors`) down the pipeline and sampling on the last stage. With `--enable-dynamic-chunking`, `DynamicChunkSizer` profiles a startup latency model and shrinks later chunks as `history_len` grows (since attention scales with prefix length) to keep pipeline bubble time minimal.

### 9.4 Prefill–Decode Disaggregation (PD)

Even with chunked prefill, co-located prefill and decode still share the same GPU SM cores and HBM bandwidth, creating an unavoidable TTFT-vs-ITL tradeoff. **PD Disaggregation** (`--disaggregation-mode prefill` vs. `decode`) eliminates this interference entirely by running dedicated Prefill nodes and Decode nodes connected over fast RDMA/NVLink KV transfer (Mooncake / NIXL / Mori).

```text
  PREFILL ENGINE (disaggregation/prefill.py)  DECODE ENGINE (disaggregation/decode.py)
  ==========================================  ========================================

  [Arrival]                                   [Arrival]
      |                                           |
      v                                           v
  bootstrap_queue --- handshake (room, pref) -> prealloc_queue
      |              (learns decode prefix_len)  (checks KV budget, allocates
      v                                           req_to_token row + KV pages!)
  waiting_queue                                   |
      |                                           v
      | get_new_batch_prefill()               transfer_queue
      | (chunked / full EXTEND only;              | (polls until RDMA/NVLink
      |  NEVER runs DECODE!)                      |  KV pull finishes)
      v                                           |
  GPU Prefill Forward                             |
      |  (early-sends cached prefix KV            |
      |   + sends chunk / final KV) == RDMA ===>  |
      v                                           v
  transfer_queue                              get_new_prebuilt_batch()
      | (pins KV until decode confirms)       (ForwardMode.PREBUILT:
      v                                        seeds FutureMap w/ 1st token!)
  Release KV / Checkpoint Radix                   |
                                                  v
                                              Merge into running_batch
                                                  |
                                                  v
                                              Pure DECODE Loop!
                                              (update_running_batch -> DECODE)
```

- **Prefill Worker (`disaggregation/prefill.py`):** Requests handshake in `bootstrap_queue` (learning `decode_prefix_len` so prefill never re-sends KV pages already cached on the decode side!), move to `waiting_queue`, run prefill-only batches (overlapping `maybe_send_cached_prefix()` with computing the suffix!), wait in `transfer_queue` until RDMA finishes, and release KV.
- **Decode Worker (`disaggregation/decode.py`):** Never runs `PrefillAdder`! Pre-allocates KV pages + `req_to_token` rows in `prealloc_queue`, waits in `transfer_queue` for RDMA transfer, packages arrived requests into a **`ForwardMode.PREBUILT`** batch (seeding `FutureMap` with the first token already sampled on prefill!), merges straight into `running_batch`, and runs pure `DECODE` batches.
- **Decode-Side Retraction:** Because a PD decode worker cannot trivially re-prefill a retracted prompt locally, `RequestRetirer.retract()` supports **host RAM KV backup** (`backup_kv_cache`) to restore KV later without recompute, or re-bootstrapping from prefill.

---

## 10. Special Workloads: Beam Search, Speculative Decoding & Hybrid Caches

- **Beam Search (`beam_search/`):**
  - *Admission:* `get_num_allocatable_reqs()` reserves `beam_width` rows (`pending_member_rows`) for each beam leader, and `beam_decode_budget()` scales KV headroom by beam width.
  - *No Mixed-Chunk:* `_get_new_batch_prefill_raw()` automatically disables mixing whenever any request in `running_batch` has a `beam_group`.
  - *Decode & Retraction:* `prepare_for_decode()` appends beam member rows via `append_beam_tail()` before `alloc_for_decode()`. `beam_coordinator` relays GPU selections and retracts entire beam groups atomically (`beam_retraction_order`).
- **Speculative Decoding (`speculative/`):**
  - `prepare_for_decode()` delegates to `spec_prepare_for_decode()` to allocate KV slots for draft + verify tokens.
  - In overlap mode, `FutureMap` relays extra GPU buffers (`topk_p`, `topk_index`, `hidden_states`, `draft_probs`, `bonus_tokens`, `accept_lens`) and publishes mid-worker (between verify and `draft_extend`) so CPU prep overlaps even with draft extension.
- **Hybrid Sliding-Window (SWA) & Mamba/SSM Models (`mem_cache/prefill_budget.py`, `capacity.py`):**
  - Uses `SWAPrefillBudget` (separate FULL vs. window pools) or `ChainPrefillBudget` (unified shared memory priced via concrete `KVDemand` objects rather than scalar token counts).
  - Reserves recurrent **state slots** (`state_slots_fit`) alongside KV tokens, and aligns chunk cuts to `mamba_chunk_grid` so recurrent state checkpoints remain page/kernel-aligned.

---

## 11. Self-Contained Glossary

| Term | Plain-English Meaning |
|---|---|
| **TTFT** | *Time To First Token* — latency from request arrival until the first output token streams back (governed by queueing + prefill). |
| **ITL / TPOT** | *Inter-Token Latency / Time Per Output Token* — gap between consecutive decode tokens (governed by decode speed & prefill interference). |
| **KV Cache** | Stored Key & Value attention tensors for all previous tokens so decode doesn't recompute the entire prompt every step. |
| **PagedAttention / Page Size** | Allocating KV cache in fixed-size blocks (e.g., 16 tokens) via a page table (`req_to_token_pool`) to eliminate memory fragmentation. |
| **RadixCache** | SGLang's prefix trie indexing cached KV pages by token IDs, enabling zero-copy KV sharing across requests with common prefixes. |
| **Lock Refcount (`lock_ref`)** | Counter on a RadixTree node. `> 0` means pinned by active requests; `0` means evictable via LRU while staying warm for reuse. |
| **CUDA Stream** | An ordered GPU command queue. Separate streams (`schedule_stream`, `forward_stream`, `copy_stream`) allow independent GPU ops to run concurrently. |
| **CUDA Graph** | A recorded sequence of GPU kernel launches replayed in one CPU call, eliminating Python/CUDA launch overhead during decode. |
| **H2D / D2H** | *Host-to-Device* (CPU -> GPU) / *Device-to-Host* (GPU -> CPU) memory transfers over PCIe/NVLink. |
| **WAR Barrier** | *Write-After-Read Barrier* — stream sync preventing step `N+1` from overwriting shared GPU buffers still being read by step `N`. |
| **GIL / ZMQ** | Python's *Global Interpreter Lock* (why SGLang uses separate OS processes) and *ZeroMQ* (the fast IPC messaging library connecting them). |
| **AIMD** | *Additive Increase / Multiplicative Decrease* (or linear decay + step jump here) — feedback control loop used by `NewTokenRatioTracker`. |
| **DP-Attention / MoE All-to-All** | Data-Parallel Attention (independent KV caches per rank) paired with Mixture-of-Experts layers that synchronize tokens across all ranks. |
| **MLA** | *Multi-Head Latent Attention* (used in DeepSeek models) — compresses KV cache dramatically, making DP-Attention attractive. |
| **RDMA** | *Remote Direct Memory Access* — ultra-low-latency GPU/NIC memory transfer used in PD Disaggregation (Mooncake/NIXL/Mori). |
| **SWA / SSM (Mamba)** | *Sliding-Window Attention* (keeps only the last `W` tokens of KV) / *State-Space Model* (maintains fixed-size recurrent state slots instead of growing KV). |
| **TBO** | *Two-Batch Overlap* — splitting a batch into two micro-batches inside a step to overlap compute with MoE communication. |

---

## 12. Cafe Self-Check Quiz (With Compact Answers)

Cover the answers below and see how many you can explain out loud over coffee!

1. **In overlap mode, step `N+1` is launched before step `N` returns tokens to the CPU. How does step `N+1` know its input token IDs?**
   > *Answer:* Step `N` writes sampled GPU tokens into `future_map.output_tokens_buf[req_pool_indices]` at the end of `forward_stream`. Step `N+1` leaves `input_ids = None` on CPU and gathers them on GPU from `FutureMap` on the same `forward_stream` via `resolve_forward_inputs()`.

2. **Why does `PrefillAdder` temporarily lock `req.last_node` in `RadixCache` *before* checking if the candidate fits in KV memory?**
   > *Answer:* Because `Usable KV = available_size() + evictable_size()`. If the candidate matched an unlocked (`lock_ref=0`) prefix, not locking it first would double-count those prefix slots as "evictable free space" available to allocate for the candidate's own suffix!

3. **When decode runs out of KV cache and must retract a request, why does SGLang pick the request with the *fewest output tokens* (and longest prompt on ties)?**
   > *Answer:* Fewest output tokens minimizes wasted decode work; longest prompt maximizes KV slots reclaimed per victim. Plus, no generated tokens are lost—they are appended to the prompt and re-prefilled fast later.

4. **Why does a finishing request in overlap mode NOT waste an extra GPU forward step, and how can it even prevent an unnecessary retraction?**
   > *Answer:* `_reqs_finishing_inflight()` detects requests whose in-flight step already hits `max_new_tokens` and excludes them from the next batch. Better yet, if `check_decode_mem()` fails while `finishing_reqs` is non-empty, `update_running_batch()` skips decode for 1 step so those finishing requests can release their KV at the end of the iteration instead of retracting healthy requests!

5. **What pathology does "In-Batch Prefix Caching" solve when 10 identical-system-prompt requests arrive on a cold cache?**
   > *Answer:* Without it, all 10 match 0 tokens, run together in one batch, and recompute the exact same prompt 10x. With `_in_batch_prefix_tree`, only 1 leader runs now while the 9 followers are deprioritized for one step so they get a full RadixCache hit on the very next pass.

6. **What is the purpose of `running_batch.batch_is_full`?**
   > *Answer:* It's an O(1) latch set when prefill admission hits a KV or slot wall so subsequent decode steps skip scanning/ranking `waiting_queue` until a request finishes or retracts (shrinking `running_batch`).

7. **Why does `NewTokenRatioTracker` start around `0.7`, slowly decay toward `0.098`, and suddenly jump back up on retraction?**
   > *Answer:* Reserving `100%` of `max_new_tokens` wastes capacity because most replies hit EOS early. Linear decay probes for higher concurrency when memory is safe; a retraction snaps the ratio back up to the batch's actual empirical output ratio (+20-step buffer) to stop repeated OOM thrashing.

8. **Under DP-Attention, why might a rank emit a 0-token `ForwardMode.IDLE` batch, and why might it convert a `DECODE` batch into a 1-token `EXTEND` batch?**
   > *Answer:* `IDLE` batches keep empty DP ranks participating in shared MoE/MLP collectives so active peers never deadlock. Converting `DECODE -> 1-token EXTEND` keeps all DP ranks mode-homogeneous when a peer prefills so everyone can replay prefill CUDA graphs instead of falling back to eager mode.

9. **Why do TP-distributed scheduling policies avoid wall-clock timestamps and use `forward_ct` / `processed_tokens_counter` instead?**
   > *Answer:* All TP ranks run independent `Scheduler` processes that must make 100% identical admission decisions before entering NCCL collectives. Wall-clock skew between ranks could reorder queues differently and deadlock!

10. **In PD Disaggregation, why does the Prefill engine have a `bootstrap_queue` *before* `waiting_queue` and a `transfer_queue` *after* prefill?**
    > *Answer:* `bootstrap_queue` completes the handshake with the Decode worker (learning `decode_prefix_len` so prefill skips re-sending already-cached pages); `transfer_queue` keeps computed KV pinned on the Prefill GPU until RDMA pull finishes.

---

## 13. Printable Tuning Cheat Sheet & Codebase Map

### Key CLI Flags & Environment Defaults

| Knob | Default | What It Controls |
|---|---|---|
| `--schedule-policy` | `fcfs` | Queue order (`fcfs`, `lpm`, `dfs-weight`, `hrrn`, `shortest-prefill-first`, `uniboost`, `lof`, `routing-key`, `random`). |
| `--chunked-prefill-size` | GPU/model auto (`-1` off) | Max prefill tokens per step. Smaller = smoother ITL; larger = higher prefill throughput. |
| `--enable-mixed-chunk` | `False` | Co-schedule decode tokens inside chunked prefill batches (`ForwardMode.MIXED`). |
| `--max-prefill-tokens` | `16384` (auto >= chunk) | Upper cap on total tokens in a prefill batch. |
| `--max-running-requests` | auto from KV/pool | Global cap on concurrent decode reqs (split across DP ranks; runtime cap via `--max-running-requests-cap`). |
| `--prefill-max-requests` | `None` (unlimited) | Max number of requests admitted in a single prefill batch. |
| `--schedule-conservativeness` | `1.0` (`* 0.3` w/ DP-Attn) | Scales initial `new_token_ratio` (`0.7 * val`). Raise to cut retractions; lower for bigger batches. |
| `--retraction-policy` | `length` | OOM victim selection: `length` (fewest output, longest input first) or `priority`. |
| `--disable-overlap-schedule` | `False` (overlap ON) | Disables 1-step CPU/GPU overlap loop (uses `event_loop_normal`). |
| `--prefill-decode-interval` | `None` (0) | Forces `K` decode rounds after every prefill once `running_bs >= --prefill-decode-interval-min-bs`. |
| `--enable-prefill-delayer` | `False` | Aligns prefill waves across DP ranks (`legacy` or `coalesce` mode). |
| `--min-free-slots-delay` | `None` (auto DFlash) | Delays new prefills until `N` request slots free up, batching refills. |
| `SGLANG_INIT_NEW_TOKEN_RATIO` | `0.7` | Base starting ratio before multiplying by `schedule_conservativeness`. |
| `SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR` | `0.14` | Ratio floor multiplier (`min = init * 0.14`). |
| `SGLANG_NEW_TOKEN_RATIO_DECAY_STEPS` | `600` | Clean decode steps to linearly decay from `init` to `min`. |
| `SGLANG_RETRACT_DECODE_STEPS` | `20` | Safety buffer (in decode steps) used for retraction eviction & ratio reset. |
| `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION` | `4096` | Upper clip on `max_new_tokens` during KV estimation (does *not* truncate generation). |

### Symptom -> Root Cause -> Fix

| Symptom | Likely Root Cause | What to Tune |
|---|---|---|
| **Frequent `"KV cache pool is full. Retract requests."`** | `new_token_ratio` decaying too low for long-output workload, or tight KV memory. | Raise `--schedule-conservativeness` (`1.3`–`2.0`), lower `--max-running-requests`, or raise `--mem-fraction-static`. |
| **Spiky decode ITL / TPOT during prompt bursts** | Big prefill passes stalling decode. | Lower `--chunked-prefill-size` (`2048`–`4096`), try `--enable-mixed-chunk`, add `--prefill-decode-interval`, or use **PD Disaggregation**. |
| **Low RadixCache hit rate on shared prompts** | Requests admitted out of prefix order. | Use `--schedule-policy lpm` (or `dfs-weight` for branching trees); ensure `--disable-radix-cache` is off. |
| **Short prompts stuck behind long prompts** | Head-of-line blocking under `fcfs`. | Use `--schedule-policy uniboost` (+ `--enable-uniboost-gamma-ada`) or `shortest-prefill-first` + aging. |
| **Low GPU util under DP-Attention** | Ranks prefilling out of sync -> `IDLE` ranks / eager fallback. | Enable `--enable-prefill-delayer --prefill-delayer-mode coalesce` + `--prefill-decode-interval`. |
| **GPU bubbles between decode steps in traces** | Overlap off, grammar/custom-logit sync, or heavy CPU `stream_output` / ZMQ serialization. | Keep overlap ON, check `should_process_last_batch_early()`, and profile `process_batch_result` / ZMQ IPC. |

### Codebase Reading Map (When You Are Back at Your Laptop)

1. **Event loops & arbitrator:** `python/sglang/srt/managers/scheduler.py` (`event_loop_normal`, `event_loop_overlap`, `get_next_batch_to_run`, `_get_new_batch_prefill_raw`, `update_running_batch`, `run_batch`, `process_batch_result`).
2. **Policies & queue ranking:** `python/sglang/srt/managers/schedule_policies/` (`planner.py`, `bounded_lpm.py`, `rankers/*.py`).
3. **Admission & memory budgets:** `scheduler_components/prefill_admission.py`, `mem_cache/prefill_budget.py`, `scheduler_components/new_token_ratio_tracker.py`.
4. **Batch prep, mixing & retraction:** `python/sglang/srt/managers/schedule_batch.py` (`prepare_for_extend`, `mix_with_running`, `convert_decode_to_extend`, `check_decode_mem`, `retract_decode`, `prepare_for_decode`).
5. **Overlap & retirement:** `overlap_utils.py` (`FutureMap`, `resolve_forward_inputs`), `scheduler_components/batch_result_processor.py`, `scheduler_components/request_retirer.py`.
6. **Multi-GPU & Disaggregation:** `prefill_delayer.py`, `scheduler_components/dp_attn.py`, `scheduler_pp_mixin.py`, `disaggregation/prefill.py`, `disaggregation/decode.py`.
