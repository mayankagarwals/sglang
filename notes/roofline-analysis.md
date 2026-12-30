# Roofline Analysis — Wide-Beam Generative Retrieval on H200

Framed using the *How to Scale Your Model* mental model:

$$T_{\text{wave}} = \max(T_{\text{math}},\; T_{\text{HBM}}) + T_{\text{host (unoverlapped)}}$$

---

## TLDR — Hiring (`Qwen3-1.7B`, 1× H200, concurrency = 8, `beam_width = 2000`, `T = 252`, `d = 2048`, `max_new_tokens = 3`)

1. **H200 ridge point:** `989 TFLOP/s ÷ 4.8 TB/s ≈ 200` tokens (`B_crit`).
2. **Wave shape:** 1 prefill (`8 × 252 ≈ 2k` tok) + 2 wide decode steps (`B = 8 × 2,000 = 16,000` rows each) = **`~34k` tokens/wave**.
3. **Two GPU components per wave:**

   - **Linear layers — MLP + QKV/O + LM Head (compute-bound in both prefill & decode):**
     - For any BF16 linear layer `[B, D] × [D, F]`, compute is `2 · B · D · F` FLOPs and weight HBM transfer is `2 · D · F` bytes → arithmetic intensity $I = \frac{2BDF}{2DF} = \mathbf{B}$.
     - Both prefill (`B = 2,016 > 206`) and wide-beam decode (`B = 16,000 > 206`) exceed the H200 ridge point → **compute-bound**.
     - **Compact Trie-Head** streams `logsumexp` (FlashAttention-style) and keeps only the active codebook slice for masking/`topk`, so the LM head (`0.31B` params = ~18% of `Qwen3-1.7B` due to the 152k vocab — unlike 70B+ models where it's ~1%) also stays a compute-bound linear layer.
     - Counting total `1.7B` params on the 2 decode steps (`32k` tok) + `1.4B` non-embedding params on prefill (`2k` tok):
       `(2 × 1.72B × 32k + 2 × 1.41B × 2k) ≈ 116 TFLOPs ÷ 989` ≈ **`~117 ms`** (+ `~3–5 ms` compact trie masking/`topk` ≈ **`~120 ms`**).

   - **Attention (negligible in both memory and compute):**
     - *KV cache per token (BF16, $L=28$, $n_{\text{kv}}=8$, $d_{\text{head}}=128$):*
       $$2_{\text{K,V}} \times 28 \times 8 \times 128 \times 2\text{ B} = 114{,}688\text{ B} \approx \mathbf{112\text{ KB/tok}}$$
       1 prompt of `T = 252` tokens has KV size `252 × 112 KB ≈ 28.2 MB`.
     - *Memory (HBM KV transfer):* normally each of the `B = 16,000` beams reads its prompt KV independently (`B × KV_prompt`). With **Shared-Context Attention** (128 beams share one prompt KV read), HBM traffic drops to `(B / 128) × KV_prompt`:
       $$\frac{16{,}000}{128} \times 28.2\text{ MB} = 125 \times 28.2\text{ MB} \approx \mathbf{3.5\text{ GB/step}}$$
       Across 2 decode steps: `7.0 GB ÷ 4.8 TB/s ≈ 1.5 ms` → **negligible**.
     - *Compute (Attention vs. MLP FLOPs per token per layer):*
       - **MLP:** 2 matrices of `[d, 4d]` (or 3 SwiGLU matrices of `[d, 8d/3]`) → $2 \times (2 \cdot 4d^2) = \mathbf{16 d^2}$ FLOPs.
       - **Attention:** $QK^T$ (`2Td`) + $PV$ (`2Td`) = $\mathbf{4Td}$ FLOPs in decode; half of that ($\mathbf{2Td}$) in causal prefill due to the lower-triangular mask.
       - **Ratio:** $\dfrac{2Td}{16d^2} = \mathbf{\dfrac{T}{8d}}$ (prefill) and $\dfrac{4Td}{16d^2} = \mathbf{\dfrac{T}{4d}}$ (decode).
       - At `T = 252, d = 2,048`: `252 / (4 × 2,048) ≈ 3%` (`~2 ms`) → **negligible vs. MLP**.

4. **The Punchline (GPU vs. Host Roof):**
   - **GPU floor:** `~120 + ~2` ≈ **`~122 ms`** at 100% MFU (**`~220 ms`** realistic at ~55% MFU).
   - **Measured Pre-PR:** **`354 ms/wave`** → **~130 ms was unoverlapped Python CPU/IPC (`T_host`)**, not GPU!
   - **Post-PR #58013:** **`303 ms/wave`** (−51 ms, **+17% QPS** on 1.7B; **+32% QPS** on 0.6B Qualification, where fixed `T_host` is an even bigger slice of the smaller model's ~115 ms GPU time).
   - **Remaining ~80 ms gap** is still `T_host` (detokenizing 16k SIDs + building ~48k Python JSON dicts on the HTTP event loop) — proving the next wins are host-side, not CUDA kernels.

---

## 1. Hardware Roofline (1× NVIDIA H200 SXM, BF16)

| Parameter | Value |
| --- | ---: |
| Peak BF16 Tensor Core compute ($C_{\text{peak}}$) | **989 TFLOP/s** |
| HBM3e bandwidth ($B_{\text{HBM}}$) | **4.8 TB/s** |
| **Ridge point / critical batch size** ($B_{\text{crit}} = C_{\text{peak}} / B_{\text{HBM}}$) | **~206 FLOPs/byte** ($\approx 206$ tokens in BF16) |

**Rule of thumb (BF16 matmuls):** a weight matrix multiply does $2$ FLOPs per $2$-byte parameter ($1$ FLOP/byte per token), so it is **HBM-bound** when tokens/step $T < 206$ and **compute-bound** when $T > 206$.

---

## 2. Workload Shapes (1 Wave = $G = 8$ Concurrent Requests, `max_new_tokens = 3`)

Each wave runs **1 prefill** ($G \times S$ tokens) + **2 wide-beam decode steps** ($G \times K$ active rows each; depth 0 comes from prefill, depths 1 & 2 are wide decode):

| Property | Qualification (`Qwen3-0.6B`) | Hiring (`Qwen3-1.7B`) |
| --- | ---: | ---: |
| Non-embedding params ($N_{\text{non-embed}}$: MLP + $Q,K,V,O$ projections) | ~0.44B (0.88 GB BF16) | ~1.41B (2.82 GB BF16) |
| Layers ($L$) / Query heads ($n_q$) / KV heads ($n_{\text{kv}}$) / $d_{\text{head}}$ | 28 / 16 / 8 / 128 | 28 / 16 / 8 / 128 |
| KV cache per token (BF16) | 112 KB/tok | 112 KB/tok |
| Prompt length ($S$) → 1 prompt KV size | 1,653 tok → **185 MB** | 252 tok → **28.2 MB** |
| Beam width ($K$) → Decode batch ($B_{\text{dec}} = 8K$ ) | 1,800 → **14,400 rows** | 2,000 → **16,000 rows** |
| Total tokens (over prefill and two decode steps) /wave ($8S + 2 \times 8K$) | **42,024 tok** | **34,016 tok** |
| Returned sequences/wave ($8K$) | **14,400** | **16,000** |

---

## 3. Component Roofline per Wave — Hiring (`Qwen3-1.7B`)

### A. MLP + Attention Projections (Weight Matmuls) — **Compute-Bound**
For any BF16 linear layer `X [B, D] @ W [D, F]`, FLOPs are $2 \cdot B \cdot D \cdot F$ and reading the BF16 weight matrix transfers $2 \cdot D \cdot F$ bytes (2 bytes/param), so arithmetic intensity simplifies directly to the token batch size $B$:

$$AI_{\text{linear}} = \frac{2 \cdot B \cdot D \cdot F}{2 \cdot D \cdot F} = \mathbf{B}\text{ FLOPs/byte}$$

A linear layer is compute-bound whenever $B > B_{\text{crit}} \approx 206$. Unlike normal decode at concurrency 8 ($B = 8 \ll 206$, deeply memory-bound), both **prefill** ($B = 8 \times 252 = 2{,}016 > 206$) and **wide-beam decode** ($B = 8 \times 2{,}000 = 16{,}000 \gg 206$) sit well past the ridge point — **firmly compute-bound**:

$$T_{\text{linear}} = \frac{2 \cdot N_{\text{non-embed}} \cdot T_{\text{wave}}}{C_{\text{peak}}}$$

- **Hiring (`Qwen3-1.7B`):** $2 \times 1.41\text{B} \times 34{,}016 = 95.9\text{ TFLOPs} \;\Rightarrow\; \mathbf{97.0\text{ ms}}$

### B. Attention ($QK^T$ and $PV$ over KV Cache) — **HBM-Bound → Compute-Bound via Shared-Context Attention**
Covering **both prefill and the 2 decode steps** (`28.2 MB` KV cache per 252-token prompt; $4 \cdot L \cdot n_q \cdot d_{\text{head}} = 4 \times 28 \times 16 \times 128 = 229{,}376$ FLOPs per query–KV pair):

- **Prefill (`8` prompts of `252` tokens):** writes each prompt's KV cache once (`8 × 28.2 MB = 226 MB` → `< 0.05 ms` HBM) and runs causal attention ($8 \times \frac{252^2}{2} \times 229{,}376 = 0.06\text{ TFLOPs} \Rightarrow \mathbf{0.06\text{ ms}}$) — negligible.
- **2 wide-beam decode steps (`B = 16,000` beams attending to their `28.2 MB` prompt KV cache):**
  - *Without Shared-Context Attention* (each beam re-reads its prompt KV independently): $2 \text{ steps} \times 16{,}000 \times 28.2\text{ MB} = \mathbf{902\text{ GB}} \;\Rightarrow\; \mathbf{188\text{ ms}}$ HBM time.
  - *With Shared-Context Attention* (read prompt KV once per tile of $T_b = 128$ beams): HBM reads drop **$128\times$** to $7.0\text{ GB} / 4.8\text{ TB/s} = \mathbf{1.5\text{ ms}}$.
  - *Decode attention math:* $2 \times 16{,}000 \times 252 \times 229{,}376 = 1.85\text{ TFLOPs} \;\Rightarrow\; \mathbf{1.87\text{ ms}}$.
- **Total wave attention time (prefill + 2 decode steps):** $\max(1.5\text{ ms HBM},\; 1.93\text{ ms math}) \approx \mathbf{1.9\text{ ms}}$ (negligible).

### C. Unembedding (LM Head) + Trie Scoring — **Memory-Bound Logit Passes → Compact via Trie-Head**

Full vocab $V = 151{,}936$, hidden dim $d = 2{,}048$, decode batch $B = 8 \times 2{,}000 = 16{,}000$ rows per step (2 decode steps per wave):

#### Naive dense logits (`[B, V]`)

- **Matmul compute:** $2 \cdot B \cdot d \cdot V = 2 \times 16{,}000 \times 2{,}048 \times 151{,}936 = \mathbf{9.96\text{ TFLOPs/step}}$ (**19.9 TFLOPs/wave** $\Rightarrow \mathbf{20.1\text{ ms}}$ math at 989 TFLOP/s).
- **Materialized logits size:** `[16000, 151936]` in FP32 = **9.72 GB per step**.
- **Post-matmul logit passes:** after the LM head writes raw logits `L`, three sequential GPU kernels turn `L` into the next step's beams:
  1. **`log_softmax`:** computes full-vocab log-probabilities: $\log(\text{softmax}(z_v)) = \log\!\left(\frac{e^{z_v}}{\sum_{u=1}^{V} e^{z_u}}\right) = z_v - \log\sum_{u=1}^{V} e^{z_u}$.
  2. **Trie masking:** sets invalid catalog children to $-\infty$.
  3. **`topk`:** selects the highest-scoring $K$ extensions per request.
- **Arithmetic intensity (why these passes are memory-bound):**
  - The matmul itself is compute-bound ($9.96\text{ TFLOPs} / 10.4\text{ GB} \approx 957\text{ FLOPs/byte} > 206$).
  - Once `[B, V]` (`9.72 GB`) hits HBM, each follow-up pass streams all `9.72 GB` while doing only ~5 FLOPs/element (`max`, subtract, `exp`, `sum`, subtract `logsumexp`):

    $$I_{\text{log\_softmax}} = \frac{5 \cdot B \cdot V}{2 \times (4 \cdot B \cdot V)} \approx \mathbf{0.6\text{ FLOPs/byte}} \ll 206 \quad (\text{100\% HBM memory-bound!})$$

    *(Here `4 · B · V` is the FP32 tensor size at **4 bytes/element**, and `2 ×` is **1 HBM read + 1 HBM write**.)*
  - Total HBM traffic per step: `9.7 GB` (matmul write) + `19.4 GB` (`log_softmax` R/W) + `10–19 GB` (mask + `topk`) = **~40–49 GB/step** (**~80–97 GB/wave** $\Rightarrow$ **~17–20 ms/wave** of pure HBM stalls on top of the 20 ms matmul, plus ~10–20 GB peak VRAM).

#### With Compact Trie-Head

- **Same matmul FLOPs, zero `[B, V]` in HBM (FlashAttention-style streaming `logsumexp`):**
  - Still performs the full `2 · B · d · V` projection math (`20.1 ms/wave`), but computes `X @ W_chunk^T` in `8,192`-column chunks (`~19` chunks across `151,936` vocab tokens).
  - Each chunk updates a running online `(max, sum_exp)` normalizer per row (`[16000, 2]` FP32 = **128 KB**) and discards non-codebook logits immediately — so the `9.72 GB` `[B, V]` matrix is never written to HBM and the `~0.6 FLOPs/byte` full-vocab passes disappear.
- **Compact codebook slice + reordered scoring:**
  - Keeps only the current depth's codebook `[B, codebook_size]` = `[16000, 8192]` FP32 = **524 MB** (**18.5× smaller** than 9.72 GB).
  - Runs `trie mask → topk` directly on those raw codebook logits (safe since subtracting a per-row constant preserves rank), then subtracts the streamed full-vocab `logsumexp` scalar only from the `topk` winners (`< 1 ms` HBM + small kernel overhead $\approx 3\text{–}5\text{ ms}$).
- **Total for Hiring (2 decode steps):** `20.1 ms` (streamed projection math) + `~3–5 ms` (compact `[16000, 8192]` scoring & `topk`) $\approx$ **~20–25 ms/wave**.

---

## 4. GPU Roofline vs. Actual Measured Wave Time (Why `T_host` Dominated)

Measured on 1× H200 (`concurrency = 8`, 128 requests, 3 paired runs from `sample_output-terminal.txt`; wave time $\approx 8 / \text{QPS}$):

| Stage / Metric | Qualification (`Qwen3-0.6B`) | Hiring (`Qwen3-1.7B`) |
| --- | ---: | ---: |
| GPU theoretical floor ($T_{\text{math}}$ at 100% MFU) | **~62 ms** | **~122 ms** |
| Realistic GPU time (~55% MFU incl. kernels/norms) | **~115 ms** | **~220 ms** |
| **Measured wave time — Pre-PR #58013** | **284 ms** (28.2 QPS, P95 334 ms) | **354 ms** (22.6 QPS, P95 434 ms) |
| **Measured wave time — Post-PR #58013** | **215 ms** (37.2 QPS, P95 261 ms) | **303 ms** (26.4 QPS, P95 348 ms) |
| **Saved by PR #58013 (CPU/IPC)** | **−69 ms/wave (+32% QPS)** | **−51 ms/wave (+17% QPS)** |
| **Remaining gap to GPU floor ($T_{\text{host}}$ left)** | **~100 ms/wave** | **~83 ms/wave** |

---

## 5. Three Key Takeaways

1. **The bottleneck shifted off the GPU.** Shared-Context Attention, Compact Trie-Head, and Beam CUDA Graphs pushed GPU compute down to ~115–220 ms/wave—exposing **Python CPU + IPC serialization (`T_host`)** as the dominant overhead (classic Amdahl's Law).
2. **Why `Qwen3-0.6B` gained more (+32% QPS) than `Qwen3-1.7B` (+17% QPS).** Both workloads emit ~14.4k–16k beams per wave, so both pay a similar absolute `T_host` (~50–70 ms saved by PR #58013). On the smaller 0.6B model, that fixed host tax is a much larger share of total wave time.
3. **Where the remaining ~80–100 ms gap lives (next optimizations).** Because the GPU is already near its compute roofline, closing the remaining gap to ~115 ms (Qual) / ~220 ms (Hiring) requires cutting the **remaining host work**—not faster CUDA kernels:
   - Skip `DetokenizerManager` (`tokenizer.batch_decode` on 14k–16k SIDs) for ID-only GR requests.
   - Replace ~48k–60k per-wave Python dicts + JSON serialization on `TokenizerManager`'s event loop with a columnar/Protobuf response or SGLang's Rust frontend (`OutputSink.RUST`).
   - Coalesce the $G = 8$ per-request `finalize_packed()` D2H transfers into one async pinned copy overlapped with the next wave's prefill.
