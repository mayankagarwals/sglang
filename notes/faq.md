1. HOw is this trained

- Offline (catalog → SIDs): Every item in the catalog (e.g., job/candidate/doc) is quantized into a hierarchical 3-token Semantic ID (c0, c1, c2) (usually via RQ-VAE or hierarchical clustering), so similar items share prefixes. All valid item SIDs are stored in trie_output_head.safetensors.
- The LLM is trained on (prompt / user + query context) → (c0, c1, c2) so it learns to autoregressively predict the coarse-to-fine codes of relevant items.
- Trie-constrained beam search with beam_width = 1800–2000 extracts the top 1,800–2,000 highest-scoring valid SIDs (the trie prevents hallucinating an SID not in the catalog), which downstream services map back to catalog item IDs for ranking.

2. How does http server wake up the right coroutine when detokenizer sends an output for a rid

read about asyncio loop. ask antigravity to give you pseudocode. 
we maintain rid_to_state in which one of the items we store against an rid is the event 
when we receive a zmq object for the rid, we can wake up the coroutine which processes the returned result 

3. what is the stream_output function being talked about

- stream_output in output_streamer.py (the scheduler:: prefix comes from our custom annotations added to generate the trace)

4. can you explain why stream_output dropped from 22ms to 1ms through our pr changes

5. pickle vs msgpack
- different serialization formats. Details unnecessary

6. Why is this a problem in your workload but not LLM serving?
- For 8 concurrent requests, we are returning 2000*8 instead of 8 sequences

7. Why are the scheduler, tokenizer and detokenizer separate processes?
- Why separate processes rather than threads?: contention on GIL 
- pipelining: While the GPU executes decoding step N+1, the detokenizer can process the output of step N
- Can scale number of processes independently
- What is the tradeoff? ZMQ communication (our PR relevance)

8. Walk me through the lifecycle of a request in SGLang, from HTTP request to response.
tokenizer, scheduler, detokenizer
```
while True:
    requests = self.recv_requests()
    self.process_input_requests(requests)

    batch = self.get_next_batch_to_run()

    if batch:
        result = self.run_batch(batch)
        self.process_batch_result(batch, result)
```
- what is overlap scheduling between gpu and cpu 

9. What is ZeroMQ? What is the difference between IPC and serialization?

10. Why can't you simply pass a pointer to a Python object between processes
- differnt virtual address space

11. How can CPU-side output processing affect GPU utilization?

12. Does this optimization reduce the actual model inference computation? 
- no 

13. What happens if the detokenizer cannot consume messages as quickly as the scheduler produces them?
- backpressure becuase queue will fill up. at some point shceudler wont be able to send 

14. How did you first discover that serialization was a significant bottleneck? / What did the PyTorch profiler trace look like?

15. Is there more scope for optimization ? 
- Roofline math 

16. What would be your next steps of optimization? 
- We can skip detokenization, that is an unnecessary hurt because the workload doesn't require it 

17. GR theory: What is generative retrieval?, Why does this workload require a beam width of 2,000? 

18. How does beam search work?

19. how does online softmax work? In conjuction how does flash attention work. 


### GPU side token compaction

20. Is the casting optimization significant for this particular workload? Why cast on the GPU rather than the CPU? Does GPU-side casting require an additional kernel?

-  2k sequence * 3 returned tokens * 8 bytes each * 8 concurrent requests = 384KB. in int32 that is 192Kb even if you dont do gpu side token compaction . this is microseconds. But good health to have 
- Allows you to reduce data transfer but yes it will take additional kernel unless fused

21. Why were token IDs originally represented as int64?
- Token IDs are produced by torch.topk(). api returns int64 

22. Why is converting to int32 safe?
- 152k vocab fits in singed int (2^31-1 = 2.15B)


### Packed IPC representation

1. What exactly was the previous representation of a beam search result?
List of
```
class BeamSearchSequence:
    token_ids: List[int]
    score: float
    finish_reason: dict # {"type": "length"}
```

2. What is your new representation, and why is it more efficient?

```
class PackedBeamOutput:
    token_ids: bytes       # contiguous int32 buffer
    scores: bytes          # contiguous float64 buffer
    finish_reason: dict    # shared across all beams
    # Shape metadata and optional decoded texts
```

The number of GC-tracked objects in the IPC representation fell by approximately 1,000×. (we merged 2000 lists into 1 list of 2000 ints)

3. Why use a flat byte buffer instead of a NumPy array or a PyTorch tensor?

- Python bytes is natively supported by both Pickle and Msgpack. NumPy arrays and PyTorch tensors require additional serialization handling. Numpy arrays and tensors have metadata we dont need

4. How do you reconstruct the shape of the token buffer on the receiving side?

```
tokens = np.frombuffer(
    token_buffer,
    dtype=np.int32
).reshape(num_return_sequences, seq_len)
```

5. Does np.frombuffer() allocate memory or create a view?
- view

6. Does converting an array to bytes introduce another memory copy?

### Profling

1. when to use pyspy vs torch profile
- pyspy for application logic, torch profile for cpu/gpu interaction or kernel details (python function breakdown is supported but not its strength)


### Code changes

Read this - has comments 
https://github.com/sgl-project/sglang/compare/cde47dad9c...mayankagarwals:sglang:beam-packed-ipc-notes
Just the application files. not notes/ folder