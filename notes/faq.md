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

