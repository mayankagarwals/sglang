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