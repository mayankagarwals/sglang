Output as seen on terminal: 

```
% modal run benchmark_pr_58013_modal.py  --output pr58013_parity.json --parity-controls
✓ Initialized. View run at https://modal.com/apps/cudaerrorunkown/main/ap-sq0BjdM3Y6LurIWKJ3rY98
✓ Created objects.
├── 🔨 Created mount /Users/mayaagar/Documents/Linkedin/codebases/sgl/sglang-beam-packed-ipc/notes/benchmark_pr_58013_modal.py
└── 🔨 Created function compare.
Fetching 7 files: 100%|██████████| 7/7 [00:00<00:00, 702.43it/s]
ENV {"gpu": "NVIDIA H200", "gpu_bytes": 150123511808, "torch": "2.15.0+cu134", "flashinfer": "0.7.8", "image": "lmsysorg/sglang:nightly-dev-cu13-20261213-f157ba0e", "commits": {"pre": "e674af6c308121593a67ae9da0c28a8ccb29a37f", "post": "9d8a164d88e85f2a8052e956be6fa121bbd9713f"}}
Fetching 9 files: 100%|██████████| 9/9 [00:00<00:00, 723.99it/s]
ENV {"gpu": "NVIDIA H200", "gpu_bytes": 150123511808, "torch": "2.15.0+cu134", "flashinfer": "0.7.8", "image": "lmsysorg/sglang:nightly-dev-cu13-20261213-f157ba0e", "commits": {"pre": "e674af6c308121593a67ae9da0c28a8ccb29a37f", "post": "9d8a164d88e85f2a8052e956be6fa121bbd9713f"}}
PARITY_CONTROL {"shape": "qualification", "pre_vs_post_serial": {"requests": 128, "exact_responses": 128, "identical_id_order": 128, "mean_full_sid_overlap": 1.0, "min_full_sid_overlap": 1.0, "mean_top100_sid_overlap": 1.0, "min_top100_sid_overlap": 1.0, "max_abs_score_delta_for_common_ids": 0.0, "common_ids_compared": 230400, "common_ids_with_text_diff": 0}, "pre_vs_post_concurrent": {"requests": 128, "exact_responses": 71, "identical_id_order": 71, "mean_full_sid_overlap": 0.9922439236111111, "min_full_sid_overlap": 0.9738888888888889, "mean_top100_sid_overlap": 0.990390625, "min_top100_sid_overlap": 0.96, "max_abs_score_delta_for_common_ids": 0.05789184570000039, "common_ids_compared": 228613, "common_ids_with_text_diff": 0}, "pre_replayed_concurrent": {"requests": 128, "exact_responses": 127, "identical_id_order": 127, "mean_full_sid_overlap": 0.9998567708333334, "min_full_sid_overlap": 0.9816666666666667, "mean_top100_sid_overlap": 0.999765625, "min_top100_sid_overlap": 0.97, "max_abs_score_delta_for_common_ids": 0.052666346300000555, "common_ids_compared": 230367, "common_ids_with_text_diff": 0}, "post_replayed_concurrent": {"requests": 128, "exact_responses": 128, "identical_id_order": 128, "mean_full_sid_overlap": 1.0, "min_full_sid_overlap": 1.0, "mean_top100_sid_overlap": 1.0, "min_top100_sid_overlap": 1.0, "max_abs_score_delta_for_common_ids": 0.0, "common_ids_compared": 230400, "common_ids_with_text_diff": 0}}
Saved qualification results to pr58013_parity.json
PARITY_CONTROL {"shape": "hiring", "pre_vs_post_serial": {"requests": 128, "exact_responses": 128, "identical_id_order": 128, "mean_full_sid_overlap": 1.0, "min_full_sid_overlap": 1.0, "mean_top100_sid_overlap": 1.0, "min_top100_sid_overlap": 1.0, "max_abs_score_delta_for_common_ids": 0.0, "common_ids_compared": 256000, "common_ids_with_text_diff": 0}, "pre_vs_post_concurrent": {"requests": 128, "exact_responses": 57, "identical_id_order": 57, "mean_full_sid_overlap": 0.989125, "min_full_sid_overlap": 0.971, "mean_top100_sid_overlap": 0.987421875, "min_top100_sid_overlap": 0.95, "max_abs_score_delta_for_common_ids": 0.07028706869999901, "common_ids_compared": 253216, "common_ids_with_text_diff": 0}, "pre_replayed_concurrent": {"requests": 128, "exact_responses": 50, "identical_id_order": 50, "mean_full_sid_overlap": 0.9877265625, "min_full_sid_overlap": 0.9715, "mean_top100_sid_overlap": 0.984921875, "min_top100_sid_overlap": 0.95, "max_abs_score_delta_for_common_ids": 0.08530807490000036, "common_ids_compared": 252858, "common_ids_with_text_diff": 0}, "post_replayed_concurrent": {"requests": 128, "exact_responses": 73, "identical_id_order": 73, "mean_full_sid_overlap": 0.99143359375, "min_full_sid_overlap": 0.971, "mean_top100_sid_overlap": 0.9885937499999999, "min_top100_sid_overlap": 0.95, "max_abs_score_delta_for_common_ids": 0.0823453268000005, "common_ids_compared": 253807, "common_ids_with_text_diff": 0}}
Saved hiring results to pr58013_parity.json
Stopping app - local entrypoint completed.
✓ App completed. View run at https://modal.com/apps/cudaerrorunkown/main/ap-sq0BjdM3Y6LurIWKJ3rY98
(ella) mayaagar@mayaagar-mn7509 notes % 
```

Output with my comments: 

These are just the env information for both qualification and hiring spawns. dismiss
```
ENV {"gpu": "NVIDIA H200", "gpu_bytes": 150123511808, "torch": "2.15.0+cu134", "flashinfer": "0.7.8", "image": "lmsysorg/sglang:nightly-dev-cu13-20261213-f157ba0e", "commits": {"pre": "e674af6c308121593a67ae9da0c28a8ccb29a37f", "post": "9d8a164d88e85f2a8052e956be6fa121bbd9713f"}}
ENV {"gpu": "NVIDIA H200", "gpu_bytes": 150123511808, "torch": "2.15.0+cu134", "flashinfer": "0.7.8", "image": "lmsysorg/sglang:nightly-dev-cu13-20261213-f157ba0e", "commits": {"pre": "e674af6c308121593a67ae9da0c28a8ccb29a37f", "post": "9d8a164d88e85f2a8052e956be6fa121bbd9713f"}}
```

Glossary to help read the below output: 
```
    SID: one triplet 

      "requests": 128, // Total number of prompt requests compared between the two runs
      "exact_responses": 128, // Requests with identical beams in the same order (IDs, score rounded to 10 decimals, text, and finish_reason)
      "identical_id_order": 128, // Requests with the exact same ranked list of output_ids (ignoring score or text differences)
      "mean_full_sid_overlap": 1.0, // Average fraction of returned SIDs per request present in both runs (order-independent)
      "min_full_sid_overlap": 1.0, // Lowest (worst-case) full SID set overlap across all requests
      "mean_top100_sid_overlap": 1.0, // Average fraction of top-100 ranked SIDs per request shared by both runs (order-independent)
      "min_top100_sid_overlap": 1.0, // Lowest (worst-case) top-100 SID overlap across all requests
      "max_abs_score_delta_for_common_ids": 0.0, // Largest |score_a - score_b| observed among SIDs returned by both runs
      "common_ids_compared": 230400, // Total shared SIDs compared across all requests (max = requests * beam_width, e.g., 128 * 1800)
      "common_ids_with_text_diff": 0 // Number of shared SIDs whose decoded text differed between the two runs
```


PARITY_CONTROL 
```json
{"shape": "qualification", "pre_vs_post_serial": {"requests": 128, "exact_responses": 128, "identical_id_order": 128, "mean_full_sid_overlap": 1.0, "min_full_sid_overlap": 1.0, "mean_top100_sid_overlap": 1.0, "min_top100_sid_overlap": 1.0, "max_abs_score_delta_for_common_ids": 0.0, "common_ids_compared": 230400, "common_ids_with_text_diff": 0}, "pre_vs_post_concurrent": {"requests": 128, "exact_responses": 71, "identical_id_order": 71, "mean_full_sid_overlap": 0.9922439236111111, "min_full_sid_overlap": 0.9738888888888889, "mean_top100_sid_overlap": 0.990390625, "min_top100_sid_overlap": 0.96, "max_abs_score_delta_for_common_ids": 0.05789184570000039, "common_ids_compared": 228613, "common_ids_with_text_diff": 0}, "pre_replayed_concurrent": {"requests": 128, "exact_responses": 127, "identical_id_order": 127, "mean_full_sid_overlap": 0.9998567708333334, "min_full_sid_overlap": 0.9816666666666667, "mean_top100_sid_overlap": 0.999765625, "min_top100_sid_overlap": 0.97, "max_abs_score_delta_for_common_ids": 0.052666346300000555, "common_ids_compared": 230367, "common_ids_with_text_diff": 0}, "post_replayed_concurrent": {"requests": 128, "exact_responses": 128, "identical_id_order": 128, "mean_full_sid_overlap": 1.0, "min_full_sid_overlap": 1.0, "mean_top100_sid_overlap": 1.0, "min_top100_sid_overlap": 1.0, "max_abs_score_delta_for_common_ids": 0.0, "common_ids_compared": 230400, "common_ids_with_text_diff": 0}}
```

```json
PARITY_CONTROL {"shape": "hiring", "pre_vs_post_serial": {"requests": 128, "exact_responses": 128, "identical_id_order": 128, "mean_full_sid_overlap": 1.0, "min_full_sid_overlap": 1.0, "mean_top100_sid_overlap": 1.0, "min_top100_sid_overlap": 1.0, "max_abs_score_delta_for_common_ids": 0.0, "common_ids_compared": 256000, "common_ids_with_text_diff": 0}, "pre_vs_post_concurrent": {"requests": 128, "exact_responses": 57, "identical_id_order": 57, "mean_full_sid_overlap": 0.989125, "min_full_sid_overlap": 0.971, "mean_top100_sid_overlap": 0.987421875, "min_top100_sid_overlap": 0.95, "max_abs_score_delta_for_common_ids": 0.07028706869999901, "common_ids_compared": 253216, "common_ids_with_text_diff": 0}, "pre_replayed_concurrent": {"requests": 128, "exact_responses": 50, "identical_id_order": 50, "mean_full_sid_overlap": 0.9877265625, "min_full_sid_overlap": 0.9715, "mean_top100_sid_overlap": 0.984921875, "min_top100_sid_overlap": 0.95, "max_abs_score_delta_for_common_ids": 0.08530807490000036, "common_ids_compared": 252858, "common_ids_with_text_diff": 0}, "post_replayed_concurrent": {"requests": 128, "exact_responses": 73, "identical_id_order": 73, "mean_full_sid_overlap": 0.99143359375, "min_full_sid_overlap": 0.971, "mean_top100_sid_overlap": 0.9885937499999999, "min_top100_sid_overlap": 0.95, "max_abs_score_delta_for_common_ids": 0.0823453268000005, "common_ids_compared": 253807, "common_ids_with_text_diff": 0}}
```