"""Benchmark the parent and squash commit of SGLang PR #58013 on Modal."""

import asyncio
import hashlib
import importlib.metadata
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import modal

PRE = "e674af6c308121593a67ae9da0c28a8ccb29a37f"
POST = "9d8a164d88e85f2a8052e956be6fa121bbd9713f"
IMAGE_REF = "lmsysorg/sglang:nightly-dev-cu13-20261213-f157ba0e"
APP = modal.App("sglang-pr-58013-merge-validation")
IMAGE = (
    modal.Image.from_registry(IMAGE_REF)
    .entrypoint([])
    .uv_pip_install("flashinfer-python[cu13]==0.7.8", "meteorjson==3.13.0")
)
HF_CACHE = modal.Volume.from_name("sglang-hf-cache", create_if_missing=True)
BASE_URL = "http://127.0.0.1:30000"

# (model, rev, prompt_len, beam_width, codes, f1, f2, disable_radix, mem_frac)
SHAPES = {
    "qualification": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", 1653, 1800, 256, 256, 64, False, 0.30),
    "hiring": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", 252, 2000, 8192, 8, 16, True, 0.25),
}


'''
1. Most causal LLMs are flat, all relevant files are right on the root. we depend on that assumption  as it is true for the models we are solving for
https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca
https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
2. move all files other than config.json 
3. in config.json add beam_trie_output_head = True
4. Add a new file trie_output_head.safetensors

To appreciate the safetensros file a sample is generated and saved in notes/ folder. 
'''

def build_checkpoint(shape: str) -> Path:
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file

    model, rev, _, _, codes, f1, f2, _, _ = SHAPES[shape]
    snap = Path(snapshot_download(model, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]))
    ckpt = Path(f"/tmp/gr-{shape}")
    ckpt.mkdir(exist_ok=True)
    for p in snap.iterdir():
        if p.name != "config.json" and not (ckpt / p.name).exists():
            (ckpt / p.name).symlink_to(p.resolve())
    cfg = json.loads((snap / "config.json").read_text())
    cfg["beam_trie_output_head"] = True
    (ckpt / "config.json").write_text(json.dumps(cfg))

    '''
    In our synthetic data set we are choosing roots to occupy the complete set of codes
    It can be a subset too. 
    '''

    roots = torch.arange(codes, dtype=torch.int32)

    '''
    13 in l1, 11 and 7 in l2 are just multipliers that allow some offset variation 
    else all children willb e same 
    example for hiring (8192, 8, 16) 
    By default all children are (0,7). multiplying 8192 with 13 and then %8192 allows some mix of 8192 values 
    Similarly for l2
    all values are between 0,8192-1
    Sorting is required for correctness. it allows binary search
    Order helps with parity checks so we represent production workloads better
    '''

    l1 = (torch.arange(f1, dtype=torch.int32)[None, :] + roots[:, None] * 13).remainder(codes).sort(dim=1).values
    l2 = (torch.arange(f2, dtype=torch.int32)[None, None, :] + roots[:, None, None] * 11 + l1[:, :, None] * 7).remainder(codes).sort(dim=2).values
    save_file(
        {
            "root_token_ids": roots,
            "level1_offsets": torch.arange(codes + 1, dtype=torch.int32) * f1,
            # flattens (codes, f1) → 1D shape (codes * f1,)
            # Layout: [root_0's f1 children, root_1's f1 children, ...]
            # Root i's children are sliced via level1_offsets[i] : level1_offsets[i + 1]
            "level1_token_ids": l1.flatten(),
            # Layout: [children of (root_0, l1_0), children of (root_0, l1_1), ..., children of (root_1, l1_0), ...]
            # For the e-th entry in level1_token_ids, its level-2 children are sliced via level2_offsets[e] : level2_offsets[e + 1]
            "level2_offsets": torch.arange(codes * f1 + 1, dtype=torch.int32) * f2,
            "level2_token_ids": l2.flatten(),
        },
        ckpt / "trie_output_head.safetensors",
        # The model treats a contiguous block of num_codebooks * codebook_size vocab IDs starting at token_start as the 3 codebooks: vocab_token_id = token_start + depth * codebook_size + code
        # So for hiring (codes = 8192)
        # Depth 0: 20000..28191
        # Depth 1: 28192..36383
        # Depth 2: 36384..44575
        metadata={"format_version": "1", "token_start": "20000", "codebook_size": str(codes), "num_codebooks": "3"},
    )
    return ckpt


def download_source(commit, directory):
    url = f"https://codeload.github.com/sgl-project/sglang/tar.gz/{commit}"
    archive_path = directory / (commit + ".tar.gz")
    archive, _ = urllib.request.urlretrieve(url, archive_path)
    with tarfile.open(archive) as stream:
        stream.extractall(directory, filter="data")
    return directory / f"sglang-{commit}" / "python"


def run_server(source, checkpoint, shape, log_path):
    _, _, length, width, _, _, _, disable_radix, memory = SHAPES[shape]
    args = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(checkpoint),
        "--port",
        "30000",
        # Sets weights/activations dtype; --kv-cache-dtype defaults to "auto",
        # which inherits this dtype unless overridden by quant/model defaults.
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "flashinfer",
        "--page-size",
        "1",
        "--context-length",
        str(max(2048, length + 64)),
        # allow for 8 concurrent requests of width shape to run. with buffer of 32.
        # this directly sizes req_to_token_pool 
        "--max-running-requests",
        str(width * 8 + 32),
        "--mem-fraction-static",
        str(memory),
        # beam search doesnt restrict this. benchmarking choice. Can help for small prompt length like that in hiring
        "--disable-prefill-cuda-graph",
        "--cuda-graph-max-bs-decode", # similar rationale as max running requests
        str(8 * width),
        "--cuda-graph-bs-decode",
        *[str(g * width) for g in range(1, 9)], # with 8 concurrency, a decode batch can hold anywhere between 1 to 8 requests at once
    ]
    '''
    Enabled for qualification. Long prompts make prefill expensive. Also Benchmark coverage: Pairing one radix-on shape and one radix-off shape also validates both scheduler paths in one run.
    '''
    if disable_radix:
        args.append("--disable-radix-cache")
    env = dict(
        os.environ,
        PYTHONPATH=str(source),
        # The older base image bundles plugins for its own Python revision.
        SGLANG_PLUGINS=",",
        SGLANG_REQUIRED_PLUGINS="",
        SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="python",
        SGLANG_USE_PICKLE_IPC="1",
        SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION="1",
        SGLANG_ENABLE_BEAM_DECODE_GRAPH="1",
        SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH=str(width),
        SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY="3",
    )
    with log_path.open("w") as log:
        process = subprocess.Popen(
            args, env=env, cwd=source, stdout=log, stderr=log, start_new_session=True
        )
    try:
        deadline = time.monotonic() + 480
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"SGLang exited with {process.returncode}")
            try:
                with urllib.request.urlopen(BASE_URL + "/health", timeout=2):
                    return process
            except OSError:
                time.sleep(1)
        raise TimeoutError("SGLang health check timed out")
    except BaseException:
        print(log_path.read_text()[-14000:], flush=True)
        stop_server(process)
        raise


def stop_server(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=25)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()

# raw will look something like notes/sample-output-raw.txt
def result_rows(raw, shape, width):
    '''
    qualification: 256, 256, 64 
    hiring: 8192, 8, 16
    '''
    _, _, _, _, codes, first, final, _, _ = SHAPES[shape]
    beams = json.loads(raw)["meta_info"]["beam_results"]
    seen = set()
    previous = float("inf")
    rows = []
    # this is only because we set "n" as width. beams will have num_return_seq number of elements
    if len(beams) != width:
        raise ValueError(f"expected {width} results, got {len(beams)}")
    for beam in beams:
        ids = tuple(beam["output_ids"])
        score = beam["meta_info"]["sequence_score"]
        finish_reason = beam["meta_info"]["finish_reason"]
        if len(ids) != 3 or ids in seen or score > previous:
            raise ValueError("unexpected SID length, duplicate, or score order")
        a, b, c = [token - 20000 - depth * codes for depth, token in enumerate(ids)]
        if not (
            all(0 <= code < codes for code in (a, b, c))
            and (b - 13 * a) % codes < first
            and (c - 11 * a - 7 * b) % codes < final
        ):
            raise ValueError("SID outside synthetic catalog")
        if finish_reason.get("type") != "length" or finish_reason.get("length") != 3:
            raise ValueError(f"unexpected finish reason: {finish_reason}")
        seen.add(ids)
        previous = score
        rows.append((ids, round(score, 10), beam["text"], finish_reason))
    return rows


def result_digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


async def measure(shape, count, seed, concurrency=8, collect_rows=False):
    import aiohttp
    import numpy as np

    '''
    qualification: 1653, 1800
    hiring: 252, 2000
    '''
    _, _, length, width, *_ = SHAPES[shape]
    rng = random.Random(seed)
    '''
    Reasons for this token range : 
    1. Stays below token_start = 20000: Prompt tokens (2000..18999) never overlap with the synthetic SID codebook tokens (20000..44575).
    2. Avoids special / control tokens: Skipping 0..1999 (and high vocab IDs where Qwen3 puts <|endoftext|>, <|im_end|>, etc.) ensures random prompts only contain normal text tokens and can't accidentally include EOS/control tokens.
    3. Large enough pool (17,000 tokens) to prevent accidental prefix collisions: Each prompt starts with a random token out of 17,000, so different requests don't accidentally share prefixes and trigger artificial radix-cache hits (relevant for qualification, where radix cache is enabled).
    '''
    # Why 24 extra prompts ? 
    # To warm up the KV cache and CUDA graphs for the first 8 requests
    prompts = [rng.choices(range(2000, 19000), k=length) for _ in range(count + 24)]
    params = {"max_new_tokens": 3, "ignore_eos": True, "beam_width": width, "n": width}
    limit = asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=180),
        connector=aiohttp.TCPConnector(limit=0),
    ) as session:

        async def post(ids): # ids is a vector with the passed length. 
            async with limit:
                start = time.perf_counter()
                async with session.post(
                    f"{BASE_URL}/generate",
                    json={"input_ids": ids, "sampling_params": params},
                ) as r:
                    raw = await r.read()
                    if r.status != 200:
                        raise RuntimeError(f"HTTP {r.status}: {raw[:300]!r}")
                    return (time.perf_counter() - start) * 1000, raw

        for start in range(0, 24, 8): # warmup in 3 waves of 8 prompts
            await asyncio.gather(*(post(ids) for ids in prompts[start : start + 8]))

        started = time.perf_counter()
        outputs = await asyncio.gather(*(post(ids) for ids in prompts[24:]))
        elapsed = time.perf_counter() - started

    durations = [ms for ms, _ in outputs]
    rows = [result_rows(raw, shape, width) for _, raw in outputs]
    return {
        "completed": len(outputs),
        "elapsed_s": elapsed,
        "qps": len(outputs) / elapsed,
        "p50_ms": float(np.percentile(durations, 50)),
        "p95_ms": float(np.percentile(durations, 95)),
        "p99_ms": float(np.percentile(durations, 99)),
        "latency_ms": durations,
        "digests": [result_digest(row) for row in rows],
        **({"rows": rows} if collect_rows else {}),
    }

'''
We didnt pass anything other than output so defaults are invoked
requests = 128
pairs = 3
shape = "qualification"/"hiring"
parity_controls = False
'''
@APP.function(
    image=IMAGE,
    gpu="H200",
    cpu=8,
    memory=32768,
    timeout=2400,
    volumes={"/hf-cache": HF_CACHE},
)
def compare(shape, requests, pairs, parity_controls=False):
    import torch

    os.environ["HF_HOME"] = "/hf-cache"
    workspace = Path("/tmp/pr-58013")
    workspace.mkdir()
    source = {
        "pre": download_source(PRE, workspace),
        "post": download_source(POST, workspace),
    }
    checkpoint = build_checkpoint(shape)
    environment = {
        "gpu": torch.cuda.get_device_name(), # NVIDAI H200
        "gpu_bytes": torch.cuda.get_device_properties(0).total_memory, # 150123511808, approx 140 GB of HBM
        "torch": torch.__version__, # 2.15.0+cu134
        "flashinfer": importlib.metadata.version("flashinfer-python"), # 0.7.8
        "image": IMAGE_REF, # lmsysorg/sglang:nightly-dev-cu13-20261213-f157ba0e
        "commits": {"pre": PRE, "post": POST},
    }
    print("ENV", json.dumps(environment), flush=True)
    if parity_controls:
        return run_parity_controls(shape, requests, source, checkpoint, workspace)
    results = []
    for pair in range(pairs):
        runs = {}
        # prevent time order bias  : A GPU can run at slightly higher boost clocks when cool at the start and throttle down slightly later
        for arm in ("pre", "post") if pair % 2 == 0 else ("post", "pre"):
            log = workspace / f"{pair}-{arm}.log"
            proc = run_server(source[arm], checkpoint, shape, log)
            try:
                runs[arm] = asyncio.run(measure(shape, requests, 42 + pair))
            except BaseException:
                print(log.read_text()[-16000:], flush=True)
                raise
            finally:
                stop_server(proc)
            for line in log.read_text().splitlines():
                if "Beam decode graphs captured" in line or "Beam trie:" in line:
                    print(line, flush=True)
            summary = {
                k: v for k, v in runs[arm].items() if k not in {"latency_ms", "digests"}
            }
            print(
                "ARM",
                json.dumps({"shape": shape, "pair": pair, "arm": arm, **summary}),
                flush=True,
            )
        parity = sum(
            a == b for a, b in zip(runs["pre"]["digests"], runs["post"]["digests"])
        )
        print(
            "PARITY",
            json.dumps(
                {"shape": shape, "pair": pair, "matched": parity, "total": requests}
            ),
            flush=True,
        )
        results.append({"pair": pair, "seed": 42 + pair, "parity": parity, **runs})
    return {"shape": shape, "environment": environment, "pairs": results}


def summarize_parity(left, right):
    deltas = []
    full_overlap = []
    top100_overlap = []
    exact = ordered = text_diffs = 0
    for earlier, later in zip(left, right, strict=True):
        exact += earlier == later
        ordered += [row[0] for row in earlier] == [row[0] for row in later]
        by_id = {sid: (score, text) for sid, score, text, _ in later}
        common = [row for row in earlier if row[0] in by_id]
        full_overlap.append(len(common) / len(earlier))
        top100_overlap.append(
            len({row[0] for row in earlier[:100]} & {row[0] for row in later[:100]})
            / 100
        )
        for sid, score, text, _ in common:
            other_score, other_text = by_id[sid]
            deltas.append(abs(score - other_score))
            text_diffs += text != other_text
    return {
        "requests": len(left),
        "exact_responses": exact,
        "identical_id_order": ordered,
        "mean_full_sid_overlap": statistics.mean(full_overlap),
        "min_full_sid_overlap": min(full_overlap),
        "mean_top100_sid_overlap": statistics.mean(top100_overlap),
        "min_top100_sid_overlap": min(top100_overlap),
        "max_abs_score_delta_for_common_ids": max(deltas, default=None),
        "common_ids_compared": len(deltas),
        "common_ids_with_text_diff": text_diffs,
    }


def run_parity_controls(shape, requests, source, checkpoint, workspace):
    data = {}
    for arm in ("pre", "post"):
        log = workspace / f"{arm}-parity.log"
        proc = run_server(source[arm], checkpoint, shape, log)
        try:
            data[arm] = {
                case: asyncio.run(
                    measure(shape, requests, 42, concurrency, collect_rows=True)
                )["rows"]
                for case, concurrency in (("serial", 1), ("batch1", 8), ("batch2", 8))
            }
        except BaseException:
            print(log.read_text()[-16000:], flush=True)
            raise
        finally:
            stop_server(proc)
    reports = {
        "pre_vs_post_serial": summarize_parity(
            data["pre"]["serial"], data["post"]["serial"]
        ),
        "pre_vs_post_concurrent": summarize_parity(
            data["pre"]["batch1"], data["post"]["batch1"]
        ),
        "pre_replayed_concurrent": summarize_parity(
            data["pre"]["batch1"], data["pre"]["batch2"]
        ),
        "post_replayed_concurrent": summarize_parity(
            data["post"]["batch1"], data["post"]["batch2"]
        ),
    }
    print("PARITY_CONTROL", json.dumps({"shape": shape, **reports}), flush=True)
    return reports


@APP.local_entrypoint()
def main(
    output: str,
    requests: int = 128,
    pairs: int = 3,
    shapes: str = "qualification,hiring",
    parity_controls: bool = False,
):
    handles = {
        shape: compare.spawn(shape, requests, pairs, parity_controls)
        for shape in shapes.split(",")
    }
    destination = Path(output)
    data = {}
    for shape, handle in handles.items():
        data[shape] = handle.get()
        destination.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Saved {shape} results to {destination}", flush=True)
