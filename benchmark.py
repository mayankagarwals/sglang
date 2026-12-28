"""Minimal Pre vs. Post E2E benchmark for beam-packed-ipc on 1x Modal H200 (4 numbers).
Usage:
  git -C sglang-beam-packed-ipc diff 4b6833dca6..HEAD -- python/ > /tmp/pr.patch
  modal run notes/bench_beam_packed_ipc_modal.py --patch /tmp/pr.patch
  # Or directly from a GitHub PR:
  modal run notes/bench_beam_packed_ipc_modal.py --patch https://github.com/sgl-project/sglang/pull/<PR>.patch
"""

import asyncio
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

APP = modal.App("sglang-beam-packed-ipc-e2e")
IMAGE = modal.Image.from_registry(
    os.environ.get("SGLANG_IMAGE", "lmsysorg/sglang:nightly-dev-cu13-20261213-f157ba0e")
).entrypoint([])
HF_CACHE = modal.Volume.from_name("sglang-hf-cache", create_if_missing=True)
SGLANG_REPO = "/sgl-workspace/sglang"
BASE_URL = "http://127.0.0.1:30000"

# (model, rev, prompt_len, beam_width, codes, f1, f2, disable_radix, mem_frac)
SHAPES = {
    "qualification": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", 1653, 1800, 256, 256, 64, False, 0.30),
    "hiring": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", 252, 2000, 8192, 8, 16, True, 0.25),
}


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

    roots = torch.arange(codes, dtype=torch.int32)
    l1 = (torch.arange(f1, dtype=torch.int32)[None, :] + roots[:, None] * 13).remainder(codes).sort(dim=1).values
    l2 = (torch.arange(f2, dtype=torch.int32)[None, None, :] + roots[:, None, None] * 11 + l1[:, :, None] * 7).remainder(codes).sort(dim=2).values
    save_file(
        {
            "root_token_ids": roots,
            "level1_offsets": torch.arange(codes + 1, dtype=torch.int32) * f1,
            "level1_token_ids": l1.flatten(),
            "level2_offsets": torch.arange(codes * f1 + 1, dtype=torch.int32) * f2,
            "level2_token_ids": l2.flatten(),
        },
        ckpt / "trie_output_head.safetensors",
        metadata={"format_version": "1", "token_start": "20000", "codebook_size": str(codes), "num_codebooks": "3"},
    )
    return ckpt


def launch_server(ckpt: Path, shape: str) -> subprocess.Popen:
    _, _, prompt_len, width, _, _, _, disable_radix, mem_frac = SHAPES[shape]
    env = {
        **os.environ,
        "SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION": "1",
        "SGLANG_ENABLE_BEAM_DECODE_GRAPH": "1",
        "SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH": str(width),
        "SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY": "3",
    }
    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--model-path", str(ckpt), "--port", "30000", "--dtype", "bfloat16",
        "--attention-backend", "flashinfer", "--page-size", "1",
        "--context-length", str(max(2048, prompt_len + 64)),
        "--max-running-requests", str(width * 8 + 32),
        "--mem-fraction-static", str(mem_frac),
        "--disable-prefill-cuda-graph",
        "--cuda-graph-max-bs-decode", str(width * 8),
        "--cuda-graph-bs-decode", *[str(width * g) for g in range(1, 9)],
    ]
    if disable_radix:
        cmd.append("--disable-radix-cache")
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(480):
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(BASE_URL + "/health", timeout=2):
                return proc
        except OSError:
            time.sleep(1)
    raise RuntimeError("server timed out")


async def measure_e2e(shape: str, concurrency: int = 8, num_requests: int = 64) -> dict:
    import aiohttp
    import numpy as np

    _, _, prompt_len, width, *_ = SHAPES[shape]
    rng = random.Random(42)
    prompts = [rng.choices(range(2000, 19000), k=prompt_len) for _ in range(num_requests + 17)]
    params = {"max_new_tokens": 3, "ignore_eos": True, "beam_width": width, "n": width}

    async def post(session, ids):
        t0 = time.perf_counter()
        async with session.post(f"{BASE_URL}/generate", json={"input_ids": ids, "sampling_params": params}) as r:
            raw = await r.read()
            assert r.status == 200, raw[:300]
            return (time.perf_counter() - t0) * 1000.0, raw

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180), connector=aiohttp.TCPConnector(limit=0)) as s:
        await asyncio.gather(*[post(s, ids) for ids in prompts[:16]])  # warmup
        _, ref_raw = await post(s, prompts[16])                        # parity check
        ref_beams = json.loads(ref_raw)["meta_info"]["beam_results"]
        parity_sha = hashlib.sha256(
            json.dumps([(b["output_ids"], round(b["meta_info"]["sequence_score"], 10), b.get("text")) for b in ref_beams]).encode()
        ).hexdigest()[:16]

        sem = asyncio.Semaphore(concurrency)
        async def run_one(ids):
            async with sem:
                return await post(s, ids)

        t0 = time.perf_counter()
        res = await asyncio.gather(*[run_one(ids) for ids in prompts[17:]])
        dur = time.perf_counter() - t0
        lats = [ms for ms, _ in res]
        return {
            "qps": round(num_requests / dur, 2),
            "p50_ms": round(float(np.percentile(lats, 50)), 1),
            "p95_ms": round(float(np.percentile(lats, 95)), 1),
            "parity_sha": parity_sha,
        }


@APP.function(image=IMAGE, gpu="H200", cpu=8, memory=32768, timeout=1200, volumes={"/hf-cache": HF_CACHE})
def run_arm(arm: str, shape: str, patch_text: str, concurrency: int, num_requests: int) -> dict:
    os.environ["HF_HOME"] = "/hf-cache"
    subprocess.run(["git", "-C", SGLANG_REPO, "checkout", "--", "."], check=True)
    if arm == "post":
        Path("/tmp/pr.patch").write_text(patch_text)
        subprocess.run(["git", "-C", SGLANG_REPO, "apply", "/tmp/pr.patch"], check=True)

    ckpt = build_checkpoint(shape)
    HF_CACHE.commit()
    proc = launch_server(ckpt, shape)
    try:
        return asyncio.run(measure_e2e(shape, concurrency, num_requests))
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=25)


@APP.local_entrypoint()
def main(patch: str, concurrency: int = 8, requests: int = 64):
    patch_text = (
        urllib.request.urlopen(patch, timeout=30).read().decode()
        if patch.startswith(("http://", "https://"))
        else Path(patch).read_text()
    )
    handles = {(s, a): run_arm.spawn(a, s, patch_text, concurrency, requests) for s in SHAPES for a in ("pre", "post")}
    results = {s: (handles[(s, "pre")].get(), handles[(s, "post")].get()) for s in SHAPES}

    print(f"\n| Workload (c={concurrency}, n={requests}) | Pre QPS (p50 / p95) | Post QPS (p50 / p95) | Δ QPS | Δ p95 | Parity |")
    print("| :--- | :--- | :--- | ---: | ---: | :---: |")
    for s, (pre, post) in results.items():
        dq = 100 * (post["qps"] - pre["qps"]) / pre["qps"]
        dp = 100 * (post["p95_ms"] - pre["p95_ms"]) / pre["p95_ms"]
        ok = "MATCH" if pre["parity_sha"] == post["parity_sha"] else "DIFF"
        print(
            f"| **{s}** (`B={SHAPES[s][3]}`) "
            f"| {pre['qps']:.2f} ({pre['p50_ms']} / {pre['p95_ms']} ms) "
            f"| **{post['qps']:.2f}** ({post['p50_ms']} / {post['p95_ms']} ms) "
            f"| **{dq:+.1f}%** | **{dp:+.1f}%** | `{ok}` (`{post['parity_sha']}`) |"
        )