"""Validate and time fixed-shape cuDNN grouped attention on uploaded CUDA graphs."""
import argparse
import csv
import ctypes as ct
import hashlib
import os
from pathlib import Path
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa

from pytorch_graph_upload import UploadedGraph, bind, check


CASES = (
    ("dense", 1, 1), ("dense", 1, 32), ("dense", 1, 128),
    ("dense", 1, 129), ("dense", 1, 512), ("dense", 1, 4096),
    ("dense", 1, 4097), ("dense", 7, 129), ("dense", 17, 37),
    ("causal", 25, 25), ("causal", 3, 17), ("causal", 65, 65),
    ("bias", 7, 23), ("padding", 7, 23), ("boolean", 7, 23),
    ("empty-row", 7, 23), ("empty-head", 7, 23),
)


def make_mask(mode, queries, keys, dtype):
    if mode in ("dense", "causal"):
        return None
    shape = (1, 16 if mode == "empty-head" else 1,
             1 if mode == "padding" else queries, keys)
    mask = torch.zeros(shape, dtype=dtype)
    mask[..., -(keys // 4):] = -torch.inf
    if mode == "empty-row":
        mask[:, :, 0] = -torch.inf
    elif mode == "empty-head":
        mask[:, 0] = -torch.inf
    elif mode == "bias":
        mask[..., :5] = torch.tensor([0.25, -0.5, 0.125, 0, 0.5], dtype=dtype)
    elif mode == "boolean":
        return mask == 0
    return mask


def run(runtime, dtype, mode, queries, keys, replays, check_graph):
    seed = 103 + 31 * queries + keys
    rng = torch.Generator().manual_seed(seed)
    q, k, v = [(torch.randn((1, heads, length, 128), generator=rng) * 0.5).to(dtype)
               for heads, length in ((16, queries), (8, keys), (8, keys))]
    mask = make_mask(mode, queries, keys, dtype)
    ref_mask = mask if mask is None or mask.dtype == torch.bool else mask.float()
    reference = sdpa(q.float(), k.float().repeat_interleave(2, 1),
                     v.float().repeat_interleave(2, 1), attn_mask=ref_mask,
                     is_causal=mode == "causal")
    x, y, z = (t.cuda() for t in (q, k, v))
    cuda_mask = None if mask is None else mask.cuda()

    def attention():
        return sdpa(x, y, z, attn_mask=cuda_mask, enable_gqa=True, is_causal=mode == "causal")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(stream), sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        direct = attention()
        attention()
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            output = attention()
        nodes = ct.c_size_t()
        get_nodes = bind(runtime, "cudaGraphGetNodes", ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_size_t))
        check(get_nodes(graph.raw_cuda_graph(), None, ct.byref(nodes)), "query captured nodes")
        if check_graph:
            # PyTorch converts a boolean mask to an additive bias in extra nodes.
            if keys <= 4096 and mode != "boolean" and nodes.value != 1:
                raise AssertionError(f"expected one attention kernel, got {nodes.value} nodes")
            if keys > 4096 and nodes.value <= 1:
                raise AssertionError("oversized attention row must use the general path")
        executable = UploadedGraph(runtime, graph, stream)
        try:
            for _ in range(3):
                check(executable.launch(executable.handle, stream.cuda_stream), "warmup")
            stream.synchronize()
            start = time.perf_counter_ns()
            for _ in range(replays):
                check(executable.launch(executable.handle, stream.cuda_stream), "launch")
            stream.synchronize()
            elapsed = (time.perf_counter_ns() - start) / (1000 * replays)
            actual = output.cpu()
            torch.testing.assert_close(actual, direct.cpu(), rtol=0, atol=0)
        finally:
            stream.synchronize()
            executable.close()
            graph.reset()

    atol = 0.001 if dtype == torch.float16 else 0.008
    torch.testing.assert_close(actual.float(), reference, rtol=0.01, atol=atol)
    if mode == "empty-row" and actual[:, :, 0].count_nonzero().item():
        raise AssertionError("fully masked query produced a nonzero output")
    if mode == "empty-head" and actual[:, 0].count_nonzero().item():
        raise AssertionError("fully masked head produced a nonzero output")
    raw = bytes(actual.contiguous().view(torch.uint8).reshape(-1).tolist())
    return (str(dtype), mode, queries, keys, nodes.value, replays, round(elapsed, 3),
            (actual.float() - reference).abs().max().item(), hashlib.sha256(raw).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, default=os.environ.get("NVK_CUDA_SDK"))
    parser.add_argument("--csv", type=Path, required=True, help="new output file")
    parser.add_argument("--replays", type=int, default=24)
    parser.add_argument("--check-graph", action="store_true", help="check the expected fused and fallback graphs")
    args = parser.parse_args()
    if not args.sdk or args.replays < 1:
        parser.error("set NVK_CUDA_SDK or --sdk and specify a positive replay count")
    runtime = ct.CDLL(str(args.sdk / "bin/libcudart_nvk.dylib"))
    print(torch.__version__, torch.cuda.get_device_name(0))
    with args.csv.open("x", newline="") as output, torch.inference_mode():
        writer = csv.writer(output)
        writer.writerow(("dtype", "mask", "queries", "keys", "nodes", "replays",
                         "us_per_replay", "max_abs_error", "sha256"))
        for dtype in (torch.float16, torch.bfloat16):
            for mode, queries, keys in CASES:
                row = run(runtime, dtype, mode, queries, keys, args.replays, args.check_graph)
                writer.writerow(row)
                print("PASS", *row[:8])


if __name__ == "__main__":
    main()
