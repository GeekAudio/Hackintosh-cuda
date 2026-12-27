"""Compare PyTorch GQA, uploaded CUDA graph replay and an independent CPU reference."""
import argparse
import ctypes as ct
import os
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


class InstantiateParams(ct.Structure):
    _fields_ = [
        ("flags", ct.c_ulonglong),
        ("uploadStream", ct.c_void_p),
        ("errNode_out", ct.c_void_p),
        ("result_out", ct.c_int),
    ]


def bind(runtime, name, *argtypes):
    fn = getattr(runtime, name)
    fn.argtypes = argtypes
    fn.restype = ct.c_int
    return fn


def check(rc, operation):
    if rc:
        raise RuntimeError(f"{operation} failed with CUDA status {rc}")


class UploadedGraph:
    """PyTorch owns the captured graph and its buffers. We own one executable."""

    def __init__(self, runtime, graph, stream):
        self.graph = graph
        self.handle = ct.c_void_p()
        pointer = ct.c_void_p
        self.launch = bind(runtime, "cudaGraphLaunch", pointer, pointer)
        self.upload = bind(runtime, "cudaGraphUpload", pointer, pointer)
        self.destroy = bind(runtime, "cudaGraphExecDestroy", pointer)
        instantiate = bind(runtime, "cudaGraphInstantiateWithParams",
                           ct.POINTER(pointer), pointer, ct.POINTER(InstantiateParams))
        params = InstantiateParams(2, stream.cuda_stream, None, 0)
        status = instantiate(ct.byref(self.handle), graph.raw_cuda_graph(), ct.byref(params))
        check(status, f"instantiate with upload (result={params.result_out})")

    def close(self):
        if self.handle.value:
            check(self.destroy(self.handle), "destroy executable")
            self.handle.value = None


def sample(shape, dtype, rng):
    return (torch.randn(shape, generator=rng) * 0.25).to(dtype)


def cpu_reference(q, k, v, weight):
    # Explicitly expand only the CPU reference, grouping consecutive query heads.
    group = q.shape[1] // k.shape[1]
    keys = k.float().repeat_interleave(group, dim=1)
    values = v.float().repeat_interleave(group, dim=1)
    scores = q.float() @ keys.transpose(-2, -1)
    attention = torch.softmax(scores / q.shape[-1]**0.5, dim=-1) @ values
    projected = attention.reshape(-1, weight.shape[0]) @ weight.float()
    return projected.relu()


def run_case(runtime, dtype, heads, kv_heads, length, depth):
    rng = torch.Generator().manual_seed(107)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    shape = (1, heads, 1, depth)
    kv_shape = (1, kv_heads, length, depth)
    q, k, v = [torch.empty(s, device="cuda", dtype=dtype) for s in (shape, kv_shape, kv_shape)]
    weight_cpu = sample((heads * depth, 128), dtype, rng) * 0.125
    weight = weight_cpu.cuda()

    def forward():
        context = scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return (context.reshape(1, heads * depth) @ weight).relu()

    sources, references = [], []
    for _ in range(5):
        inputs = [sample(s, dtype, rng) for s in (shape, kv_shape, kv_shape)]
        references.append(cpu_reference(*inputs, weight_cpu))
        sources.append([value.cuda() for value in inputs])
    producer.wait_stream(torch.cuda.current_stream())
    consumer.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(consumer), sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        for dst, src in zip((q, k, v), sources[0]):
            dst.copy_(src)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
            forward()
        operators = {event.key for event in profiler.key_averages()
                     if event.key.startswith("aten::_scaled_dot_product_")}
        if operators != {"aten::_scaled_dot_product_cudnn_attention"}:
            raise AssertionError(f"unexpected attention backend: {operators}")
        forward()
        consumer.synchronize()
        with torch.cuda.graph(graph, stream=consumer):
            output = forward()
        executable = UploadedGraph(runtime, graph, consumer)
        worst = 0.0
        try:
            for index in range(1, len(sources)):
                producer.wait_stream(consumer)
                with torch.cuda.stream(producer):
                    for dst, src in zip((q, k, v), sources[index]):
                        dst.copy_(src)
                consumer.wait_stream(producer)
                eager = forward()
                if index == 3:
                    check(executable.upload(executable.handle, consumer.cuda_stream), "repeat upload")
                check(executable.launch(executable.handle, consumer.cuda_stream), "replay")
                consumer.synchronize()
                result = output.cpu()
                torch.testing.assert_close(result, eager.cpu(), rtol=0, atol=0)
                atol = 1e-3 if dtype == torch.float16 else 6e-3
                torch.testing.assert_close(result.float(), references[index], rtol=0.01, atol=atol)
                worst = max(worst, (result.float() - references[index]).abs().max().item())
        finally:
            consumer.synchronize()
            executable.close()
            graph.reset()
    print(f"PASS cuDNN GQA {dtype} heads={heads}/{kv_heads} KV={length} depth={depth}, "
          f"4 event-ordered replays, 512 exact eager values, CPU max_abs_error={worst:.7g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, default=os.environ.get("NVK_CUDA_SDK"))
    args = parser.parse_args()
    if not args.sdk:
        parser.error("set NVK_CUDA_SDK or specify --sdk")
    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA-enabled PyTorch build and GPU are required")
    runtime = ct.CDLL(str(args.sdk / "bin/libcudart_nvk.dylib"))
    print("PyTorch", torch.__version__, torch.cuda.get_device_name(0))
    with torch.inference_mode():
        for dtype in (torch.float16, torch.bfloat16):
            run_case(runtime, dtype, 16, 8, 32, 128)
            run_case(runtime, dtype, 8, 2, 17, 64)


if __name__ == "__main__":
    main()
