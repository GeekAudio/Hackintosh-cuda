"""GPU vs CPU for Qwen3 FP16 normalization, paired RoPE and CUDA Graph replay."""
import os
import ctypes as ct
from pathlib import Path

import torch

from pytorch_graph_upload import UploadedGraph, check
from qwen3_fused import Qwen3Kernels


def reference(x, scale, eps):
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)).half() * scale


def rotated(x, weight, cos, sin, eps):
    y = reference(x, weight, eps).transpose(1, 2)
    left, right = y.chunk(2, dim=-1)
    return (y * cos.unsqueeze(1)) + (torch.cat((-right, left), dim=-1) * sin.unsqueeze(1))


def check_case(kernels, runtime, batch, seq, heads, kv_heads):
    rng = torch.Generator().manual_seed(3001)
    eps = 1e-6
    shapes = [(batch, seq, 1024), (1024,), (batch, seq, heads, 128),
              (batch, seq, kv_heads, 128), (128,), (128,), (batch, seq, 128)]
    sources, references = [], []
    for repeat in range(4):
        x, w, q, k, qw, kw, angles = [torch.randn(s, generator=rng).half() for s in shapes]
        if repeat == 0:
            x.zero_()
            q.zero_()
        if repeat == 1:
            k.mul_(0.001)
            x.mul_(256)
        c, s = angles.cos(), angles.sin()
        references.append((reference(x, w, eps), rotated(q, qw, c, s, eps),
                           rotated(k, kw, c, s, eps)))
        sources.append([z.cuda() for z in (x, w, q, k, qw, kw, c, s)])

    inputs = [z.clone() for z in sources[0]]
    def launch():
        return (kernels.norm(inputs[0], inputs[1], eps), *kernels.qk(*inputs[2:], eps))

    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    consumer.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(consumer):
        launch()
        consumer.synchronize()
        with torch.cuda.graph(graph, stream=consumer):
            outputs = launch()
        executable = UploadedGraph(runtime, graph, consumer)
        try:
            max_error = 0
            for i, source in enumerate(sources):
                producer.wait_stream(consumer)
                with torch.cuda.stream(producer):
                    for dst, src in zip(inputs, source):
                        dst.copy_(src)
                consumer.wait_stream(producer)
                eager = launch()
                if i == 2:
                    check(executable.upload(executable.handle, consumer.cuda_stream), "repeat upload")
                check(executable.launch(executable.handle, consumer.cuda_stream), "replay")
                consumer.synchronize()
                for result, direct, ref in zip(outputs, eager, references[i]):
                    if not result.is_contiguous():
                        raise AssertionError("output layout must be contiguous")
                    cpu = result.cpu()
                    torch.testing.assert_close(cpu, direct.cpu(), rtol=0, atol=0)
                    torch.testing.assert_close(cpu, ref, rtol=0.002, atol=0.003)
                    max_error = max(max_error, (cpu.float() - ref.float()).abs().max().item())
        finally:
            consumer.synchronize()
            executable.close()
            graph.reset()

    for invalid in (lambda: kernels.norm(inputs[0].float(), inputs[1], eps),
                    lambda: kernels.norm(inputs[0], inputs[1], float("nan")),
                    lambda: kernels.norm(inputs[0], inputs[1][1:], eps),
                    lambda: kernels.qk(*inputs[2:-1], inputs[-1][..., :-1], eps),
                    lambda: kernels.qk(inputs[2].cpu(), *inputs[3:], eps)):
        try:
            invalid()
        except ValueError:
            continue
        raise AssertionError("invalid arguments accepted")
    print(f"PASS Qwen3 FP16 batch={batch} seq={seq} heads={heads}/{kv_heads} "
          f"4 event-ordered graph replays equal eager, CPU max_abs={max_error:.8g}")


def main():
    sdk = Path(os.environ["NVK_CUDA_SDK"])
    runtime = ct.CDLL(str(sdk / "bin/libcudart_nvk.dylib"))
    with torch.inference_mode(), Qwen3Kernels(sdk) as kernels:
        check_case(kernels, runtime, 1, 1, 16, 8)
        check_case(kernels, runtime, 2, 7, 4, 2)
        check_case(kernels, runtime, 1, 28, 16, 8)


if __name__ == "__main__":
    main()
