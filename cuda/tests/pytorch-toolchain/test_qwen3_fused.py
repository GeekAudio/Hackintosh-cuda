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


def check_decode_cache(kernels, runtime):
    rng = torch.Generator().manual_seed(421)
    def inputs(shape):
        return torch.randn(shape, generator=rng).half().cuda()

    q = inputs((1, 1, 16, 128))
    k = inputs((1, 1, 8, 128))
    v = inputs(k.shape)
    qw, kw = inputs((128,)), inputs((128,))
    angles = torch.randn((1, 1, 128), generator=rng)
    args = (q, k, qw, kw, angles.cos().half().cuda(), angles.sin().half().cuda(), 1.e-6)
    capacity = 32
    # Offset by one full head and check the surrounding storage after replay.
    buffers = torch.full((2, 8 * capacity + 2, 128), -23.0, dtype=q.dtype, device=q.device)
    key, value = [b[1:-1].view(1, 8, capacity, 128) for b in buffers]
    slot = torch.zeros(1, device=q.device, dtype=torch.long)

    def launch():
        return kernels.qk(*args, cache=(v, key, value, slot))[0]

    expected = buffers.cpu()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
        buffers.fill_(-23.0)
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            query = launch()
        executable = UploadedGraph(runtime, graph, stream)
        try:
            for pos in (0, capacity - 1, 7, 7, -1, capacity, 1 << 32):
                q.copy_(inputs(q.shape))
                k.copy_(inputs(k.shape))
                v.copy_(inputs(v.shape))
                slot.fill_(pos)
                ref_query, ref_key = kernels.qk(*args)
                check(executable.launch(executable.handle, stream.cuda_stream), "cache replay")
                stream.synchronize()
                if 0 <= pos < capacity:
                    expected[0, 1 + pos:-1:capacity].copy_(ref_key.cpu()[0, :, 0])
                    expected[1, 1 + pos:-1:capacity].copy_(v.cpu()[0, 0])
                torch.testing.assert_close(query.cpu(), ref_query.cpu(), rtol=0, atol=0)
                torch.testing.assert_close(buffers.cpu(), expected, rtol=0, atol=0)
        finally:
            stream.synchronize()
            executable.close()
            graph.reset()

    for invalid in ((v, key, key, slot), (v, key, value, slot.int()),
                    (v, key[:, :, :1], value, slot), (v, key, value, slot.cpu())):
        try:
            kernels.qk(*args, cache=invalid)
        except ValueError:
            continue
        raise AssertionError("invalid cache arguments accepted")
    print("PASS direct KV writes: 7 exact graph replays, guards, bounds and alias rejection")


def main():
    sdk = Path(os.environ["NVK_CUDA_SDK"])
    runtime = ct.CDLL(str(sdk / "bin/libcudart_nvk.dylib"))
    with torch.inference_mode(), Qwen3Kernels(sdk) as kernels:
        check_case(kernels, runtime, 1, 1, 16, 8)
        check_case(kernels, runtime, 2, 7, 4, 2)
        check_case(kernels, runtime, 1, 28, 16, 8)
        check_decode_cache(kernels, runtime)


if __name__ == "__main__":
    main()
