"""Run a CUDA 12.9 pointer-array GEMM using the active PyTorch CUDA handle."""

import argparse
import ctypes as ct
from pathlib import Path

import torch


def bind(library, name, argument_types):
    api = getattr(library, name)
    api.argtypes = argument_types
    api.restype = ct.c_int
    return api


def check(status):
    if status != 0:
        raise RuntimeError(f"cuBLAS returned status {status}")


def complex_tensor(shape, offset):
    count = 1
    for dimension in shape:
        count *= dimension
    values = torch.arange(offset, offset + count, dtype=torch.float64)
    return torch.complex(values.remainder(11) - 5, values.remainder(7) - 3).reshape(shape)


def pointers(storage, order):
    return torch.tensor([storage[i].data_ptr() for i in order], dtype=torch.int64, device=storage.device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cublas", type=Path)
    library = ct.CDLL(str(parser.parse_args().cublas.resolve()))
    ptr, op, size = ct.c_void_p, ct.c_int, ct.c_int64
    gemm = bind(library, "cublasZgemmBatched_64",
                [ptr, op, op, size, size, size, ptr, ptr, size, ptr, size, ptr, ptr, size, size])
    get_mode = bind(library, "cublasGetPointerMode_v2", [ptr, ct.POINTER(op)])
    set_mode = bind(library, "cublasSetPointerMode_v2", [ptr, op])
    get_stream = bind(library, "cublasGetStream_v2", [ptr, ct.POINTER(ptr)])

    batches, m, n, k = 3, 5, 3, 4
    a_cpu = complex_tensor((batches, k, m), 0)
    b_cpu = complex_tensor((batches, n, k), 13)
    c_cpu = complex_tensor((batches, n, m), 21)
    a = a_cpu.to("cuda")
    b = b_cpu.to("cuda")
    initial_c = c_cpu.to("cuda")
    c = torch.empty_like(initial_c)
    choices = [(2, 0, 1), (1, 2, 0)]
    alternatives = [pointers(a, order) for order in choices]
    a_array = torch.empty_like(alternatives[0])
    a_array.copy_(alternatives[0])
    b_array = pointers(b, range(batches))
    c_array = pointers(c, range(batches))
    scales = [2 - 1j, -1 + 2j]
    alpha_values = [torch.tensor(scale, device="cuda", dtype=torch.complex128) for scale in scales]
    alpha = alpha_values[0].clone()
    beta_value = -1 + 1j
    beta = torch.tensor(beta_value, device="cuda", dtype=torch.complex128)

    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.stream(consumer):
        handle = torch.cuda.current_blas_handle()
        handle_stream = ptr()
        check(get_stream(handle, ct.byref(handle_stream)))
        if handle_stream.value != consumer.cuda_stream:
            raise RuntimeError("PyTorch cuBLAS handle is bound to a different stream")
        original_mode = op()
        check(get_mode(handle, ct.byref(original_mode)))
        check(set_mode(handle, 1))  # CUBLAS_POINTER_MODE_DEVICE
        try:
            with torch.cuda.graph(graph, stream=consumer):
                check(gemm(handle, 0, 0, m, n, k, alpha.data_ptr(),
                           a_array.data_ptr(), m, b_array.data_ptr(), k, beta.data_ptr(),
                           c_array.data_ptr(), m, batches))
        finally:
            check(set_mode(handle, original_mode.value))

    for order, alternative, scale, scale_tensor in zip(choices, alternatives, scales, alpha_values):
        with torch.cuda.stream(producer):
            a_array.copy_(alternative)
            alpha.copy_(scale_tensor)
            ready = producer.record_event()
        with torch.cuda.stream(consumer):
            consumer.wait_event(ready)
            c.copy_(initial_c)
            graph.replay()
        consumer.synchronize()
        expected = scale * torch.bmm(a_cpu[list(order)].transpose(-2, -1), b_cpu.transpose(-2, -1))
        expected += beta_value * c_cpu.transpose(-2, -1)
        torch.testing.assert_close(c.transpose(-2, -1).cpu(), expected, rtol=0, atol=0)

    print("PASS PyTorch CUDA tensors and cuBLAS handle via cublasZgemmBatched_64 across two graph replays")


if __name__ == "__main__":
    main()
