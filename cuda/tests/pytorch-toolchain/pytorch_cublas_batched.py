"""Check PyTorch CUDA matmul dispatch and device-scaled cuBLAS graph replay."""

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


def check_torch_matmul():
    previous_blas = torch.backends.cuda.preferred_blas_library()
    try:
        torch.backends.cuda.preferred_blas_library("cublas")
        for dtype in (torch.float16, torch.bfloat16):
            a = (torch.arange(3 * 5 * 7).reshape(3, 5, 7) % 9 - 4).double()
            b = (torch.arange(3 * 7 * 4).reshape(3, 7, 4) % 7 - 3).double()
            bias = (torch.arange(3 * 5 * 4).reshape(3, 5, 4) % 5 - 2).double()
            da, db, dc = (x.to(device="cuda", dtype=dtype) for x in (a, b, bias))
            single = torch.mm(da[0], db[0])
            batched = torch.baddbmm(dc, da, db, beta=-1, alpha=2)
            torch.testing.assert_close(single.cpu(), (a[0] @ b[0]).to(dtype), rtol=0, atol=0)
            expected = 2 * torch.bmm(a, b) - bias
            torch.testing.assert_close(batched.cpu(), expected.to(dtype), rtol=0, atol=0)
            print(f"PASS native PyTorch CUDA mm and baddbmm for {dtype}")
    finally:
        torch.backends.cuda.preferred_blas_library(previous_blas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cublas", type=Path)
    library = ct.CDLL(str(parser.parse_args().cublas.resolve()))
    ptr, op, size = ct.c_void_p, ct.c_int, ct.c_int64
    gemm = bind(library, "cublasZgemmBatched_64",
                [ptr, op, op, size, size, size, ptr, ptr, size, ptr, size, ptr, ptr, size, size])
    strided_gemm = bind(library, "cublasZgemmStridedBatched_64",
                        [ptr, op, op, size, size, size, ptr, ptr, size, size,
                         ptr, size, size, ptr, ptr, size, size, size])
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
    strided_c = torch.empty_like(initial_c)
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
                check(strided_gemm(handle, 0, 0, m, n, k, alpha.data_ptr(),
                                   a.data_ptr(), m, m * k, b.data_ptr(), k, k * n,
                                   beta.data_ptr(), strided_c.data_ptr(), m, m * n, batches))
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
            strided_c.copy_(initial_c)
            graph.replay()
        consumer.synchronize()
        expected = scale * torch.bmm(a_cpu[list(order)].transpose(-2, -1), b_cpu.transpose(-2, -1))
        expected += beta_value * c_cpu.transpose(-2, -1)
        torch.testing.assert_close(c.transpose(-2, -1).cpu(), expected, rtol=0, atol=0)
        expected_strided = scale * torch.bmm(a_cpu.transpose(-2, -1), b_cpu.transpose(-2, -1))
        expected_strided += beta_value * c_cpu.transpose(-2, -1)
        torch.testing.assert_close(strided_c.transpose(-2, -1).cpu(), expected_strided, rtol=0, atol=0)

    print("PASS PyTorch CUDA tensors and cuBLAS handle via cublasZgemmBatched_64 across two graph replays")
    print("PASS PyTorch CUDA tensors and cuBLAS handle via cublasZgemmStridedBatched_64 across two graph replays")
    check_torch_matmul()


if __name__ == "__main__":
    main()
