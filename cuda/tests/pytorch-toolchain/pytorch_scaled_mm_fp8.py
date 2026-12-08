#!/usr/bin/env python3
"""Exercise the NVK PyTorch sm_86 tensorwise FP8 scaled-mm route.

The normal mode requires a real CUDA device with compute capability 8.6 and
calls the public torch._scaled_mm entrypoint. --reference-only runs the same
input decoding and FP64 CPU matrix oracle without importing PyTorch.
"""

from __future__ import annotations

import argparse
import math
from typing import Iterable


M = 16
K = 16
N = 32

_PALETTES = {
    "e4m3fn": (0x20, 0x28, 0x30, 0x38, 0x3C, 0x40, 0xA8, 0xB8),
    "e5m2": (0x30, 0x34, 0x38, 0x3C, 0x3E, 0x40, 0xB4, 0xBC),
}

def decode_fp8(code: int, fmt: str) -> float:
    sign = -1.0 if code & 0x80 else 1.0
    if fmt == "e4m3fn":
        exponent = (code >> 3) & 0x0F
        mantissa = code & 0x07
        if exponent == 0:
            value = (mantissa / 8.0) * (2.0 ** (1 - 7))
        elif exponent == 0x0F and mantissa == 0x07:
            raise ValueError(f"NaN code is not in the test palette: 0x{code:02x}")
        else:
            value = (1.0 + mantissa / 8.0) * (2.0 ** (exponent - 7))
        return sign * value

    if fmt == "e5m2":
        exponent = (code >> 2) & 0x1F
        mantissa = code & 0x03
        if exponent == 0:
            value = (mantissa / 4.0) * (2.0 ** (1 - 15))
        elif exponent == 0x1F:
            raise ValueError(f"Inf/NaN code is not in the test palette: 0x{code:02x}")
        else:
            value = (1.0 + mantissa / 4.0) * (2.0 ** (exponent - 15))
        return sign * value

    raise ValueError(f"Unknown FP8 format: {fmt}")


def make_codes(rows: int, cols: int, fmt: str, seed: int) -> list[int]:
    palette = _PALETTES[fmt]
    return [palette[(index * 5 + seed * 3) % len(palette)] for index in range(rows * cols)]


def decode_matrix(codes: Iterable[int], rows: int, cols: int, fmt: str) -> list[list[float]]:
    values = [decode_fp8(code, fmt) for code in codes]
    return [values[row * cols : (row + 1) * cols] for row in range(rows)]


def make_bias_values(length: int, seed: int) -> list[float]:
    # Eighths are exactly representable in both Half and BFloat16.
    return [(((index * 5 + seed * 3) % 17) - 8) / 8.0 for index in range(length)]


def cpu_double_oracle(
    a_codes: list[int],
    a_fmt: str,
    b_codes: list[int],
    b_fmt: str,
    scale_a: float,
    scale_b: float,
    bias: list[float] | None = None,
) -> list[list[float]]:
    a = decode_matrix(a_codes, M, K, a_fmt)
    b = decode_matrix(b_codes, K, N, b_fmt)
    scale = scale_a * scale_b
    return [
        [
            math.fsum(a[row][inner] * b[inner][col] for inner in range(K)) * scale
            + (bias[col] if bias is not None else 0.0)
            for col in range(N)
        ]
        for row in range(M)
    ]


def run_reference_only() -> None:
    case_count = 0
    for a_fmt, b_fmt in (("e4m3fn", "e4m3fn"), ("e4m3fn", "e5m2"), ("e5m2", "e4m3fn")):
        a_codes = make_codes(M, K, a_fmt, 1)
        b_codes = make_codes(K, N, b_fmt, 2)
        first = cpu_double_oracle(a_codes, a_fmt, b_codes, b_fmt, 0.5, 1.25)
        updated = cpu_double_oracle(a_codes, a_fmt, b_codes, b_fmt, 1.5, 0.25)
        bias_values = make_bias_values(N, seed=2)
        biased = cpu_double_oracle(
            a_codes, a_fmt, b_codes, b_fmt, 0.5, 1.25, bias_values
        )
        if first == updated:
            raise AssertionError("changing scalar scales did not change the CPU oracle")
        if not all(math.isfinite(value) for row in first + updated for value in row):
            raise AssertionError("CPU double oracle produced a non-finite output")
        for row in range(M):
            for col in range(N):
                if not math.isclose(
                    biased[row][col] - first[row][col], bias_values[col],
                    rel_tol=0.0, abs_tol=1e-12,
                ):
                    raise AssertionError("CPU oracle did not broadcast bias along output columns")
        case_count += 1
    print(
        f"reference-only: {case_count} FP8 format pairs, two scale sets and nonconstant "
        "column-bias oracle OK"
    )


def assert_matches(torch, actual, oracle, output_dtype, rtol, atol, label: str) -> None:
    expected_shape = (len(oracle), len(oracle[0]))
    if not actual.is_cuda or actual.dtype != output_dtype or tuple(actual.shape) != expected_shape:
        raise AssertionError(
            f"{label}: unexpected output device, dtype or shape: "
            f"{actual.device}, {actual.dtype}, {tuple(actual.shape)}"
        )
    expected = torch.tensor(oracle, dtype=torch.float64).to(output_dtype).to(torch.float64)
    actual64 = actual.to(torch.float64).cpu()
    expected64 = expected.cpu()
    close = torch.isclose(actual64, expected64, rtol=rtol, atol=atol)
    if not bool(close.all()):
        max_error = (actual64 - expected64).abs().max().item()
        raise AssertionError(f"{label} failed: max abs error {max_error}")


def run_graph_scale_replay(torch, device, formats) -> None:
    a_fmt, b_fmt = "e4m3fn", "e5m2"
    a_codes = make_codes(M, K, a_fmt, 1)
    b_codes = make_codes(K, N, b_fmt, 2)
    a = torch.tensor(a_codes, dtype=torch.uint8).reshape(M, K).to(device).view(formats[a_fmt])
    b_row_major = torch.tensor(b_codes, dtype=torch.uint8).reshape(K, N).to(device).view(formats[b_fmt])
    b = b_row_major.t().contiguous().t()
    if not a.is_contiguous() or b.stride(0) != 1:
        raise AssertionError(f"unexpected scaled-mm layouts: A={a.stride()}, B={b.stride()}")

    scale_a = torch.tensor(0.5, dtype=torch.float32, device=device)
    scale_b = torch.tensor(1.25, dtype=torch.float32, device=device)
    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(capture_stream):
        for _ in range(2):
            torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.float32)
    capture_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        captured_output = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.float32)
    torch.cuda.synchronize(device)

    producer_stream = torch.cuda.current_stream(device)
    scale_ready = torch.cuda.Event()
    for scale_value_a, scale_value_b in ((0.5, 1.25), (1.5, 0.25)):
        scale_a.fill_(scale_value_a)
        scale_b.fill_(scale_value_b)
        scale_ready.record(producer_stream)
        capture_stream.wait_event(scale_ready)
        with torch.cuda.stream(capture_stream):
            graph.replay()
        capture_stream.synchronize()
        oracle = cpu_double_oracle(
            a_codes, a_fmt, b_codes, b_fmt, scale_value_a, scale_value_b
        )
        assert_matches(
            torch,
            captured_output,
            oracle,
            torch.float32,
            2e-4,
            2e-4,
            f"CUDA Graph replay {a_fmt}x{b_fmt}, scales=({scale_value_a}, {scale_value_b})",
        )
        print(
            f"PASS CUDA Graph replay {a_fmt}x{b_fmt}; "
            f"non-default stream; scales=({scale_value_a}, {scale_value_b})"
        )


def make_gpu_matrices(torch, device, formats, a_fmt: str, b_fmt: str):
    a_codes = make_codes(M, K, a_fmt, 1)
    b_codes = make_codes(K, N, b_fmt, 2)
    a = torch.tensor(a_codes, dtype=torch.uint8).reshape(M, K).to(device).view(formats[a_fmt])
    b_row_major = torch.tensor(b_codes, dtype=torch.uint8).reshape(K, N).to(device).view(formats[b_fmt])
    b = b_row_major.t().contiguous().t()
    if not a.is_contiguous() or b.stride(0) != 1:
        raise AssertionError(f"unexpected scaled-mm layouts: A={a.stride()}, B={b.stride()}")
    return a_codes, b_codes, a, b


def run_bias_cases(torch, device, formats) -> int:
    format_pairs = (("e4m3fn", "e4m3fn"), ("e4m3fn", "e5m2"), ("e5m2", "e4m3fn"))
    bias_outputs = (
        ("float16", torch.float16, torch.float16, 2e-3, 2e-3),
        ("bfloat16", torch.bfloat16, torch.bfloat16, 1e-2, 1e-2),
    )
    scale_a_value, scale_b_value = 0.75, 1.25
    scale_a = torch.tensor(scale_a_value, dtype=torch.float32, device=device)
    scale_b = torch.tensor(scale_b_value, dtype=torch.float32, device=device)
    checks = 0

    for a_fmt, b_fmt in format_pairs:
        a_codes, b_codes, a, b = make_gpu_matrices(torch, device, formats, a_fmt, b_fmt)
        for output_name, output_dtype, bias_dtype, rtol, atol in bias_outputs:
            for seed in (1, 4):
                bias_values = make_bias_values(N, seed)
                if len(set(bias_values)) < 2:
                    raise AssertionError("bias test values must vary across output columns")
                bias = torch.tensor(bias_values, dtype=bias_dtype, device=device)
                actual = torch._scaled_mm(
                    a, b, scale_a, scale_b, bias=bias, out_dtype=output_dtype
                )
                torch.cuda.synchronize(device)
                oracle = cpu_double_oracle(
                    a_codes, a_fmt, b_codes, b_fmt,
                    scale_a_value, scale_b_value, bias_values,
                )
                assert_matches(
                    torch, actual, oracle, output_dtype, rtol, atol,
                    f"{a_fmt}x{b_fmt} + {output_name} bias, seed={seed}",
                )
                checks += 1
                print(
                    f"PASS {a_fmt}x{b_fmt} + {output_name} bias; "
                    f"nonconstant column vector of length {N}"
                )
    return checks


def expect_scaled_mm_error(call, expected: str, label: str) -> None:
    try:
        call()
    except RuntimeError as error:
        if expected not in str(error):
            raise AssertionError(
                f"{label}: expected upstream error containing {expected!r}, got {error}"
            ) from error
        print(f"PASS upstream _scaled_mm rejection: {label}")
    else:
        raise AssertionError(f"{label}: expected _scaled_mm to raise {expected!r}")


def check_bias_contract_rejections(torch, device, formats) -> None:
    _, _, a, b = make_gpu_matrices(torch, device, formats, "e4m3fn", "e4m3fn")
    scale_a = torch.tensor(0.5, dtype=torch.float32, device=device)
    scale_b = torch.tensor(1.25, dtype=torch.float32, device=device)
    half_bias = torch.tensor(make_bias_values(N, 1), dtype=torch.float16, device=device)
    bfloat_bias = torch.tensor(make_bias_values(N, 2), dtype=torch.bfloat16, device=device)
    float_bias = torch.tensor(make_bias_values(N, 3), dtype=torch.float32, device=device)
    short_bias = torch.tensor(make_bias_values(N - 1, 4), dtype=torch.float16, device=device)

    expect_scaled_mm_error(
        lambda: torch._scaled_mm(
            a, b, scale_a, scale_b, bias=half_bias, out_dtype=torch.float32
        ),
        "Bias is not supported when out_dtype is set to Float32",
        "FP32 output with bias",
    )
    expect_scaled_mm_error(
        lambda: torch._scaled_mm(
            a, b, scale_a, scale_b, bias=bfloat_bias, out_dtype=torch.float16
        ),
        "Bias must be Float16 to compute Half output",
        "Half output with BFloat16 bias",
    )
    expect_scaled_mm_error(
        lambda: torch._scaled_mm(
            a, b, scale_a, scale_b, bias=half_bias, out_dtype=torch.bfloat16
        ),
        "Bias must be BFloat16 to compute BFloat16 output",
        "BFloat16 output with Half bias",
    )
    expect_scaled_mm_error(
        lambda: torch._scaled_mm(
            a, b, scale_a, scale_b, bias=float_bias, out_dtype=torch.float16
        ),
        "Bias must be either Half or BFloat16",
        "Float32 bias",
    )
    expect_scaled_mm_error(
        lambda: torch._scaled_mm(
            a, b, scale_a, scale_b, bias=short_bias, out_dtype=torch.float16
        ),
        f"Bias must be size {N}",
        "wrong-length bias",
    )


def run_graph_bias_replay(torch, device, formats) -> None:
    a_fmt, b_fmt = "e4m3fn", "e5m2"
    a_codes, b_codes, a, b = make_gpu_matrices(torch, device, formats, a_fmt, b_fmt)
    bias_dtype = torch.bfloat16
    initial_bias_values = make_bias_values(N, seed=1)
    bias = torch.tensor(initial_bias_values, dtype=bias_dtype, device=device)
    scale_a_value, scale_b_value = 0.5, 1.25
    scale_a = torch.tensor(scale_a_value, dtype=torch.float32, device=device)
    scale_b = torch.tensor(scale_b_value, dtype=torch.float32, device=device)
    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(capture_stream):
        for _ in range(2):
            torch._scaled_mm(
                a, b, scale_a, scale_b, bias=bias, out_dtype=torch.bfloat16
            )
    capture_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        captured_output = torch._scaled_mm(
            a, b, scale_a, scale_b, bias=bias, out_dtype=torch.bfloat16
        )
    torch.cuda.synchronize(device)

    producer_stream = torch.cuda.current_stream(device)
    bias_ready = torch.cuda.Event()
    for seed in (1, 5):
        bias_values = make_bias_values(N, seed)
        bias.copy_(torch.tensor(bias_values, dtype=bias_dtype, device=device))
        bias_ready.record(producer_stream)
        capture_stream.wait_event(bias_ready)
        with torch.cuda.stream(capture_stream):
            graph.replay()
        capture_stream.synchronize()
        oracle = cpu_double_oracle(
            a_codes, a_fmt, b_codes, b_fmt,
            scale_a_value, scale_b_value, bias_values,
        )
        assert_matches(
            torch, captured_output, oracle, torch.bfloat16, 1e-2, 1e-2,
            f"CUDA Graph bias replay {a_fmt}x{b_fmt}, seed={seed}",
        )
        print(
            f"PASS CUDA Graph bias replay {a_fmt}x{b_fmt}; "
            f"non-default stream; seed={seed}"
        )


def check_e5m2_pair_rejected(torch, device, formats) -> None:
    codes = make_codes(K, K, "e5m2", 3)
    a = torch.tensor(codes, dtype=torch.uint8).reshape(K, K).to(device).view(formats["e5m2"])
    b_row_major = torch.tensor(codes, dtype=torch.uint8).reshape(K, K).to(device).view(formats["e5m2"])
    b = b_row_major.t().contiguous().t()
    scale_a = torch.tensor(1.0, dtype=torch.float32, device=device)
    scale_b = torch.tensor(1.0, dtype=torch.float32, device=device)
    try:
        bias = torch.zeros(K, dtype=torch.float16, device=device)
        torch._scaled_mm(a, b, scale_a, scale_b, bias=bias, out_dtype=torch.float16)
    except RuntimeError as error:
        if "Multiplication of two Float8_e5m2 matrices is not supported" not in str(error):
            raise
        print("PASS upstream E5M2 x E5M2 rejection remains intact")
    else:
        raise AssertionError("upstream E5M2 x E5M2 rejection was bypassed")


def run_gpu(graph_replay: bool = True) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --reference-only for the CPU oracle")
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    if capability != (8, 6):
        raise RuntimeError(f"This integration test targets a real sm_86 GPU; detected {capability}")

    formats = {
        "e4m3fn": torch.float8_e4m3fn,
        "e5m2": torch.float8_e5m2,
    }
    output_types = (
        ("float32", torch.float32, 2e-4, 2e-4),
        ("float16", torch.float16, 2e-3, 2e-3),
        ("bfloat16", torch.bfloat16, 1e-2, 1e-2),
    )
    format_pairs = (("e4m3fn", "e4m3fn"), ("e4m3fn", "e5m2"), ("e5m2", "e4m3fn"))
    scale_pairs = ((0.5, 1.25), (1.5, 0.25))
    checks = 0
    compute_stream = torch.cuda.Stream(device=device)
    producer_stream = torch.cuda.current_stream(device)
    scale_ready = torch.cuda.Event()

    print(f"device: {torch.cuda.get_device_name(device)}; capability: {capability}")
    for a_fmt, b_fmt in format_pairs:
        a_codes = make_codes(M, K, a_fmt, 1)
        b_codes = make_codes(K, N, b_fmt, 2)
        a = torch.tensor(a_codes, dtype=torch.uint8).reshape(M, K).to(device).view(formats[a_fmt])
        b_row_major = torch.tensor(b_codes, dtype=torch.uint8).reshape(K, N).to(device).view(formats[b_fmt])
        b = b_row_major.t().contiguous().t()
        if not a.is_contiguous() or b.stride(0) != 1:
            raise AssertionError(f"unexpected scaled-mm layouts: A={a.stride()}, B={b.stride()}")
        scale_a = torch.tensor(0.0, dtype=torch.float32, device=device)
        scale_b = torch.tensor(0.0, dtype=torch.float32, device=device)

        for scale_value_a, scale_value_b in scale_pairs:
            scale_a.fill_(scale_value_a)
            scale_b.fill_(scale_value_b)
            scale_ready.record(producer_stream)
            compute_stream.wait_event(scale_ready)
            for output_name, output_dtype, rtol, atol in output_types:
                with torch.cuda.stream(compute_stream):
                    actual = torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=output_dtype)
                compute_stream.synchronize()
                oracle = cpu_double_oracle(
                    a_codes, a_fmt, b_codes, b_fmt, scale_value_a, scale_value_b
                )
                assert_matches(
                    torch,
                    actual,
                    oracle,
                    output_dtype,
                    rtol,
                    atol,
                    f"{a_fmt}x{b_fmt} -> {output_name}, scales=({scale_value_a}, {scale_value_b})",
                )
                checks += 1
                print(
                    f"PASS {a_fmt}x{b_fmt} -> {output_name}; "
                    f"non-default stream; scales=({scale_value_a}, {scale_value_b})"
                )

    print(f"PASS {checks} native torch._scaled_mm checks against the CPU double oracle")
    bias_checks = run_bias_cases(torch, device, formats)
    check_bias_contract_rejections(torch, device, formats)
    print(
        f"PASS {bias_checks} native torch._scaled_mm FP8 bias checks; "
        "Half/BFloat16 output and bias dtypes matched"
    )
    check_e5m2_pair_rejected(torch, device, formats)
    if graph_replay:
        run_graph_scale_replay(torch, device, formats)
        run_graph_bias_replay(torch, device, formats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-only",
        action="store_true",
        help="run the standalone CPU double oracle without importing PyTorch",
    )
    parser.add_argument(
        "--no-graph-replay",
        action="store_true",
        help="skip the CUDA Graph replay scale-pointer check",
    )
    args = parser.parse_args()
    if args.reference_only:
        run_reference_only()
    else:
        run_gpu(graph_replay=not args.no_graph_replay)


if __name__ == "__main__":
    main()
