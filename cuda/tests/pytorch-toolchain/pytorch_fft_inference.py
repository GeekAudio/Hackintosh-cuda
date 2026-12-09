"""Exercise native PyTorch CUDA FFTs with FP16/complex32 inputs and CPU oracles."""

import argparse
import math

import torch


FFT_RTOL = 3.0e-3
FFT_ATOL = 4.0e-3


def low_precision_complex_dtype():
    dtype = getattr(torch, "complex32", None)
    if dtype is None:
        dtype = getattr(torch, "chalf", None)
    if dtype is None:
        raise RuntimeError("this PyTorch build has no complex32/chalf dtype")
    return dtype


def generated_values(shape, seed, amplitude):
    count = math.prod(shape)
    index = torch.arange(count, dtype=torch.float64)
    phase = float(seed)
    values = amplitude * (
        0.63 * torch.sin(index * 0.137 + phase)
        + 0.37 * torch.cos(index * 0.071 - phase * 0.83)
    )
    return values.reshape(shape)


def make_real_input(shape, seed, amplitude=0.25):
    host = generated_values(shape, seed, amplitude).to(torch.float16).contiguous()
    return host, host.to(torch.float64)


def make_complex_input(shape, seed, amplitude=0.08):
    real = generated_values(shape, seed, amplitude).to(torch.float16)
    imag = generated_values(shape, seed + 0.47, amplitude * 0.71).to(torch.float16)
    packed = torch.stack((real, imag), dim=-1).contiguous()
    reference = torch.complex(real.to(torch.float64), imag.to(torch.float64))
    return packed, reference


def apply_fft(operation, value, options):
    norm = options.get("norm", "backward")
    if operation == "rfft":
        return torch.fft.rfft(value, n=options["n"], dim=options["dim"], norm=norm)
    if operation == "irfft":
        return torch.fft.irfft(value, n=options["n"], dim=options["dim"], norm=norm)
    if operation == "fft":
        return torch.fft.fft(value, n=options["n"], dim=options["dim"], norm=norm)
    if operation == "ifft":
        return torch.fft.ifft(value, n=options["n"], dim=options["dim"], norm=norm)
    if operation == "fftn":
        return torch.fft.fftn(value, s=options["s"], dim=options["dim"], norm=norm)
    if operation == "rfftn":
        return torch.fft.rfftn(value, s=options["s"], dim=options["dim"], norm=norm)
    if operation == "irfftn":
        return torch.fft.irfftn(value, s=options["s"], dim=options["dim"], norm=norm)
    raise ValueError(f"unknown FFT operation: {operation}")


def add_case(cases, operation, label, shape, options, seed, input_kind,
             amplitude=0.25):
    if input_kind == "real":
        host_input, cpu_input = make_real_input(shape, seed, amplitude)
        output_dtype = low_precision_complex_dtype() if operation in ("rfft", "rfftn") else torch.float16
    elif input_kind == "complex":
        host_input, cpu_input = make_complex_input(shape, seed, amplitude)
        output_dtype = low_precision_complex_dtype() if operation in ("fft", "ifft", "fftn") else torch.float16
    else:
        raise ValueError(f"unknown FFT input kind: {input_kind}")

    expected = apply_fft(operation, cpu_input, options)
    cases.append({
        "operation": operation,
        "label": label,
        "host_input": host_input,
        "input_kind": input_kind,
        "options": options,
        "expected": expected,
        "output_dtype": output_dtype,
    })


def make_audio_case():
    sample_rate = 16_000
    sample_count = sample_rate  # one second of a common 16 kHz inference input
    n_fft = 512
    win_length = 400             # 25 ms analysis window
    hop_length = 160             # 10 ms hop
    left = (n_fft - win_length) // 2

    host_audio, audio64 = make_real_input((1, sample_count), 0.19, 0.35)
    window64 = torch.hann_window(win_length, periodic=True, dtype=torch.float64)
    window16 = window64.to(torch.float16).contiguous()
    padded_window64 = torch.zeros(n_fft, dtype=torch.float64)
    padded_window64[left:left + win_length] = window16.to(torch.float64)

    frames64 = audio64.unfold(-1, n_fft, hop_length)
    # Match the STFT's FP16 pointwise windowing before using an FP64 FFT oracle.
    windowed16 = (frames64 * padded_window64).to(torch.float16)
    expected = torch.fft.rfft(
        windowed16.to(torch.float64), n=n_fft, dim=-1, norm="backward"
    ).transpose(-2, -1).contiguous()

    return {
        "label": "stft-hann-16khz-1s-window400-hop160-nfft512",
        "host_input": host_audio,
        "host_window": window16,
        "input_kind": "stft",
        "expected": expected,
        "output_dtype": low_precision_complex_dtype(),
        "audio_options": {
            "n_fft": n_fft,
            "hop_length": hop_length,
            "win_length": win_length,
        },
    }


def build_cases():
    cases = []
    add_case(cases, "rfft", "rfft-fp16-rank1-n256", (256,),
             {"n": 256, "dim": -1}, 0.11, "real")
    add_case(cases, "rfft", "rfft-fp16-rank2-n512", (2, 512),
             {"n": 512, "dim": -1}, 0.23, "real")
    add_case(cases, "irfft", "irfft-complex32-rank1-n256", (129,),
             {"n": 256, "dim": -1}, 0.31, "complex", amplitude=0.035)
    add_case(cases, "irfft", "irfft-complex32-rank2-n512", (2, 257),
             {"n": 512, "dim": -1}, 0.41, "complex", amplitude=0.025)

    add_case(cases, "fft", "fft-complex32-rank1-n256", (256,),
             {"n": 256, "dim": -1}, 0.53, "complex")
    add_case(cases, "ifft", "ifft-complex32-rank2-n512", (2, 512),
             {"n": 512, "dim": -1}, 0.67, "complex")
    add_case(cases, "fftn", "fftn-complex32-rank2-4x8", (4, 8),
             {"s": (4, 8), "dim": (0, 1)}, 0.79, "complex")
    add_case(cases, "fftn", "fftn-complex32-rank3-2x4x8", (2, 4, 8),
             {"s": (2, 4, 8), "dim": (0, 1, 2)}, 0.89, "complex")

    add_case(cases, "rfftn", "rfftn-fp16-rank2-4x8", (4, 8),
             {"s": (4, 8), "dim": (0, 1)}, 1.03, "real")
    add_case(cases, "rfftn", "rfftn-fp16-rank3-2x4x8", (2, 4, 8),
             {"s": (2, 4, 8), "dim": (0, 1, 2)}, 1.17, "real")
    add_case(cases, "irfftn", "irfftn-complex32-rank2-4x8", (4, 5),
             {"s": (4, 8), "dim": (0, 1)}, 1.29, "complex", amplitude=0.035)
    add_case(cases, "irfftn", "irfftn-complex32-rank3-2x4x8", (2, 4, 5),
             {"s": (2, 4, 8), "dim": (0, 1, 2)}, 1.41, "complex", amplitude=0.035)

    cases.append(make_audio_case())
    return cases


def make_device_input(case, device):
    storage = case["host_input"].to(device=device, non_blocking=True)
    if case["input_kind"] == "complex":
        return torch.view_as_complex(storage)
    return storage


def run_case(case, device_input, window):
    if case["input_kind"] == "stft":
        options = case["audio_options"]
        return torch.stft(
            device_input,
            n_fft=options["n_fft"],
            hop_length=options["hop_length"],
            win_length=options["win_length"],
            window=window,
            center=False,
            normalized=False,
            onesided=True,
            return_complex=True,
        )
    return apply_fft(case["operation"], device_input, case["options"])


def verify_output(actual, expected, expected_dtype, label):
    if tuple(actual.shape) != tuple(expected.shape):
        raise RuntimeError(
            f"{label}: shape {tuple(actual.shape)} != oracle {tuple(expected.shape)}"
        )
    if not actual.is_cuda:
        raise RuntimeError(f"{label}: output is on {actual.device}, not CUDA")
    if actual.dtype != expected_dtype:
        raise RuntimeError(
            f"{label}: output dtype {actual.dtype} != expected {expected_dtype}"
        )

    actual_cpu = actual.detach().to(device="cpu")
    actual64 = actual_cpu.to(dtype=expected.dtype)
    if not bool(torch.isfinite(actual64).all().item()):
        raise RuntimeError(f"{label}: output contains NaN or infinity")
    if not bool(torch.isfinite(expected).all().item()):
        raise RuntimeError(f"{label}: CPU oracle contains NaN or infinity")

    error = (actual64 - expected).abs()
    tolerance = FFT_ATOL + FFT_RTOL * expected.abs()
    outside = error > tolerance
    max_error = float(error.max().item())
    if bool(outside.any().item()):
        index = tuple(int(axis) for axis in outside.nonzero()[0].tolist())
        got = actual64[index].item()
        want = expected[index].item()
        allowed = tolerance[index].item()
        raise RuntimeError(
            f"{label}: CPU FP64 oracle mismatch at {index}: actual={got}, "
            f"expected={want}, abs_error={error[index].item():.8g}, "
            f"tolerance={allowed:.8g}, max_abs_error={max_error:.8g}"
        )
    return max_error


def run(device):
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA is unavailable; run this on the CUDA host")
    if device.type != "cuda":
        raise RuntimeError("the FFT inference test requires a CUDA device")
    low_precision_complex_dtype()

    cases = build_cases()
    producer = torch.cuda.Stream(device=device)
    consumer = torch.cuda.Stream(device=device)
    produced = torch.cuda.Event()
    completed = torch.cuda.Event()
    outputs = []

    # Upload all FP16 inputs on one nondefault stream, then make a second stream
    # wait for that event before dispatching the native PyTorch FFT operations.
    with torch.cuda.stream(producer):
        for case in cases:
            case["device_input"] = make_device_input(case, device)
            if case["input_kind"] == "stft":
                case["device_window"] = case["host_window"].to(
                    device=device, non_blocking=True
                )
        produced.record(producer)

    with torch.cuda.stream(consumer):
        consumer.wait_event(produced)
        for case in cases:
            window = case.get("device_window")
            outputs.append(run_case(case, case["device_input"], window))
        completed.record(consumer)

    completed.synchronize()
    for case, output in zip(cases, outputs):
        max_error = verify_output(
            output, case["expected"], case["output_dtype"], case["label"]
        )
        print(
            f"PASS {case['label']}: shape={tuple(output.shape)} "
            f"dtype={output.dtype} max_abs_error={max_error:.8g}"
        )

    print(
        f"PASS native PyTorch CUDA FFT inference: {len(cases)} cases; "
        f"FP16/complex32, ranks 1-3, nondefault producer/consumer streams, "
        f"event dependency, and 16 kHz Hann STFT"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="CUDA device (default: cuda)")
    args = parser.parse_args()
    run(torch.device(args.device))


if __name__ == "__main__":
    main()
