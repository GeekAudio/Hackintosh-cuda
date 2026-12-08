"""Run an FP8-projected GQA attention block through native PyTorch CUDA APIs."""

import argparse
import math
import struct

import torch
from torch.nn.functional import scaled_dot_product_attention


FORMATS = {
    "e4m3": {"dtype": torch.float8_e4m3fn, "exponent_bits": 4,
             "mantissa_bits": 3, "bias": 7, "max_code": 0x7E},
    "e5m2": {"dtype": torch.float8_e5m2, "exponent_bits": 5,
             "mantissa_bits": 2, "bias": 15, "max_code": 0x7B},
}

BATCH = 1
SEQUENCE = 16
EMBED = 64
QUERY_HEADS = 4
KV_HEADS = 2
HEAD_DIM = EMBED // QUERY_HEADS


def fp8_codebook(format_name):
    spec = FORMATS[format_name]
    exponent_limit = (1 << spec["exponent_bits"]) - 1
    mantissa_limit = 1 << spec["mantissa_bits"]
    values = [(0, 0.0)]
    for exponent in range(exponent_limit):
        for mantissa in range(mantissa_limit):
            code = (exponent << spec["mantissa_bits"]) | mantissa
            if code > spec["max_code"]:
                continue
            if exponent == 0:
                decoded = math.ldexp(float(mantissa), 1 - spec["bias"]
                                     - spec["mantissa_bits"])
            else:
                significand = 1.0 + mantissa / mantissa_limit
                decoded = math.ldexp(significand, exponent - spec["bias"])
            values.append((code, decoded))
    return values


CODEBOOKS = {name: fp8_codebook(name) for name in FORMATS}


def encode_fp8(value, format_name):
    sign = 0x80 if value < 0.0 else 0
    magnitude = min(abs(value), CODEBOOKS[format_name][-1][1])
    nearest_code = 0
    nearest_value = 0.0
    nearest_distance = math.inf
    for code, decoded in CODEBOOKS[format_name]:
        distance = abs(decoded - magnitude)
        if distance < nearest_distance or (
            distance == nearest_distance and code % 2 == 0 and nearest_code % 2
        ):
            nearest_code = code
            nearest_value = decoded
            nearest_distance = distance
    return sign | nearest_code, -nearest_value if sign else nearest_value


def quantize_fp8(values, format_name):
    encoded = [encode_fp8(value, format_name) for value in values]
    return [item[0] for item in encoded], [item[1] for item in encoded]


def device_fp8(codes, shape, format_name, device):
    storage = torch.tensor(codes, dtype=torch.uint8).reshape(shape)
    return storage.view(FORMATS[format_name]["dtype"]).to(device=device)


def generated_values(count, phase, amplitude):
    return [
        amplitude * math.sin((index + 1) * 0.071 + phase)
        + amplitude * 0.31 * math.cos((index + 5) * 0.053 - phase)
        for index in range(count)
    ]


def round_float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def cpu_linear(inputs, weights, rows, columns, reduction, scale_a, scale_b):
    output = []
    combined_scale = scale_a * scale_b
    for row in range(rows):
        input_offset = row * reduction
        for column in range(columns):
            total = 0.0
            for inner in range(reduction):
                total += (inputs[input_offset + inner]
                          * weights[column * reduction + inner])
            output.append(round_float32(total * combined_scale))
    return output


def token_major_to_bhsd(values, heads):
    output = []
    for batch in range(BATCH):
        for head in range(heads):
            for token in range(SEQUENCE):
                start = (batch * SEQUENCE + token) * heads * HEAD_DIM
                output.extend(values[start + head * HEAD_DIM:
                                     start + (head + 1) * HEAD_DIM])
    return output


def bhsd_to_token_major(values):
    output = []
    for batch in range(BATCH):
        for token in range(SEQUENCE):
            for head in range(QUERY_HEADS):
                start = (((batch * QUERY_HEADS + head) * SEQUENCE + token)
                         * HEAD_DIM)
                output.extend(values[start:start + HEAD_DIM])
    return output


def cpu_attention(query, key, value):
    output = []
    head_ratio = QUERY_HEADS // KV_HEADS
    attention_scale = 1.0 / math.sqrt(HEAD_DIM)
    for batch in range(BATCH):
        for head in range(QUERY_HEADS):
            kv_head = head // head_ratio
            for query_token in range(SEQUENCE):
                scores = []
                for key_token in range(query_token + 1):
                    q_start = (((batch * QUERY_HEADS + head) * SEQUENCE
                                + query_token) * HEAD_DIM)
                    k_start = (((batch * KV_HEADS + kv_head) * SEQUENCE
                                + key_token) * HEAD_DIM)
                    dot = sum(query[q_start + d] * key[k_start + d]
                              for d in range(HEAD_DIM))
                    scores.append(dot * attention_scale)
                maximum = max(scores)
                exponentials = [math.exp(score - maximum) for score in scores]
                denominator = sum(exponentials)
                probabilities = [weight / denominator for weight in exponentials]
                for component in range(HEAD_DIM):
                    total = 0.0
                    for key_token, probability in enumerate(probabilities):
                        v_start = (((batch * KV_HEADS + kv_head) * SEQUENCE
                                    + key_token) * HEAD_DIM)
                        total += probability * value[v_start + component]
                    output.append(round_float32(total))
    return output


def make_scale(value, device):
    return torch.tensor([value], dtype=torch.float32, device=device)


def verify_fp32_output(actual, expected, shape, label, tolerance=5.0e-5):
    if (not actual.is_cuda or actual.dtype != torch.float32
            or tuple(actual.shape) != shape):
        raise RuntimeError(
            f"{label} output contract mismatch: device={actual.device}, "
            f"dtype={actual.dtype}, shape={tuple(actual.shape)}, expected={shape}"
        )
    actual_values = actual.detach().cpu().to(torch.float64).contiguous().reshape(-1).tolist()
    if len(actual_values) != len(expected):
        raise RuntimeError(
            f"{label} output has {len(actual_values)} values, "
            f"expected {len(expected)}"
        )
    if not all(math.isfinite(value) for value in actual_values):
        raise RuntimeError(f"{label} output contains nonfinite values")
    max_error = max(abs(got - want)
                    for got, want in zip(actual_values, expected))
    if max_error > tolerance:
        raise RuntimeError(
            f"{label} max FP32 error {max_error:.8g} exceeds {tolerance:.8g}"
        )
    return max_error


def verify_fp8_bytes(actual, expected_codes, shape, format_name, label):
    if (not actual.is_cuda or actual.dtype != FORMATS[format_name]["dtype"]
            or tuple(actual.shape) != shape):
        raise RuntimeError(
            f"{label} output contract mismatch: device={actual.device}, "
            f"dtype={actual.dtype}, shape={tuple(actual.shape)}, expected={shape}"
        )
    actual_codes = actual.detach().contiguous().view(torch.uint8).cpu().reshape(-1).tolist()
    if len(actual_codes) != len(expected_codes):
        raise RuntimeError(
            f"{label} output has {len(actual_codes)} bytes, "
            f"expected {len(expected_codes)}"
        )
    mismatch = next((index for index, (got, want) in enumerate(
        zip(actual_codes, expected_codes)
    ) if got != want), None)
    if mismatch is not None:
        raise RuntimeError(
            f"{label} {format_name} byte {mismatch} is 0x{actual_codes[mismatch]:02x}, "
            f"expected 0x{expected_codes[mismatch]:02x}"
        )


def run_projection(input_device, input_values, weight_values, rows, columns,
                   reduction, input_format, weight_format, scale_a_value,
                   scale_b_value, device, label):
    _, input_quantized = quantize_fp8(input_values, input_format)
    weight_codes, weight_quantized = quantize_fp8(weight_values, weight_format)
    if (not input_device.is_cuda
            or input_device.dtype != FORMATS[input_format]["dtype"]
            or tuple(input_device.shape) != (rows, reduction)):
        raise RuntimeError(f"{label} input does not match its FP8 projection layout")
    weight_device = device_fp8(weight_codes, (columns, reduction),
                               weight_format, device)
    scale_a = make_scale(scale_a_value, device)
    scale_b = make_scale(scale_b_value, device)
    result = torch._scaled_mm(input_device, weight_device.t(),
                              scale_a=scale_a, scale_b=scale_b,
                              out_dtype=torch.float32)
    if not result.is_cuda or result.dtype != torch.float32:
        raise RuntimeError(f"{label} did not return a CUDA FP32 matrix")

    expected = cpu_linear(input_quantized, weight_quantized, rows, columns,
                          reduction, scale_a_value, scale_b_value)
    max_error = verify_fp32_output(
        result, expected, (rows, columns), label
    )
    print(f"PASS {label}: {rows}x{columns} FP32 output, max error {max_error:.8g}")
    return result, expected


def run_case(case_name, device):
    if case_name == "e4m3":
        input_format, weight_format = "e4m3", "e4m3"
    elif case_name == "e5m2":
        input_format, weight_format = "e5m2", "e4m3"
    else:
        input_format, weight_format = "e4m3", "e5m2"

    input_shape = (BATCH * SEQUENCE, EMBED)
    input_values = generated_values(math.prod(input_shape), 0.2, 0.16)
    input_codes, input_quantized = quantize_fp8(input_values, input_format)
    input_device = device_fp8(input_codes, input_shape, input_format, device)

    projection_specs = (
        (QUERY_HEADS * HEAD_DIM, 0.3, 0.14, 0.5, 2.0),
        (KV_HEADS * HEAD_DIM, 0.7, 0.12, 0.25, 2.0),
        (KV_HEADS * HEAD_DIM, 1.1, 0.11, 0.5, 1.5),
    )
    projected = []
    projected_reference = []
    for index, (columns, phase, amplitude, scale_a, scale_b) in enumerate(
        projection_specs
    ):
        weights = generated_values(columns * EMBED, phase, amplitude)
        result, expected = run_projection(
            input_device, input_values, weights, BATCH * SEQUENCE, columns,
            EMBED, input_format, weight_format, scale_a, scale_b, device,
            f"QKV projection {index}",
        )
        projected.append(result)
        projected_reference.append(expected)

    q_projection, k_projection, v_projection = projected
    q_reference, k_reference, v_reference = projected_reference
    query_token_codes, query_token_values = quantize_fp8(q_reference, input_format)
    key_token_codes, key_token_values = quantize_fp8(k_reference, input_format)
    value_token_codes, value_token_values = quantize_fp8(v_reference, input_format)
    query_shape = (BATCH, QUERY_HEADS, SEQUENCE, HEAD_DIM)
    key_value_shape = (BATCH, KV_HEADS, SEQUENCE, HEAD_DIM)
    query_values = token_major_to_bhsd(query_token_values, QUERY_HEADS)
    key_values = token_major_to_bhsd(key_token_values, KV_HEADS)
    value_values = token_major_to_bhsd(value_token_values, KV_HEADS)
    query_codes = token_major_to_bhsd(query_token_codes, QUERY_HEADS)
    key_codes = token_major_to_bhsd(key_token_codes, KV_HEADS)
    value_codes = token_major_to_bhsd(value_token_codes, KV_HEADS)

    query = q_projection.reshape(BATCH, SEQUENCE, QUERY_HEADS, HEAD_DIM)
    query = query.permute(0, 2, 1, 3).contiguous().to(FORMATS[input_format]["dtype"])
    key = k_projection.reshape(BATCH, SEQUENCE, KV_HEADS, HEAD_DIM)
    key = key.permute(0, 2, 1, 3).contiguous().to(FORMATS[input_format]["dtype"])
    value = v_projection.reshape(BATCH, SEQUENCE, KV_HEADS, HEAD_DIM)
    value = value.permute(0, 2, 1, 3).contiguous().to(FORMATS[input_format]["dtype"])
    verify_fp8_bytes(query, query_codes, query_shape, input_format, "query projection")
    verify_fp8_bytes(key, key_codes, key_value_shape, input_format, "key projection")
    verify_fp8_bytes(value, value_codes, key_value_shape, input_format, "value projection")

    attention = scaled_dot_product_attention(
        query, key, value, is_causal=True, dropout_p=0.0, enable_gqa=True
    )
    torch.cuda.synchronize(device)
    if attention.dtype != FORMATS[input_format]["dtype"]:
        raise RuntimeError("Native PyTorch SDPA changed the FP8 attention dtype")

    attention_codes, attention_values = quantize_fp8(
        cpu_attention(query_values, key_values, value_values), input_format
    )
    attention_shape = query_shape
    verify_fp8_bytes(attention, attention_codes, attention_shape,
                     input_format, "causal GQA attention")
    attended_token_major = bhsd_to_token_major(attention_values)
    attention_for_projection = attention.permute(0, 2, 1, 3).contiguous()
    output_weights = generated_values(EMBED * EMBED, 1.7, 0.10)
    output, expected_projection = run_projection(
        attention_for_projection.reshape(BATCH * SEQUENCE, EMBED),
        attended_token_major, output_weights, BATCH * SEQUENCE, EMBED, EMBED,
        input_format,
        weight_format, 0.5, 1.25, device, "output projection",
    )
    residual = input_device.to(dtype=torch.float32)
    actual = output + residual
    expected = [projection + source for projection, source
                in zip(expected_projection, input_quantized)]
    max_error = verify_fp32_output(
        actual, expected, input_shape, f"{case_name} residual output",
        tolerance=8.0e-4,
    )

    print(
        f"PASS PyTorch FP8 attention block {case_name}: "
        f"three scaled QKV projections, default causal GQA SDPA, "
        f"scaled output projection and residual; max FP32 error {max_error:.8g}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("e4m3", "e5m2", "mixed"),
                        action="append", help="select formats to test")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch reports no CUDA device")
    torch.cuda.init()
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    print(f"INFO PyTorch {torch.__version__}, {properties.name}, "
          f"compute capability {properties.major}.{properties.minor}")
    print("INFO using torch._scaled_mm and the unforced default PyTorch SDPA dispatcher")
    for case_name in args.case or ("e4m3", "e5m2", "mixed"):
        run_case(case_name, device)


if __name__ == "__main__":
    main()
