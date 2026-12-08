"""Exercise PyTorch's unforced scaled-dot-product-attention dispatcher."""

import argparse
import math

import torch
from torch.nn.functional import scaled_dot_product_attention


DTYPES = {
    "fp32": (torch.float32, False),
    "fp16": (torch.float16, False),
    "bf16": (torch.bfloat16, False),
}
for name, attribute in (("fp8-e4m3", "float8_e4m3fn"), ("fp8-e5m2", "float8_e5m2")):
    if hasattr(torch, attribute):
        DTYPES[name] = (getattr(torch, attribute), True)

CASES = (
    "noncausal", "causal", "nondefault-scale", "gqa-decode", "long-gqa-decode",
    "boolean-mask", "additive-mask", "fp32-additive-mask", "fp8-graph-replay",
)


def geometry(case):
    if case == "gqa-decode":
        return {"batch": 1, "query_heads": 4, "kv_heads": 2,
                "query_tokens": 1, "kv_tokens": 7, "depth": 16,
                "causal": False, "scale": None}
    if case == "long-gqa-decode":
        return {"batch": 1, "query_heads": 32, "kv_heads": 8,
                "query_tokens": 1, "kv_tokens": 1024, "depth": 128,
                "causal": False, "scale": None}
    if case == "fp8-graph-replay":
        return {"batch": 1, "query_heads": 4, "kv_heads": 2,
                "query_tokens": 1, "kv_tokens": 7, "depth": 16,
                "causal": False, "scale": None}
    return {"batch": 1, "query_heads": 2, "kv_heads": 2,
            "query_tokens": 3, "kv_tokens": 5, "depth": 8,
            "causal": case == "causal",
            "scale": 0.25 if case == "nondefault-scale" else None}


def make_values(count, phase, amplitude):
    return [
        amplitude * math.sin((index + 1) * 0.173 + phase)
        + amplitude * 0.37 * math.cos((index + 3) * 0.119 - phase)
        for index in range(count)
    ]


def make_mask(case, shape, dtype, device):
    if case == "boolean-mask":
        values = []
        for query_token in range(shape["query_tokens"]):
            for key_token in range(shape["kv_tokens"]):
                if query_token == 1:
                    values.append(False)
                else:
                    values.append((key_token + query_token) % 3 != 1)
        host_mask = torch.tensor(values, dtype=torch.bool).reshape(
            shape["batch"], 1, shape["query_tokens"], shape["kv_tokens"]
        )
        return host_mask.to(device=device), values, "boolean"

    if case not in ("additive-mask", "fp32-additive-mask"):
        return None, None, None

    mask_values = []
    finite_mask = case == "additive-mask" and dtype in (
        getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)
    )
    for query_token in range(shape["query_tokens"]):
        for key_token in range(shape["kv_tokens"]):
            if query_token == 1 and not finite_mask:
                value = -math.inf
            else:
                value = 0.16 * math.sin(query_token * 0.73 + key_token * 0.41)
                if not finite_mask and query_token != 1 and key_token % 3 == 1:
                    value = -math.inf
            mask_values.append(value)

    mask_dtype = torch.float32 if case == "fp32-additive-mask" else dtype
    host_mask = torch.tensor(mask_values, dtype=torch.float32).reshape(
        shape["batch"], 1, shape["query_tokens"], shape["kv_tokens"]
    ).to(dtype=mask_dtype)
    decoded_values = host_mask.to(dtype=torch.float64).reshape(-1).tolist()
    return host_mask.to(device=device), decoded_values, "additive"


def cpu_reference(shape, q, k, v, mask=None, mask_kind=None):
    batch = shape["batch"]
    query_heads = shape["query_heads"]
    kv_heads = shape["kv_heads"]
    query_tokens = shape["query_tokens"]
    kv_tokens = shape["kv_tokens"]
    depth = shape["depth"]
    causal = shape["causal"]
    head_ratio = query_heads // kv_heads
    attention_scale = shape["scale"]
    if attention_scale is None:
        attention_scale = 1.0 / math.sqrt(depth)
    output = []

    for batch_index in range(batch):
        for query_head in range(query_heads):
            kv_head = query_head // head_ratio
            for query_token in range(query_tokens):
                key_stop = min(kv_tokens, query_token + 1) if causal else kv_tokens
                scores = []
                value_tokens = []
                for key_token in range(key_stop):
                    mask_index = ((batch_index * query_tokens + query_token)
                                  * kv_tokens + key_token)
                    if mask_kind == "boolean" and not mask[mask_index]:
                        continue
                    dot = 0.0
                    for component in range(depth):
                        q_index = (((batch_index * query_heads + query_head)
                                    * query_tokens + query_token) * depth + component)
                        k_index = (((batch_index * kv_heads + kv_head)
                                    * kv_tokens + key_token) * depth + component)
                        dot += q[q_index] * k[k_index]
                    score = dot * attention_scale
                    if mask_kind == "additive":
                        additive = mask[mask_index]
                        if additive == -math.inf:
                            continue
                        score += additive
                    scores.append(score)
                    value_tokens.append(key_token)

                if not scores:
                    output.extend([0.0] * depth)
                    continue
                maximum = max(scores)
                weights = [math.exp(score - maximum) for score in scores]
                denominator = sum(weights)
                probabilities = [weight / denominator for weight in weights]
                for component in range(depth):
                    result = 0.0
                    for key_token, probability in zip(value_tokens, probabilities):
                        v_index = (((batch_index * kv_heads + kv_head)
                                    * kv_tokens + key_token) * depth + component)
                        result += probability * v[v_index]
                    output.append(result)
    return output


def make_tensor(values, shape, dtype, device):
    host = torch.tensor(values, dtype=torch.float32).reshape(shape).to(dtype=dtype)
    quantized_values = host.to(dtype=torch.float64).reshape(-1).tolist()
    return host.to(device=device), quantized_values


def selected_dispatch_operator(profiler):
    names = sorted({
        event.key
        for event in profiler.key_averages()
        if event.key.startswith("aten::_scaled_dot_product_")
    })
    return ", ".join(names) if names else "no backend-specific ATen operator recorded"


def failure_category(error):
    message = str(error).lower()
    unsupported_phrases = (
        "no available kernel",
        "no viable backend",
        "not implemented for",
        "not supported",
        "unsupported",
        "no kernel image",
    )
    return "unsupported" if any(phrase in message for phrase in unsupported_phrases) else "execution error"


def compare_output(actual, expected, dtype, dtype_name, case, operator):
    expected_shape = (1, geometry(case)["query_heads"],
                      geometry(case)["query_tokens"], geometry(case)["depth"])
    if not actual.is_cuda or tuple(actual.shape) != expected_shape or actual.dtype != dtype:
        print(f"FAIL PyTorch default SDPA {case} {dtype_name}: output contract "
              f"device={actual.device}, shape={tuple(actual.shape)}, dtype={actual.dtype}")
        return False

    actual_host = actual.detach().cpu().contiguous()
    _, fp8 = DTYPES[dtype_name]
    if fp8:
        expected_fp8 = torch.tensor(expected, dtype=torch.float32).to(dtype=dtype)
        expected_bytes = expected_fp8.contiguous().view(torch.uint8).tolist()
        actual_bytes = actual_host.view(torch.uint8).reshape(-1).tolist()
        if actual_bytes != expected_bytes:
            mismatch = next(
                index for index, (got, want) in enumerate(zip(actual_bytes, expected_bytes))
                if got != want
            )
            print(f"FAIL PyTorch default SDPA {case} {dtype_name}: output byte "
                  f"{mismatch} got 0x{actual_bytes[mismatch]:02x}, "
                  f"expected 0x{expected_bytes[mismatch]:02x}; "
                  f"dispatch={operator}; FP8 oracle rounds output once")
            return False
    else:
        actual_values = actual_host.to(dtype=torch.float64).reshape(-1).tolist()
        if len(actual_values) != len(expected):
            print(f"FAIL PyTorch default SDPA {case} {dtype_name}: output length "
                  f"{len(actual_values)} != {len(expected)}")
            return False
        if not all(math.isfinite(value) for value in actual_values):
            print(f"FAIL PyTorch default SDPA {case} {dtype_name}: nonfinite output")
            return False
        max_error = max(abs(got - want) for got, want in zip(actual_values, expected))
        tolerance = {"fp32": 2.0e-5, "fp16": 2.5e-3, "bf16": 1.5e-2}[dtype_name]
        if not math.isfinite(max_error) or max_error > tolerance:
            print(f"FAIL PyTorch default SDPA {case} {dtype_name}: max absolute error "
                  f"{max_error:.8g} exceeds {tolerance:.8g}; dispatch={operator}")
            return False

    output_count = actual.numel()
    print(f"PASS PyTorch default SDPA {case} {dtype_name}: {operator}; "
          f"shape={expected_shape}, {output_count} CUDA output values"
          + (", output bytes match CPU FP8 oracle" if fp8 else ""))
    return True


def attention_kwargs(shape, query_heads, kv_heads, mask=None):
    kwargs = {"is_causal": shape["causal"], "dropout_p": 0.0}
    if shape["scale"] is not None:
        kwargs["scale"] = shape["scale"]
    if query_heads != kv_heads:
        kwargs["enable_gqa"] = True
    if mask is not None:
        kwargs["attn_mask"] = mask
    return kwargs


def run_graph_replay(case, dtype_name, dtype, shape, device, query_shape, kv_shape,
                     q_values, k_values, v_values):
    query, q_reference = make_tensor(q_values, query_shape, dtype, device)
    key, k_reference = make_tensor(k_values, kv_shape, dtype, device)
    value, v_reference = make_tensor(v_values, kv_shape, dtype, device)
    query_sources = []
    key_sources = []
    value_sources = []
    expected_values = []
    for phase in (1, 2):
        phase_q = make_values(math.prod(query_shape), 0.1 + phase * 0.43, 0.35)
        phase_k = make_values(math.prod(kv_shape), 0.7 + phase * 0.37, 0.3)
        phase_v = make_values(math.prod(kv_shape), 1.1 + phase * 0.29, 0.45)
        source_q, phase_q_reference = make_tensor(phase_q, query_shape, dtype, device)
        source_k, phase_k_reference = make_tensor(phase_k, kv_shape, dtype, device)
        source_v, phase_v_reference = make_tensor(phase_v, kv_shape, dtype, device)
        query_sources.append(source_q)
        key_sources.append(source_k)
        value_sources.append(source_v)
        expected_values.append(cpu_reference(
            shape, phase_q_reference, phase_k_reference, phase_v_reference
        ))

    kwargs = attention_kwargs(shape, shape["query_heads"], shape["kv_heads"])
    producer = torch.cuda.Stream(device=device)
    consumer = torch.cuda.Stream(device=device)
    initial_stream = torch.cuda.current_stream(device)
    producer.wait_stream(initial_stream)
    consumer.wait_stream(initial_stream)
    try:
        with torch.cuda.stream(consumer):
            with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
                warmup = scaled_dot_product_attention(query, key, value, **kwargs)
            for _ in range(2):
                warmup = scaled_dot_product_attention(query, key, value, **kwargs)
        consumer.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=consumer):
            captured_output = scaled_dot_product_attention(query, key, value, **kwargs)
        operator = selected_dispatch_operator(profiler)

        for index in range(2):
            with torch.cuda.stream(producer):
                query.copy_(query_sources[index])
                key.copy_(key_sources[index])
                value.copy_(value_sources[index])
                ready = producer.record_event()
            with torch.cuda.stream(consumer):
                consumer.wait_event(ready)
                graph.replay()
            consumer.synchronize()
            if not compare_output(captured_output, expected_values[index], dtype,
                                  dtype_name, case, operator):
                return False
    except Exception as error:
        print(f"FAIL PyTorch default SDPA {case} {dtype_name} graph replay: "
              f"{failure_category(error)} ({type(error).__name__}): {error}")
        return False
    finally:
        producer.synchronize()
        consumer.synchronize()

    print(f"PASS PyTorch default SDPA {case} {dtype_name}: captured fixed-shape "
          "attention on a non-default stream and replayed twice after producer events")
    return True


def run_case(case, dtype_name, device):
    shape = geometry(case)
    batch = shape["batch"]
    query_heads = shape["query_heads"]
    kv_heads = shape["kv_heads"]
    query_tokens = shape["query_tokens"]
    kv_tokens = shape["kv_tokens"]
    depth = shape["depth"]
    dtype, _ = DTYPES[dtype_name]

    query_shape = (batch, query_heads, query_tokens, depth)
    kv_shape = (batch, kv_heads, kv_tokens, depth)
    q_values = make_values(math.prod(query_shape), 0.1, 0.35)
    k_values = make_values(math.prod(kv_shape), 0.7, 0.3)
    v_values = make_values(math.prod(kv_shape), 1.1, 0.45)
    if case == "fp8-graph-replay":
        return run_graph_replay(case, dtype_name, dtype, shape, device,
                                query_shape, kv_shape, q_values, k_values, v_values)

    query, q_reference = make_tensor(q_values, query_shape, dtype, device)
    key, k_reference = make_tensor(k_values, kv_shape, dtype, device)
    value, v_reference = make_tensor(v_values, kv_shape, dtype, device)
    if not all(item.is_cuda for item in (query, key, value)):
        raise RuntimeError("PyTorch created a non-CUDA attention input")

    mask, mask_reference, mask_kind = make_mask(case, shape, dtype, device)
    kwargs = attention_kwargs(shape, query_heads, kv_heads, mask)
    if mask is not None:
        print(f"INFO PyTorch default SDPA {case} {dtype_name}: "
              f"mask dtype={mask.dtype}, kind={mask_kind}")
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
            actual = scaled_dot_product_attention(query, key, value, **kwargs)
        torch.cuda.synchronize(device)
    except Exception as error:
        print(f"FAIL PyTorch default SDPA {case} {dtype_name}: "
              f"{failure_category(error)} ({type(error).__name__}): {error}")
        return False

    if case in ("boolean-mask", "additive-mask", "fp32-additive-mask"):
        fp8_input = DTYPES[dtype_name][1]
        if case != "additive-mask" or not fp8_input:
            fully_masked = actual.detach()[:, :, 1, :]
            if torch.count_nonzero(fully_masked.to(dtype=torch.float32)).item() != 0:
                print(f"FAIL PyTorch default SDPA {case} {dtype_name}: "
                      "fully masked query row did not produce exact zeros")
                return False

    expected = cpu_reference(shape, q_reference, k_reference, v_reference,
                             mask_reference, mask_kind)
    return compare_output(actual, expected, dtype, dtype_name, case,
                          selected_dispatch_operator(profiler))


def default_dtypes(case):
    if case == "fp8-graph-replay":
        return tuple(name for name in ("fp8-e4m3", "fp8-e5m2") if name in DTYPES)
    return tuple(DTYPES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append",
                        help="select cases; repeat the option to run several")
    parser.add_argument("--dtype", choices=tuple(DTYPES), action="append",
                        help="select dtypes; repeat the option to run several")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch reports no CUDA device")
    torch.cuda.init()
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    print(f"INFO PyTorch {torch.__version__}, CUDA device {properties.name}, "
          f"compute capability {properties.major}.{properties.minor}")
    print("INFO calling torch.nn.functional.scaled_dot_product_attention without "
          "selecting or forcing an SDPA backend")

    cases = args.case or CASES
    failed = False
    for case in cases:
        dtypes = args.dtype or default_dtypes(case)
        for dtype_name in dtypes:
            if not run_case(case, dtype_name, device):
                failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
