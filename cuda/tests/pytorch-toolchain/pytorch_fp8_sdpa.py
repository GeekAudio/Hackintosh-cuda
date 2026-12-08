"""Call cuDNN Backend FP8 SDPA with PyTorch-owned CUDA storage and stream.

This is an explicit ctypes call into cuDNN; it does not test PyTorch's automatic
SDPA backend selection. The numeric ABI enums below match the public cuDNN 9.25+
headers, where the FP8 SDPA scale/descale and amax attributes were introduced.
"""

import argparse
import ctypes as ct
import itertools
import math
from pathlib import Path
from typing import NamedTuple

import torch


# Public cudnn_graph.h enum values (cuDNN 9.25+).
BACKEND = {"handle": 0, "data_type": 1, "int64": 3, "float": 4, "void_ptr": 6,
           "descriptor": 15, "tensor": 17, "engine": 2, "engine_config": 3,
           "execution_plan": 5, "operation_graph": 15, "variant_pack": 16, "sdpa_fwd": 41}
ATTR = {"plan_handle": 400, "plan_engine_config": 401, "plan_workspace_size": 402,
        "engine_config_engine": 300, "engine_operation_graph": 1300,
        "engine_global_index": 1301, "graph_handle": 800, "graph_ops": 801,
        "tensor_alignment": 900, "tensor_data_type": 901, "tensor_dimensions": 902,
        "tensor_strides": 903, "tensor_uid": 906, "pack_uids": 1000,
        "pack_pointers": 1001, "pack_workspace": 1003, "sdpa_q": 2800,
        "sdpa_k": 2801, "sdpa_v": 2802, "sdpa_o": 2803,
        "sdpa_attention_scale": 2805, "sdpa_descale_q": 2822,
        "sdpa_descale_k": 2823, "sdpa_descale_v": 2824, "sdpa_descale_s": 2825,
        "sdpa_scale_s": 2826, "sdpa_scale_o": 2827, "sdpa_amax_s": 2828,
        "sdpa_amax_o": 2829}

DATA_FLOAT = 0
DATA_FP8_E4M3 = 12

class Shape(NamedTuple):
    batch: int
    query_heads: int
    kv_heads: int
    query_tokens: int
    kv_tokens: int
    depth: int


SMALL_SHAPE = Shape(1, 2, 1, 2, 3, 16)
MODEL_SHAPE = Shape(1, 32, 8, 1, 63, 128)

ATTENTION_SCALE = 0.125
DESCALE_Q = 0.75
DESCALE_K = 0.5
DESCALE_V = 0.625
DESCALE_S = 0.0625
SCALE_S = 11.0
SCALE_O = 1.5

UID_Q, UID_K, UID_V, UID_O = 100, 101, 102, 103
UID_ATTENTION_SCALE = 108
UID_DESCALE_Q, UID_DESCALE_K, UID_DESCALE_V = 109, 110, 111
UID_DESCALE_S, UID_SCALE_S, UID_SCALE_O = 112, 113, 114
UID_AMAX_S, UID_AMAX_O = 115, 116


def bind(library, name, argument_types, result_type=ct.c_int):
    function = getattr(library, name)
    function.argtypes = argument_types
    function.restype = result_type
    return function


class Cudnn:
    def __init__(self, path):
        self.library = ct.CDLL(str(path.resolve()))
        pointer = ct.c_void_p
        integer = ct.c_int
        count = ct.c_int64
        self.get_error = bind(self.library, "cudnnGetErrorString", [integer], ct.c_char_p)
        self.get_version = bind(self.library, "cudnnGetVersion", [], ct.c_size_t)
        self.create = bind(self.library, "cudnnCreate", [ct.POINTER(pointer)])
        self.destroy = bind(self.library, "cudnnDestroy", [pointer])
        self.set_stream = bind(self.library, "cudnnSetStream", [pointer, pointer])
        self.get_stream = bind(self.library, "cudnnGetStream", [pointer, ct.POINTER(pointer)])
        self.create_descriptor = bind(
            self.library, "cudnnBackendCreateDescriptor", [integer, ct.POINTER(pointer)]
        )
        self.destroy_descriptor = bind(self.library, "cudnnBackendDestroyDescriptor", [pointer])
        self.set_attribute = bind(
            self.library,
            "cudnnBackendSetAttribute",
            [pointer, integer, integer, count, pointer],
        )
        self.get_attribute = bind(
            self.library,
            "cudnnBackendGetAttribute",
            [pointer, integer, integer, count, ct.POINTER(count), pointer],
        )
        self.finalize = bind(self.library, "cudnnBackendFinalize", [pointer])
        self.execute = bind(self.library, "cudnnBackendExecute", [pointer, pointer, pointer])
        self.handle = pointer()
        self.descriptors = []

    def check(self, status, action):
        if status != 0:
            detail = self.get_error(status)
            detail = detail.decode("utf-8", "replace") if detail else "no error string"
            raise RuntimeError(f"{action}: cuDNN status {status}: {detail}")

    def create_handle(self):
        self.check(self.create(ct.byref(self.handle)), "cudnnCreate")

    def descriptor(self, kind):
        descriptor = ct.c_void_p()
        self.check(self.create_descriptor(kind, ct.byref(descriptor)), "create backend descriptor")
        self.descriptors.append(descriptor)
        return descriptor

    def set(self, descriptor, attr, attr_type, count, value):
        self.check(
            self.set_attribute(descriptor, attr, attr_type, count, ct.cast(value, ct.c_void_p)),
            f"set backend attribute {attr}",
        )

    def finalize_descriptor(self, descriptor, action):
        self.check(self.finalize(descriptor), action)

    def close_descriptors(self):
        for descriptor in reversed(self.descriptors):
            if descriptor.value:
                self.destroy_descriptor(descriptor)
                descriptor.value = None
        self.descriptors.clear()

    def close(self):
        self.close_descriptors()
        if self.handle.value:
            self.destroy(self.handle)
            self.handle.value = None


def set_scalar(api, descriptor, attr, attr_type, value, ctype):
    scalar = ctype(value)
    api.set(descriptor, attr, attr_type, 1, ct.byref(scalar))


def set_descriptor(api, descriptor, attr, value):
    api.set(descriptor, attr, BACKEND["descriptor"], 1, ct.byref(value))


def make_tensor_descriptor(api, tensor, uid, data_type):
    descriptor = api.descriptor(BACKEND["tensor"])
    shape = tuple(int(size) for size in tensor.shape)
    strides = tuple(int(stride) for stride in tensor.stride())
    dimensions = (ct.c_int64 * len(shape))(*shape)
    tensor_strides = (ct.c_int64 * len(strides))(*strides)
    address = tensor.data_ptr()
    item_size = tensor.element_size()
    if address % item_size:
        raise RuntimeError(f"PyTorch allocation for UID {uid} is not element-aligned")
    alignment = next(
        candidate for candidate in (16, 8, 4, 2, 1)
        if address % candidate == 0 and candidate % item_size == 0
    )
    set_scalar(api, descriptor, ATTR["tensor_data_type"], BACKEND["data_type"],
               data_type, ct.c_int)
    api.set(descriptor, ATTR["tensor_dimensions"], BACKEND["int64"], len(shape), dimensions)
    api.set(descriptor, ATTR["tensor_strides"], BACKEND["int64"], len(strides), tensor_strides)
    set_scalar(api, descriptor, ATTR["tensor_uid"], BACKEND["int64"], uid, ct.c_int64)
    set_scalar(api, descriptor, ATTR["tensor_alignment"], BACKEND["int64"], alignment,
               ct.c_int64)
    api.finalize_descriptor(descriptor, f"finalize tensor UID {uid}")
    return descriptor


def fp8_decode(code):
    negative = bool(code & 0x80)
    exponent = (code >> 3) & 0x0F
    mantissa = code & 0x07
    if exponent == 0x0F and mantissa == 0x07:
        return math.nan
    value = math.ldexp(float(mantissa), -9) if exponent == 0 else math.ldexp(
        1.0 + float(mantissa) / 8.0, exponent - 7
    )
    return -value if negative else value


def fp8_encode_rne_satfinite(value):
    """Encode E4M3FN using nearest-even rounding and saturation at 448."""
    if math.isnan(value):
        return 0x7F
    sign = 0x80 if math.copysign(1.0, value) < 0 else 0
    magnitude = min(abs(value), 448.0)
    candidates = (code for code in range(0x7F) if code != 0x7F)
    best = min(candidates, key=lambda code: (abs(fp8_decode(code) - magnitude), code & 1))
    return sign | best


def pack_fp8(shape, value_fn):
    codes = [
        fp8_encode_rne_satfinite(value_fn(*index))
        for index in itertools.product(*(range(size) for size in shape))
    ]
    tensor = torch.tensor(codes, dtype=torch.uint8, device="cuda").reshape(shape)
    return tensor, codes


def inputs(shape):
    q_shape = (shape.batch, shape.query_heads, shape.query_tokens, shape.depth)
    kv_shape = (shape.batch, shape.kv_heads, shape.kv_tokens, shape.depth)

    def q_value(batch, head, token, depth):
        return ((head % 7 - 3) * 0.03125
                + ((depth % 5) - 2) * 0.0625
                + token * 0.046875)

    def k_value(batch, head, token, depth):
        return ((token - 1) * 0.125
                + ((head % 5) - 2) * 0.03125
                + ((depth % 7) - 3) * 0.03125
                + (depth % 2) * 0.015625)

    def v_value(batch, head, token, depth):
        return ((token + 1) * ((depth % 3) - 1) * 0.125
                + ((head % 4) - 1.5) * 0.0625
                + ((depth % 4) - 1.5) * 0.0625)

    q, q_codes = pack_fp8(q_shape, q_value)
    k, k_codes = pack_fp8(kv_shape, k_value)
    v, v_codes = pack_fp8(kv_shape, v_value)
    o = torch.empty(q_shape, dtype=torch.uint8, device="cuda")

    def scalar(value):
        return torch.tensor([[[[value]]]], dtype=torch.float32, device="cuda")

    scale_tensors = {
        UID_ATTENTION_SCALE: scalar(ATTENTION_SCALE),
        UID_DESCALE_Q: scalar(DESCALE_Q),
        UID_DESCALE_K: scalar(DESCALE_K),
        UID_DESCALE_V: scalar(DESCALE_V),
        UID_DESCALE_S: scalar(DESCALE_S),
        UID_SCALE_S: scalar(SCALE_S),
        UID_SCALE_O: scalar(SCALE_O),
        UID_AMAX_S: scalar(-77.0),
        UID_AMAX_O: scalar(-77.0),
    }
    return q, k, v, o, q_codes, k_codes, v_codes, scale_tensors


def index4(shape, batch, head, token, depth):
    return ((batch * shape[1] + head) * shape[2] + token) * shape[3] + depth


def cpu_reference(shape, q_codes, k_codes, v_codes):
    q_shape = (shape.batch, shape.query_heads, shape.query_tokens, shape.depth)
    kv_shape = (shape.batch, shape.kv_heads, shape.kv_tokens, shape.depth)
    output_codes = [0] * math.prod(q_shape)
    amax_s = 0.0
    amax_o = 0.0
    saw_probability_rounding = False

    for batch in range(shape.batch):
        for head in range(shape.query_heads):
            kv_head = head // (shape.query_heads // shape.kv_heads)
            for query_token in range(shape.query_tokens):
                scores = []
                for kv_token in range(shape.kv_tokens):
                    dot = 0.0
                    for depth in range(shape.depth):
                        qi = index4(q_shape, batch, head, query_token, depth)
                        ki = index4(kv_shape, batch, kv_head, kv_token, depth)
                        dot += fp8_decode(q_codes[qi]) * fp8_decode(k_codes[ki])
                    score = dot * ATTENTION_SCALE
                    score *= DESCALE_Q
                    score *= DESCALE_K
                    scores.append(score)

                peak = max(scores)
                exp_scores = [math.exp(score - peak) for score in scores]
                total = sum(exp_scores)
                probabilities = [score / total for score in exp_scores]
                amax_s = max(amax_s, *(abs(value) for value in probabilities))
                encoded_probabilities = [
                    fp8_encode_rne_satfinite(probability * SCALE_S)
                    for probability in probabilities
                ]
                for probability, encoded in zip(probabilities, encoded_probabilities):
                    stored = fp8_decode(encoded) * DESCALE_S
                    if abs(stored - probability) > 1.0e-7:
                        saw_probability_rounding = True

                for depth in range(shape.depth):
                    value = 0.0
                    for kv_token, encoded_probability in enumerate(encoded_probabilities):
                        vi = index4(kv_shape, batch, kv_head, kv_token, depth)
                        probability = fp8_decode(encoded_probability)
                        value += probability * fp8_decode(v_codes[vi])
                    value *= DESCALE_S
                    value *= DESCALE_V
                    amax_o = max(amax_o, abs(value))
                    output = value * SCALE_O
                    oi = index4(q_shape, batch, head, query_token, depth)
                    output_codes[oi] = fp8_encode_rne_satfinite(output)

    if not saw_probability_rounding:
        raise RuntimeError("CPU reference failed to exercise FP8 probability quantization")
    return output_codes, amax_s, amax_o


def run_case(api, stream, device, properties, shape, case_name):
    q, k, v, o, q_codes, k_codes, v_codes, scale_tensors = inputs(shape)
    stream.synchronize()

    tensors = [
        (UID_Q, q, DATA_FP8_E4M3),
        (UID_K, k, DATA_FP8_E4M3),
        (UID_V, v, DATA_FP8_E4M3),
        (UID_O, o, DATA_FP8_E4M3),
    ]
    tensors.extend((uid, tensor, DATA_FLOAT) for uid, tensor in scale_tensors.items())
    descriptors = {}
    try:
        for uid, tensor, data_type in tensors:
            descriptors[uid] = make_tensor_descriptor(api, tensor, uid, data_type)

        operation = api.descriptor(BACKEND["sdpa_fwd"])
        for attr, uid in (
            (ATTR["sdpa_q"], UID_Q),
            (ATTR["sdpa_k"], UID_K),
            (ATTR["sdpa_v"], UID_V),
            (ATTR["sdpa_o"], UID_O),
            (ATTR["sdpa_attention_scale"], UID_ATTENTION_SCALE),
            (ATTR["sdpa_descale_q"], UID_DESCALE_Q),
            (ATTR["sdpa_descale_k"], UID_DESCALE_K),
            (ATTR["sdpa_descale_v"], UID_DESCALE_V),
            (ATTR["sdpa_descale_s"], UID_DESCALE_S),
            (ATTR["sdpa_scale_s"], UID_SCALE_S),
            (ATTR["sdpa_scale_o"], UID_SCALE_O),
            (ATTR["sdpa_amax_s"], UID_AMAX_S),
            (ATTR["sdpa_amax_o"], UID_AMAX_O),
        ):
            set_descriptor(api, operation, attr, descriptors[uid])
        api.finalize_descriptor(operation, "finalize FP8 SDPA operation")

        graph = api.descriptor(BACKEND["operation_graph"])
        set_descriptor(api, graph, ATTR["graph_ops"], operation)
        api.set(graph, ATTR["graph_handle"], BACKEND["handle"], 1, ct.byref(api.handle))
        api.finalize_descriptor(graph, "finalize FP8 SDPA graph")

        engine = api.descriptor(BACKEND["engine"])
        set_descriptor(api, engine, ATTR["engine_operation_graph"], graph)
        set_scalar(api, engine, ATTR["engine_global_index"], BACKEND["int64"], 0, ct.c_int64)
        api.finalize_descriptor(engine, "finalize FP8 SDPA engine index 0")

        engine_config = api.descriptor(BACKEND["engine_config"])
        set_descriptor(api, engine_config, ATTR["engine_config_engine"], engine)
        api.finalize_descriptor(engine_config, "finalize FP8 SDPA engine config")

        plan = api.descriptor(BACKEND["execution_plan"])
        set_descriptor(api, plan, ATTR["plan_engine_config"], engine_config)
        api.set(plan, ATTR["plan_handle"], BACKEND["handle"], 1, ct.byref(api.handle))
        api.finalize_descriptor(plan, "finalize FP8 SDPA execution plan")

        workspace_size = ct.c_int64()
        returned = ct.c_int64()
        api.check(
            api.get_attribute(plan, ATTR["plan_workspace_size"], BACKEND["int64"], 1,
                              ct.byref(returned), ct.byref(workspace_size)),
            "get FP8 SDPA workspace size",
        )
        if returned.value != 1 or workspace_size.value < 0:
            raise RuntimeError(f"Unexpected FP8 SDPA workspace size {workspace_size.value}")
        workspace = torch.empty((max(1, workspace_size.value),), dtype=torch.uint8,
                                device=f"cuda:{device}")

        pack = api.descriptor(BACKEND["variant_pack"])
        ordered_tensors = [
            (UID_Q, q), (UID_K, k), (UID_V, v), (UID_O, o),
            *[(uid, tensor) for uid, tensor in scale_tensors.items()],
        ]
        uid_array = (ct.c_int64 * len(ordered_tensors))(*(uid for uid, _ in ordered_tensors))
        pointer_array = (ct.c_void_p * len(ordered_tensors))(
            *(ct.c_void_p(tensor.data_ptr()) for _, tensor in ordered_tensors)
        )
        api.set(pack, ATTR["pack_uids"], BACKEND["int64"], len(ordered_tensors), uid_array)
        api.set(pack, ATTR["pack_pointers"], BACKEND["void_ptr"], len(ordered_tensors),
                pointer_array)
        workspace_pointer = ct.c_void_p(workspace.data_ptr())
        api.set(pack, ATTR["pack_workspace"], BACKEND["void_ptr"], 1,
                ct.byref(workspace_pointer))
        api.finalize_descriptor(pack, "finalize FP8 SDPA variant pack")

        api.check(api.execute(api.handle, plan, pack), "execute cuDNN FP8 SDPA")
        api.check(stream.synchronize() or 0, "synchronize cuDNN on PyTorch stream")

        expected, expected_amax_s, expected_amax_o = cpu_reference(
            shape, q_codes, k_codes, v_codes
        )
        actual = o.cpu().reshape(-1).tolist()
        if actual != expected:
            mismatch = next(i for i, (got, want) in enumerate(zip(actual, expected)) if got != want)
            raise RuntimeError(
                f"FP8 output byte mismatch at flat index {mismatch}: "
                f"got 0x{actual[mismatch]:02x}, expected 0x{expected[mismatch]:02x}"
            )
        actual_amax_s = float(scale_tensors[UID_AMAX_S].item())
        actual_amax_o = float(scale_tensors[UID_AMAX_O].item())
        for name, got, want in (
            ("amaxS", actual_amax_s, expected_amax_s),
            ("amaxO", actual_amax_o, expected_amax_o),
        ):
            tolerance = 3.0e-5 + abs(want) * 3.0e-5
            if not math.isfinite(got) or abs(got - want) > tolerance:
                raise RuntimeError(f"{name} mismatch: got {got:.9g}, expected {want:.9g}")

        print(
            f"PASS explicit cuDNN Backend FP8 E4M3 SDPA ({case_name}) on "
            f"PyTorch CUDA tensors ({properties.name}; cuDNN {api.get_version()})"
        )
        print(
            f"PASS dense GQA B={shape.batch}, Hq={shape.query_heads}, Hkv={shape.kv_heads}, "
            f"Sq={shape.query_tokens}, Skv={shape.kv_tokens}, D={shape.depth}; "
            f"{len(actual)} output bytes match encoded-probability CPU reference"
        )
        print(
            f"PASS distinct Q/K/V/S/O scales; amaxS={actual_amax_s:.8g}, "
            f"amaxO={actual_amax_o:.8g}; cuDNN uses PyTorch current stream"
        )
    finally:
        api.close_descriptors()


def run(cudnn_path, case):
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch reports no CUDA device")
    torch.cuda.init()
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    stream = torch.cuda.Stream(device=device)
    api = Cudnn(cudnn_path)
    api.create_handle()
    try:
        with torch.cuda.stream(stream):
            torch_stream = torch.cuda.current_stream(device)
            if torch_stream.cuda_stream != stream.cuda_stream:
                raise RuntimeError("PyTorch did not select the requested CUDA stream")
            api.check(api.set_stream(api.handle, ct.c_void_p(torch_stream.cuda_stream)),
                      "bind PyTorch stream")
            bound_stream = ct.c_void_p()
            api.check(api.get_stream(api.handle, ct.byref(bound_stream)), "read cuDNN stream")
            if bound_stream.value != torch_stream.cuda_stream:
                raise RuntimeError("cuDNN handle is not bound to PyTorch's current CUDA stream")

            cases = {
                "small": (SMALL_SHAPE,),
                "model": (MODEL_SHAPE,),
                "both": (SMALL_SHAPE, MODEL_SHAPE),
            }[case]
            for shape in cases:
                label = "model-shaped decode" if shape == MODEL_SHAPE else "small reference"
                run_case(api, stream, device, properties, shape, label)
        print("INFO direct ctypes Backend call; PyTorch automatic SDPA dispatch is not tested")
    finally:
        api.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cudnn", type=Path, help="explicit path to the cuDNN provider dylib")
    parser.add_argument("--case", choices=("small", "model", "both"), default="both")
    args = parser.parse_args()
    run(args.cudnn, args.case)


if __name__ == "__main__":
    main()
