"""Opt-in Qwen3 FP16 inference kernels for the Intel macOS CUDA SDK."""
import ctypes as ct
import math
import os
from contextlib import contextmanager
from pathlib import Path
from types import MethodType

import torch


class _Params(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in
                ("x", "scale", "y", "key", "key_scale", "key_out", "cos", "sin")]
    _fields_ += [(name, ct.c_uint32) for name in
                 ("tokens", "seq", "width", "heads", "kv_heads")]
    _fields_ += [("epsilon", ct.c_float)]


class _DecodeParams(ct.Structure):
    _fields_ = [("norm", _Params), ("value", ct.c_uint64), ("value_out", ct.c_uint64),
                ("slot", ct.c_uint64), ("capacity", ct.c_uint32), ("reserved", ct.c_uint32)]


def _check(status, name):
    if status:
        raise RuntimeError(f"{name} failed with CUDA status {status}")


def _image():
    source = Path(__file__).resolve().parents[2]
    root = source / "cuda" if (source / "cuda/kernels").is_dir() else source
    return root / "kernels/inference/qwen3_norm.sm_86.cubin"


class Qwen3Kernels:
    """Keep the module loaded through the last use, including graph replay."""

    def __init__(self, sdk):
        if ct.sizeof(_Params) != 88 or ct.sizeof(_DecodeParams) != 120:
            raise RuntimeError("unexpected CUDA launch ABI")
        self.sdk = Path(sdk)
        self.module = ct.c_void_p()
        self.kernel = ct.c_void_p()
        self.decode_kernel = ct.c_void_p()
        self.fuse_cache = os.getenv("NVK_QWEN3_FUSED_KV", "1") != "0"
        self.norm_count = self.rotary_count = self.cache_count = 0

    def __enter__(self):
        if self.module:
            raise RuntimeError("module already loaded")
        if torch.cuda.current_device() != 0 or torch.cuda.get_device_capability() != (8, 6):
            raise RuntimeError("the packaged FP16 inference kernel requires cuda:0 sm_86")
        self.driver = ct.CDLL(str(self.sdk / "bin/libcuda_nvk.dylib"))
        ptr = ct.c_void_p
        self.driver.cuModuleLoad.argtypes = [ct.POINTER(ptr), ct.c_char_p]
        self.driver.cuModuleGetFunction.argtypes = [ct.POINTER(ptr), ptr, ct.c_char_p]
        self.driver.cuModuleUnload.argtypes = [ptr]
        self.launch = self.driver.cuLaunchKernel
        self.launch.argtypes = [ptr] + [ct.c_uint] * 7 + [ptr, ct.POINTER(ptr), ct.POINTER(ptr)]
        _check(self.driver.cuModuleLoad(ct.byref(self.module), os.fsencode(_image())), "cuModuleLoad")
        try:
            _check(self.driver.cuModuleGetFunction(ct.byref(self.kernel), self.module,
                                                  b"nvk_qwen3_norm_v1"), "cuModuleGetFunction")
            _check(self.driver.cuModuleGetFunction(ct.byref(self.decode_kernel), self.module,
                                                  b"nvk_qwen3_decode_kv_v1"), "cuModuleGetFunction")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        try:
            torch.cuda.synchronize(0)
        finally:
            _check(self.driver.cuModuleUnload(self.module), "cuModuleUnload")
            self.module = ct.c_void_p()
            self.kernel = ct.c_void_p()
            self.decode_kernel = ct.c_void_p()

    @staticmethod
    def _validate(tensors, eps):
        if not torch.is_inference_mode_enabled() or torch.cuda.current_device() != 0:
            raise ValueError("requires inference_mode on cuda:0")
        if not (0 < eps < 1 and math.isfinite(eps)):
            raise ValueError("invalid normalization epsilon")
        for x in tensors:
            if (x.device.type != "cuda" or x.device.index != 0 or x.dtype != torch.float16
                    or not x.is_contiguous() or not x.numel() or x.numel() > 0xffffffff):
                raise ValueError("expected contiguous nonempty CUDA FP16 storage on cuda:0")

    def _submit(self, p, decode=None):
        if not self.kernel:
            raise RuntimeError("inference module is not active")
        arg = p if decode is None else decode
        kernel = self.kernel if decode is None else self.decode_kernel
        args = (ct.c_void_p * 1)(ct.addressof(arg))
        blocks = min(65535, p.tokens * (p.heads + p.kv_heads))
        stream = torch.cuda.current_stream(0).cuda_stream
        _check(self.launch(kernel, blocks, 1, 1, 128, 1, 1, 0, stream, args, None),
               "cuLaunchKernel(Qwen3 normalization)")

    def norm(self, x, weight, eps):
        self._validate((x, weight), eps)
        if not x.ndim or x.shape[-1] not in (128, 1024) or weight.shape != (x.shape[-1],):
            raise ValueError("expected one scale per feature at width 128 or 1024")
        y = torch.empty_like(x)
        self._submit(_Params(x.data_ptr(), weight.data_ptr(), y.data_ptr(),
                             tokens=x.numel() // x.shape[-1], seq=1, width=x.shape[-1],
                             heads=1, epsilon=eps))
        self.norm_count += 1
        return y

    def qk(self, q, k, qw, kw, cos, sin, eps, *, cache=None):
        self._validate((q, k, qw, kw, cos, sin), eps)
        if (q.ndim != 4 or k.ndim != 4 or q.shape[:2] != k.shape[:2]
                or q.shape[-1] != 128 or k.shape[-1] != 128 or q.shape[2] % k.shape[2]
                or qw.shape != (128,) or kw.shape != (128,)
                or cos.shape != (*q.shape[:2], 128) or sin.shape != cos.shape):
            raise ValueError("incompatible Q/K, affine or rotary tensor shapes")
        batch, seq, heads, width = q.shape
        kv_heads = k.shape[2]
        out = q.new_empty((batch, heads, seq, width))
        if cache is None:
            key = k.new_empty((batch, kv_heads, seq, width))
        else:
            value, key, value_out, slot = cache
            self._validate((value, key, value_out), eps)
            if (batch != 1 or seq != 1 or value.shape != k.shape or key.ndim != 4
                    or key.shape != value_out.shape or key.shape[:2] != (1, kv_heads)
                    or key.shape[-1] != width or slot.shape != (1,)
                    or slot.device != q.device or slot.dtype != torch.long):
                raise ValueError("expected a single position and packed FP16 KV slots")
            # Read-only inputs can be views. Neither output may overlap any
            # input or the other output, including at a nonzero offset.
            for dst, others in ((key, (value_out,)), (value_out, ())):
                a = dst.data_ptr()
                for src in (q, k, value, qw, kw, cos, sin, slot, *others):
                    b = src.data_ptr()
                    if a < b + src.numel()*src.element_size() and b < a + dst.numel()*2:
                        raise ValueError("overlapping decode cache")
        params = _Params(q.data_ptr(), qw.data_ptr(), out.data_ptr(),
                         k.data_ptr(), kw.data_ptr(), key.data_ptr(), cos.data_ptr(),
                         sin.data_ptr(), batch * seq, seq, width, heads, kv_heads, eps)
        if cache is None:
            self._submit(params)
        else:
            self._submit(params, _DecodeParams(params, value.data_ptr(), value_out.data_ptr(),
                                               slot.data_ptr(), key.shape[2], 0))
            self.cache_count += 1
        self.rotary_count += 1
        return out, key


@contextmanager
def fused_qwen3(model, attention, sdk=None):
    """Adapt only this model for the duration of a single inference session."""
    import transformers
    from qwen3_decode_graph import _Slots
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
    if (transformers.__version__ != "4.53.3" or not isinstance(model, Qwen3ForCausalLM)
            or model.training or model.config.hidden_size != 1024 or model.config.head_dim != 128
            or model.config._attn_implementation != "nvk_qwen3_gqa"
            or not torch.is_inference_mode_enabled()):
        raise ValueError("expected Qwen3-0.6B with native GQA in evaluation and inference mode")

    def rms(layer, hidden_states):
        return kernels.norm(hidden_states, layer.weight, layer.variance_epsilon)

    def attend(layer, hidden_states, position_embeddings, attention_mask=None,
               past_key_value=None, cache_position=None, **kwargs):
        if layer.training or layer.sliding_window or kwargs.get("output_attentions"):
            raise ValueError("fused attention requires full inference without attention weights")
        batch, seq, _ = hidden_states.shape
        shape = (batch, seq, -1, 128)
        cos, sin = position_embeddings
        q = layer.q_proj(hidden_states).view(shape)
        k = layer.k_proj(hidden_states).view(shape)
        args = (q, k, layer.q_norm.weight, layer.k_norm.weight,
                cos, sin, layer.q_norm.variance_epsilon)
        if kernels.fuse_cache and isinstance(past_key_value, _Slots):
            value = layer.v_proj(hidden_states).view(shape)
            key, v = past_key_value[layer.layer_idx]
            q, k = kernels.qk(*args, cache=(value, key, v, cache_position))
        else:
            q, k = kernels.qk(*args)
            v = layer.v_proj(hidden_states).view(shape).transpose(1, 2)
            if past_key_value is not None:
                k, v = past_key_value.update(k, v, layer.layer_idx,
                                             dict(sin=sin, cos=cos, cache_position=cache_position))
        output, weights = attention(layer, q, k, v, attention_mask,
                                    scaling=layer.scaling, dropout=0.0, **kwargs)
        return layer.o_proj(output.reshape(batch, seq, -1)), weights

    replacements = [(model.model.norm, rms)]
    for block in model.model.layers:
        layer = block.self_attn
        if layer.q_norm.variance_epsilon != layer.k_norm.variance_epsilon:
            raise ValueError("Q and K normalization epsilons must agree")
        replacements.extend([(block.input_layernorm, rms),
                             (block.post_attention_layernorm, rms), (layer, attend)])
    if any("forward" in layer.__dict__ for layer, _ in replacements):
        raise ValueError("refusing to replace an existing instance forward override")
    with Qwen3Kernels(sdk or os.environ["NVK_CUDA_SDK"]) as kernels:
        patched = []
        try:
            for layer, function in replacements:
                layer.forward = MethodType(function, layer)
                patched.append(layer)
            yield kernels
        finally:
            for layer in reversed(patched):
                del layer.forward
