"""Reusable single-token CUDA graph for the SDK's FP16 Qwen3 GQA path."""
import ctypes as ct
import os
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from pytorch_graph_upload import UploadedGraph, check


MAX_KEYS = 4096  # NVK_CUDNN_SDPA_COMPOSITE_MAX_KEYS


class _Slots(DynamicCache):
    """Only used inside the captured forward. Every update is a single token."""

    def __init__(self, config, capacity):
        super().__init__()
        self.data = torch.zeros(
            (2, config.num_hidden_layers, 1, config.num_key_value_heads, capacity, config.head_dim),
            device="cuda:0", dtype=torch.float16)
        self.key_cache = list(self.data[0].unbind())
        self.value_cache = list(self.data[1].unbind())

    def update(self, key_states, value_states, layer_idx, cache_kwargs):
        position = cache_kwargs["cache_position"]
        k, v = self[layer_idx]
        k.index_copy_(2, position, key_states)
        v.index_copy_(2, position, value_states)
        return k, v

    def seed(self, past, length):
        if len(past) != len(self) or past.get_seq_length() != length:
            raise RuntimeError("unexpected prefill cache")
        # Padding values must be finite even at zero attention probability.
        self.data.zero_()
        for (dst_k, dst_v), (k, v) in zip(self, past):
            dst_k[:, :, :length].copy_(k)
            dst_v[:, :, :length].copy_(v)


class _Decode:
    def __init__(self, model, capacity, stream):
        self.model = model
        self.stream = stream
        self.capacity = capacity
        self.cache = _Slots(model.config, capacity)
        self.token = torch.zeros((1, 1), dtype=torch.long, device="cuda:0")
        self.slot = torch.zeros(1, dtype=torch.long, device="cuda:0")
        self.keys = torch.arange(capacity, device="cuda:0")
        self.graph = torch.cuda.CUDAGraph(keep_graph=True)
        self.executable = None
        self.replays = 0

    def _forward(self):
        # Recompute the additive mask on device from the current slot. A
        # padded column must never change the active softmax denominator.
        mask = torch.zeros((1, 1, 1, self.capacity), dtype=torch.float16, device="cuda:0")
        mask.masked_fill_(self.keys > self.slot, float("-inf"))
        return self.model(input_ids=self.token, position_ids=self.slot.view(1, 1),
                          past_key_values=self.cache, attention_mask={"full_attention": mask},
                          cache_position=self.slot, use_cache=True, logits_to_keep=1,
                          return_dict=True).logits

    def prepare(self):
        # Resolve modules and allocate cuDNN workspaces outside capture.
        self._forward()
        self.stream.synchronize()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.logits = self._forward()
        runtime = ct.CDLL(str(Path(os.environ["NVK_CUDA_SDK"]) / "bin/libcudart_nvk.dylib"))
        self.executable = UploadedGraph(runtime, self.graph, self.stream)
        self.stream.synchronize()

    def close(self):
        self.stream.synchronize()
        try:
            if self.executable:
                self.executable.close()
        finally:
            self.executable = None
            self.graph.reset()

    def generate(self, inputs, limit, pad, *, details=False):
        """Greedy batch-one generation. Leave EOS, logits processors and sampling to Transformers."""
        ids = inputs["input_ids"]
        if (ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1 or ids.dtype != torch.long
                or ids.device != self.token.device or limit < 1
                or ids.shape[1] + limit - 1 > self.capacity):
            raise ValueError("expected a single CUDA prompt and a positive limit within graph capacity")
        mask = inputs.get("attention_mask")
        if (set(inputs) - {"input_ids", "attention_mask"} or
                (mask is not None and (mask.device != ids.device or mask.shape != ids.shape
                                       or not torch.all(mask == 1).item()))):
            raise ValueError("decode graph requires an unpadded prompt")
        if (not self.executable or torch.cuda.current_stream() != self.stream or
                not torch.is_inference_mode_enabled() or self.model.training or
                "forward" in self.model.__dict__):
            raise RuntimeError("invalid decode graph lifetime, stream or model state")
        original = self.model.forward
        length = ids.shape[1]
        active = 0
        self.replays = 0

        @wraps(original)
        def dispatch(*args, **kwargs):
            nonlocal active
            if not active:
                result = original(*args, **kwargs)
                active = length
                self.cache.seed(result.past_key_values, length)
                return result
            token = kwargs["input_ids"]
            past = kwargs["past_key_values"]
            if (token.shape != self.token.shape or active >= self.capacity or
                    not isinstance(past, DynamicCache) or kwargs["cache_position"].numel() != 1):
                raise RuntimeError("unexpected decode step")
            self.token.copy_(token)
            # A fresh, unpadded greedy generation advances exactly one slot.
            self.slot.fill_(active)
            check(self.executable.launch(self.executable.handle, self.stream.cuda_stream),
                  "Qwen3 decode replay")
            active += 1
            self.replays += 1
            # Transformers sees only the live prefix, not the padded storage.
            past.key_cache = [x[:, :, :active] for x in self.cache.key_cache]
            past.value_cache = [x[:, :, :active] for x in self.cache.value_cache]
            past._seen_tokens = active
            return CausalLMOutputWithPast(logits=self.logits.clone(), past_key_values=past)

        self.model.forward = dispatch
        try:
            result = self.model.generate(**inputs, do_sample=False, use_cache=True,
                                         max_new_tokens=limit, pad_token_id=pad,
                                         return_dict_in_generate=details, output_logits=details,
                                         output_scores=details)
        finally:
            del self.model.forward
        sequences = result.sequences if details else result
        if self.replays != sequences.shape[1] - length - 1:
            raise RuntimeError("unexpected number of graph replays")
        if details and self.replays:
            # A later request may overwrite the same graph buffers.
            past = result.past_key_values
            past.key_cache = [x.clone() for x in past.key_cache]
            past.value_cache = [x.clone() for x in past.value_cache]
        return result


@contextmanager
def decode_graph(model, capacity):
    """Enter inside fused_qwen3, inference_mode and the cuDNN SDPA scope."""
    if not 1 <= capacity <= MAX_KEYS:
        raise ValueError(f"graph capacity must be in [1, {MAX_KEYS}]")
    if (not torch.is_inference_mode_enabled() or model.training or
            torch.cuda.current_device() != 0 or "forward" in model.__dict__):
        raise RuntimeError("expected an unmodified model in CUDA inference mode")
    stream = torch.cuda.Stream()
    parent = torch.cuda.current_stream()
    stream.wait_stream(parent)
    with torch.cuda.stream(stream):
        decoder = _Decode(model, (capacity + 7) // 8 * 8, stream)
        try:
            decoder.prepare()
            yield decoder
        finally:
            decoder.close()
