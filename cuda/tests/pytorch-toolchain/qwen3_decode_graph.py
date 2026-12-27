"""Reusable single-token CUDA graph for the SDK's FP16 Qwen3 GQA path."""
import ctypes as ct
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache
from transformers.generation.utils import GenerateDecoderOnlyOutput

from pytorch_graph_upload import UploadedGraph, check


MAX_KEYS = 4096  # NVK_CUDNN_SDPA_COMPOSITE_MAX_KEYS


def plain_greedy(config):
    """Reject settings that would change token selection or stopping."""
    # The client explicitly requests do_sample=False, use_cache=True and
    # max_new_tokens. Temperature, top-k and top-p only affect sampling.
    allowed = {"bos_token_id", "eos_token_id", "pad_token_id", "transformers_version",
               "do_sample", "temperature", "top_k", "top_p", "max_new_tokens", "use_cache"}
    return not (config.to_diff_dict().keys() - allowed)


class _Slots(DynamicCache):
    """Only used inside the captured forward. Every update is a single token."""

    def __init__(self, config, capacity):
        super().__init__()
        self.shape = (2, config.num_hidden_layers, 1, config.num_key_value_heads,
                      capacity, config.head_dim)
        self.data = None

    def update(self, key_states, value_states, layer_idx, cache_kwargs):
        position = cache_kwargs["cache_position"]
        k, v = self[layer_idx]
        # The one-token scatter writes a distinct cell for each head and
        # feature. It shares the gather/scatter image used for embedding.
        k.scatter_(2, position.expand_as(key_states), key_states)
        v.scatter_(2, position.expand_as(value_states), value_states)
        return k, v

    def seed(self, past, length):
        if len(past) != self.shape[1] or past.get_seq_length() != length:
            raise RuntimeError("unexpected prefill cache")
        # Padding values must be finite even at zero attention probability.
        if self.data is None:
            data = torch.zeros(self.shape, device="cuda:0", dtype=torch.float16)
            self.key_cache = list(data[0].unbind())
            self.value_cache = list(data[1].unbind())
            self.data = data
        else:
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
        self.positions = torch.arange(capacity, device="cuda:0")
        self.token = self.slot = self.mask = self.graph = None
        self.executable = None
        self.replays = 0
        self.capture_seconds = 0.0
        self.capture_count = 0
        self._bindings = None
        self.closed = False

    def _forward(self):
        # Gather the embedding directly from the GPU with the same FP16 bits.
        # Only a scalar is read back for the EOS check, never the whole row.
        table = self.model.get_input_embeddings().weight
        embedded = table.gather(0, self.token.expand(1, table.shape[1])).unsqueeze(0)
        return self.model(inputs_embeds=embedded, position_ids=self.slot.view(1, 1),
                          past_key_values=self.cache, attention_mask={"full_attention": self.mask},
                          cache_position=self.slot, use_cache=True, logits_to_keep=1,
                          return_dict=True).logits

    @property
    def rebuild_count(self):
        return max(self.capture_count - 1, 0)

    def _model_bindings(self):
        # A captured kernel stores device addresses, not torch Parameters.
        # A .data swap can retain a Parameter's Python identity. Track views
        # as well as addresses. Prompt length is handled by the fixed slots.
        return tuple((name, tensor.data_ptr(), tensor.shape, tensor.stride(),
                      tensor.dtype, tensor.device)
                     for entries in (self.model.named_parameters(remove_duplicate=False),
                                     self.model.named_buffers(remove_duplicate=False))
                     for name, tensor in entries)

    def prepare(self):
        # The real prompt has initialized the model. Capture on our existing
        # stream without a dummy forward, process-wide GC or allocator purge.
        start = time.perf_counter()
        self.token = torch.zeros((1, 1), dtype=torch.long, device="cuda:0")
        self.slot = torch.zeros(1, dtype=torch.long, device="cuda:0")
        self.graph = torch.cuda.CUDAGraph(keep_graph=True)
        torch.cuda.synchronize(0)
        self.graph.capture_begin()
        try:
            self.logits = self._forward()
        finally:
            self.graph.capture_end()
        runtime = ct.CDLL(str(Path(os.environ["NVK_CUDA_SDK"]) / "bin/libcudart_nvk.dylib"))
        self.executable = UploadedGraph(runtime, self.graph, self.stream)
        self.stream.synchronize()
        self._bindings = self._model_bindings()
        self.capture_count += 1
        self.capture_seconds = time.perf_counter() - start

    def _release_graph(self):
        self.stream.synchronize()
        try:
            if self.executable:
                self.executable.close()
        finally:
            self.executable = None
            if self.graph is not None:
                self.graph.reset()
            self.graph = self.logits = self._bindings = None

    def close(self):
        self.closed = True
        self._release_graph()

    def generate(self, inputs, limit, pad, *, details=False):
        """Batch-one greedy search with no score transforms or padding after EOS."""
        ids = inputs["input_ids"]
        if (ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1 or ids.dtype != torch.long
                or ids.device != self.positions.device or limit < 1
                or ids.shape[1] + limit - 1 > self.capacity):
            raise ValueError("expected a single CUDA prompt and a positive limit within graph capacity")
        if (self.closed or torch.cuda.current_stream() != self.stream or
                not torch.is_inference_mode_enabled() or self.model.training or
                "forward" in self.model.__dict__):
            raise RuntimeError("invalid decode graph lifetime, stream or model state")
        mask = inputs.get("attention_mask")
        if (set(inputs) - {"input_ids", "attention_mask"} or
                (mask is not None and (mask.device != ids.device or mask.shape != ids.shape
                                       or not torch.all(mask.cpu() == 1).item()))):
            raise ValueError("decode graph requires an unpadded prompt")
        config = self.model.generation_config
        if not plain_greedy(config):
            raise ValueError("custom generation settings require the Transformers eager path")
        eos = config.eos_token_id
        stop = set(eos if isinstance(eos, (list, tuple)) else [eos])
        length = ids.shape[1]
        self.replays = 0

        # With no padding the native GQA adapter constructs the same causal
        # prefill from consecutive positions. The first token needs no graph.
        positions = self.positions[:length]
        prefill = self.model(input_ids=ids, position_ids=positions.unsqueeze(0),
                             attention_mask={"full_attention": None}, cache_position=positions,
                             use_cache=True, logits_to_keep=1, return_dict=True)
        logits = prefill.logits
        generated, history = [], []
        for step in range(limit):
            # Match Transformers 4.53.3's FP32 last-token scores and first
            # maximum tie break. Do not read past EOS or retain graph aliases.
            scores = logits[:, -1, :].to(dtype=torch.float32, copy=True)
            if details:
                history.append(scores)
            prediction = scores.argmax(dim=-1, keepdim=True)
            generated.append(prediction)
            if step + 1 == limit or prediction.item() in stop:
                break
            if step == 0:
                # Check once before the first replay, after prefill has updated
                # any position buffers. A one-token request never needs a graph.
                if self.executable is not None and self._bindings != self._model_bindings():
                    self._release_graph()
                self.cache.seed(prefill.past_key_values, length)
                if self.mask is None:
                    self.mask = torch.empty((1, 1, 1, self.capacity), dtype=torch.float16,
                                            device="cuda:0")
                self.mask.fill_(float("-inf"))
                self.mask[..., :length].zero_()
                if self.executable is None:
                    self.prepare()
            active = length + step
            self.token.copy_(prediction)
            self.mask[..., active:active + 1].zero_()
            self.slot.fill_(active)
            check(self.executable.launch(self.executable.handle, self.stream.cuda_stream),
                  "Qwen3 decode replay")
            self.replays += 1
            logits = self.logits

        sequences = torch.cat([ids, *generated], dim=1)
        if not details:
            return sequences
        # Keep all requested results independent of the next generation.
        past = prefill.past_key_values
        if self.replays:
            active = length + self.replays
            past.key_cache = [x[:, :, :active].clone() for x in self.cache.key_cache]
            past.value_cache = [x[:, :, :active].clone() for x in self.cache.value_cache]
            past._seen_tokens = active
        return GenerateDecoderOnlyOutput(sequences=sequences, logits=tuple(history),
                                         scores=tuple(history), past_key_values=past)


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
            yield decoder
        finally:
            decoder.close()
