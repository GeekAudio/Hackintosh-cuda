#!/usr/bin/env python3
"""Run an offline, seeded Hugging Face Qwen3 inference parity check."""

import argparse
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import transformers
from transformers import Qwen3Config, Qwen3ForCausalLM


TRANSFORMERS_VERSION = "4.53.3"
SEED = 20261209
PROMPT_IDS = (1, 19, 7, 43, 11)
NEW_TOKENS = 4
CONFIG_VALUES = {
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1.0e-6,
    "rope_theta": 10000.0,
    "use_sliding_window": False,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "use_cache": True,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": None,
}
TOLERANCES = {
    "fp32": (2.0e-4, 2.0e-4),
    "fp16": (1.0e-2, 1.0e-2),
}


def make_config():
    config = Qwen3Config(**CONFIG_VALUES)
    # Select the stock Transformers SDPA implementation for this local config.
    config._attn_implementation = "sdpa"
    return config


def check_version():
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"This regression client targets transformers=={TRANSFORMERS_VERSION}; "
            f"found {transformers.__version__}"
        )


def make_cpu_reference():
    torch.manual_seed(SEED)
    model = Qwen3ForCausalLM(make_config()).cpu().eval()
    if not isinstance(model, Qwen3ForCausalLM):
        raise RuntimeError("Expected the upstream Hugging Face Qwen3ForCausalLM")
    if len(model.model.layers) != CONFIG_VALUES["num_hidden_layers"]:
        raise RuntimeError("Qwen3 config did not create the requested decoder layers")
    if model.model.layers[0].self_attn.num_key_value_groups != 2:
        raise RuntimeError("Qwen3 config did not create grouped-query attention")
    if model.config._attn_implementation != "sdpa":
        raise RuntimeError(
            f"Expected Hugging Face SDPA, got {model.config._attn_implementation!r}"
        )
    return model


def make_device_model(reference, dtype, device):
    model = Qwen3ForCausalLM(make_config()).cpu()
    model.load_state_dict(reference.state_dict(), strict=True)
    model.to(device=device, dtype=dtype)
    model.eval()
    if model.config._attn_implementation != "sdpa":
        raise RuntimeError("Device model did not retain the selected SDPA backend")
    return model


def compare_logits(actual, expected, label, dtype_name):
    if tuple(actual.shape) != tuple(expected.shape):
        raise RuntimeError(
            f"{label} shape mismatch: CUDA {tuple(actual.shape)}, "
            f"CPU {tuple(expected.shape)}"
        )
    if actual.device.type != "cuda":
        raise RuntimeError(f"{label} returned on {actual.device}, expected CUDA")
    if actual.dtype != (torch.float16 if dtype_name == "fp16" else torch.float32):
        raise RuntimeError(
            f"{label} dtype mismatch: got {actual.dtype}, expected {dtype_name}"
        )

    actual_cpu = actual.detach().float().cpu()
    expected_cpu = expected.detach().float().cpu()
    if not torch.isfinite(actual_cpu).all().item():
        raise RuntimeError(f"{label} CUDA logits contain nonfinite values")
    if not torch.isfinite(expected_cpu).all().item():
        raise RuntimeError(f"{label} CPU reference logits contain nonfinite values")

    absolute_error = (actual_cpu - expected_cpu).abs()
    max_absolute_error = absolute_error.max().item()
    atol, rtol = TOLERANCES[dtype_name]
    allowed_error = atol + rtol * expected_cpu.abs()
    if not torch.all(absolute_error <= allowed_error).item():
        worst = absolute_error.reshape(-1).argmax().item()
        got = actual_cpu.reshape(-1)[worst].item()
        want = expected_cpu.reshape(-1)[worst].item()
        limit = allowed_error.reshape(-1)[worst].item()
        raise RuntimeError(
            f"{label} max abs error {max_absolute_error:.8g} exceeds tolerance "
            f"at flat index {worst}: CUDA={got:.8g}, CPU={want:.8g}, "
            f"allowed={limit:.8g}"
        )
    return max_absolute_error


def cache_length(cache):
    if cache is None or not hasattr(cache, "get_seq_length"):
        raise RuntimeError("Qwen3 did not return the standard Transformers KV cache")
    return int(cache.get_seq_length())


def run_dtype(reference, dtype_name, dtype, device):
    model = make_device_model(reference, dtype, device)
    prompt_cpu = torch.tensor([PROMPT_IDS], dtype=torch.long)
    prompt_cuda = prompt_cpu.to(device=device)

    with torch.inference_mode():
        cpu_prefill = reference(input_ids=prompt_cpu, use_cache=True)
        cuda_prefill = model(input_ids=prompt_cuda, use_cache=True)
        if cache_length(cuda_prefill.past_key_values) != len(PROMPT_IDS):
            raise RuntimeError("Qwen3 prefill KV cache has an unexpected sequence length")

        prefill_error = compare_logits(
            cuda_prefill.logits, cpu_prefill.logits, "Qwen3 prefill", dtype_name
        )
        print(
            f"PASS Hugging Face Qwen3 {dtype_name} prefill: "
            f"logits={tuple(cuda_prefill.logits.shape)}, "
            f"max_abs_error={prefill_error:.8g}, SDPA"
        )

        # Compare each cached decode step with an independent full-prefix CPU pass.
        prefix_cpu = prompt_cpu
        prefix_cuda_output = cuda_prefill
        cuda_cache = cuda_prefill.past_key_values
        generated_ids = []
        decode_max_error = 0.0
        for step in range(NEW_TOKENS):
            cpu_full = reference(input_ids=prefix_cpu, use_cache=False)
            cpu_next_logits = cpu_full.logits[:, -1:, :]
            cuda_next_logits = prefix_cuda_output.logits[:, -1:, :]
            decode_error = compare_logits(
                cuda_next_logits,
                cpu_next_logits,
                f"Qwen3 cached decode step {step}",
                dtype_name,
            )
            decode_max_error = max(decode_max_error, decode_error)

            cpu_token = cpu_next_logits.argmax(dim=-1)
            cuda_token = cuda_next_logits.argmax(dim=-1).detach().cpu()
            if not torch.equal(cuda_token, cpu_token):
                raise RuntimeError(
                    f"Qwen3 greedy token mismatch at decode step {step}: "
                    f"CUDA={cuda_token.tolist()}, CPU={cpu_token.tolist()}"
                )
            generated_ids.append(int(cuda_token.item()))
            prefix_cpu = torch.cat((prefix_cpu, cpu_token), dim=1)

            if step + 1 < NEW_TOKENS:
                prefix_cuda_output = model(
                    input_ids=cuda_token.to(device=device),
                    past_key_values=cuda_cache,
                    use_cache=True,
                )
                cuda_cache = prefix_cuda_output.past_key_values
                expected_cache_length = len(PROMPT_IDS) + step + 1
                if cache_length(cuda_cache) != expected_cache_length:
                    raise RuntimeError(
                        f"Qwen3 decode cache length {cache_length(cuda_cache)} != "
                        f"{expected_cache_length}"
                    )

        print(
            f"PASS Hugging Face Qwen3 {dtype_name} KV-cache decode: "
            f"steps={NEW_TOKENS}, max_abs_error={decode_max_error:.8g}, "
            f"new_token_ids={generated_ids}"
        )

        cpu_generate = reference.generate(
            input_ids=prompt_cpu,
            do_sample=False,
            use_cache=True,
            max_new_tokens=NEW_TOKENS,
            eos_token_id=None,
            pad_token_id=CONFIG_VALUES["pad_token_id"],
        )
        cuda_generate = model.generate(
            input_ids=prompt_cuda,
            do_sample=False,
            use_cache=True,
            max_new_tokens=NEW_TOKENS,
            eos_token_id=None,
            pad_token_id=CONFIG_VALUES["pad_token_id"],
        )

    if tuple(cuda_generate.shape) != tuple(cpu_generate.shape):
        raise RuntimeError(
            f"Qwen3 generate shape mismatch: CUDA {tuple(cuda_generate.shape)}, "
            f"CPU {tuple(cpu_generate.shape)}"
        )
    if not torch.equal(cuda_generate.cpu(), cpu_generate):
        raise RuntimeError(
            f"Qwen3 generate token mismatch: CUDA={cuda_generate.cpu().tolist()}, "
            f"CPU={cpu_generate.tolist()}"
        )
    if cuda_generate.shape[1] != len(PROMPT_IDS) + NEW_TOKENS:
        raise RuntimeError("Qwen3 generate returned an unexpected token count")
    print(
        f"PASS Hugging Face Qwen3 {dtype_name} generate: "
        f"token_ids={cuda_generate[0].cpu().tolist()}"
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Exercise offline Hugging Face Qwen3 prefill, KV-cache decode and "
            "greedy generation against a seeded CPU reference."
        )
    )
    parser.add_argument(
        "--dtype",
        choices=("fp32", "fp16", "both"),
        default="both",
        help="CUDA model dtype; the seeded CPU reference remains FP32 (default: both)",
    )
    args = parser.parse_args()

    check_version()
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch does not report an available CUDA device")
    torch.cuda.init()
    device = torch.device("cuda", torch.cuda.current_device())
    properties = torch.cuda.get_device_properties(device)

    torch.set_num_threads(1)
    reference = make_cpu_reference()
    parameter_count = sum(parameter.numel() for parameter in reference.parameters())
    print(
        "Hugging Face Qwen3 offline metadata: "
        + json.dumps(
            {
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "seed": SEED,
                "config": CONFIG_VALUES,
                "attention": "sdpa",
                "prompt_ids": PROMPT_IDS,
                "new_tokens": NEW_TOKENS,
                "parameters": parameter_count,
                "model_source": "upstream Qwen3ForCausalLM random initialization",
            },
            sort_keys=True,
        )
    )
    print(
        f"CUDA device: {properties.name}, compute capability "
        f"{properties.major}.{properties.minor}"
    )

    selected_dtypes = {
        "fp32": (torch.float32,),
        "fp16": (torch.float16,),
        "both": (torch.float32, torch.float16),
    }[args.dtype]
    for dtype in selected_dtypes:
        dtype_name = "fp16" if dtype == torch.float16 else "fp32"
        run_dtype(reference, dtype_name, dtype, device)
    torch.cuda.synchronize(device)
    print("PASS offline Hugging Face Qwen3 CUDA inference client")


if __name__ == "__main__":
    main()
