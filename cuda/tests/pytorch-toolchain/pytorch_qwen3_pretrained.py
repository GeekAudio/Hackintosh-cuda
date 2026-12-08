#!/usr/bin/env python3
"""Compare local-only pretrained Qwen3 greedy inference on CPU and CUDA.

This uses the public Transformers AutoModelForCausalLM and generate APIs. It
does not install dependencies, download model files, or substitute test weights.
"""

import argparse
import gc
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


TRANSFORMERS_VERSION = "4.53.3"
DEFAULT_PROMPT = "What is the capital city of France? Answer with one word."
EXPECTED_MODEL_CONFIG = {
    "model_type": "qwen3",
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
}
EXPECTED_PARAMETER_COUNT = 596049920


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def encode_prompt(tokenizer, prompt):
    messages = [{"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )
    require("input_ids" in encoded, "Qwen3 chat template returned no input_ids")
    return {key: value for key, value in encoded.items() if isinstance(value, torch.Tensor)}


def cache_tensors(cache):
    """Yield cache tensors from both legacy tuples and Transformers Cache objects."""
    pending = [cache]
    visited = set()
    cache_attributes = ("key_cache", "value_cache", "layers", "keys", "values")

    while pending:
        value = pending.pop()
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            yield value
            continue
        if isinstance(value, (tuple, list)):
            pending.extend(value)
            continue

        identity = id(value)
        if identity in visited:
            continue
        visited.add(identity)
        for name in cache_attributes:
            attribute = getattr(value, name, None)
            if attribute is not None:
                pending.append(attribute)


def ends_with_eos(token_ids, eos_token_id):
    if token_ids.shape[1] == 0 or eos_token_id is None:
        return False
    last_token = int(token_ids[0, -1])
    if isinstance(eos_token_id, (tuple, list)):
        return last_token in eos_token_id
    return last_token == eos_token_id


def check_model_state_device(model, expected_device, expected_dtype):
    parameter_count = 0
    for name, parameter in model.named_parameters():
        parameter_count += parameter.numel()
        require(
            parameter.device == expected_device,
            f"parameter {name} is on {parameter.device}, expected {expected_device}",
        )
        if parameter.is_floating_point():
            require(
                parameter.dtype == expected_dtype,
                f"parameter {name} has dtype {parameter.dtype}, expected {expected_dtype}",
            )

    require(
        parameter_count == EXPECTED_PARAMETER_COUNT,
        f"expected {EXPECTED_PARAMETER_COUNT} model parameters, found {parameter_count}",
    )

    for name, buffer in model.named_buffers():
        require(
            buffer.device == expected_device,
            f"buffer {name} is on {buffer.device}, expected {expected_device}",
        )
    return parameter_count


def run_device(tokenizer, model_path, config, encoded_prompt, device, dtype, token_limit):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    model.to(device=device)
    model.eval()

    parameter_count = check_model_state_device(model, device, dtype)
    model_inputs = {
        key: value.to(device=device) for key, value in encoded_prompt.items()
    }
    for name, tensor in model_inputs.items():
        require(
            tensor.device == device,
            f"input {name} is on {tensor.device}, expected {device}",
        )

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    require(pad_token_id is not None, "tokenizer has neither pad_token_id nor eos_token_id")

    with torch.inference_mode():
        result = model.generate(
            **model_inputs,
            do_sample=False,
            use_cache=True,
            max_new_tokens=token_limit,
            output_scores=True,
            output_logits=True,
            return_dict_in_generate=True,
            pad_token_id=pad_token_id,
        )

    cache = getattr(result, "past_key_values", None)
    key_value_tensors = list(cache_tensors(cache))
    require(key_value_tensors, "generation returned no inspectable KV cache tensors")
    for index, tensor in enumerate(key_value_tensors):
        require(
            tensor.device == device,
            f"KV cache tensor {index} is on {tensor.device}, expected {device}",
        )

    require(result.sequences.device == device, "generated token IDs are on the wrong device")
    require(result.scores is not None, "generation returned no processed greedy scores")
    require(result.logits is not None, "generation returned no raw logits")
    prompt_length = model_inputs["input_ids"].shape[1]
    generated_ids = result.sequences[:, prompt_length:].detach().to("cpu").clone()
    require(generated_ids.shape[1] >= 1, "generation returned no new tokens")
    expected_cache_length = prompt_length + generated_ids.shape[1] - 1
    expected_cache_shape = (
        int(model_inputs["input_ids"].shape[0]),
        int(config.num_key_value_heads),
        expected_cache_length,
        int(config.head_dim),
    )
    expected_cache_tensor_count = 2 * int(config.num_hidden_layers)
    require(
        len(key_value_tensors) == expected_cache_tensor_count,
        f"expected {expected_cache_tensor_count} KV tensors for "
        f"{config.num_hidden_layers} layers, found {len(key_value_tensors)}",
    )
    for index, tensor in enumerate(key_value_tensors):
        require(
            tuple(tensor.shape) == expected_cache_shape,
            f"KV cache tensor {index} has shape {tuple(tensor.shape)}, "
            f"expected {expected_cache_shape}",
        )
    for index, score in enumerate(result.scores):
        require(score.device == device, f"processed score {index} is on {score.device}, expected {device}")
    score_tensors = tuple(
        score.detach().to(device="cpu", dtype=torch.float32).clone()
        for score in result.scores
    )
    for index, logits in enumerate(result.logits):
        require(logits.device == device, f"raw logits {index} are on {logits.device}, expected {device}")
    raw_logit_tensors = tuple(
        logits.detach().to(device="cpu", dtype=torch.float32).clone()
        for logits in result.logits
    )
    require(
        len(score_tensors) == generated_ids.shape[1],
        "the number of generation score tensors does not match the new token count",
    )
    require(
        len(raw_logit_tensors) == generated_ids.shape[1],
        "the number of raw logit tensors does not match the new token count",
    )

    decoded = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    summary = {
        "parameter_count": parameter_count,
        "cache_tensor_count": len(key_value_tensors),
        "cache_sequence_length": expected_cache_length,
        "cache_shape": expected_cache_shape,
        "generated_ids": generated_ids,
        "scores": score_tensors,
        "logits": raw_logit_tensors,
        "decoded": decoded,
    }

    del result, model_inputs, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def compare_logits(cpu_logits, cuda_logits, cpu_scores, cuda_scores, token_ids,
                   max_relative_rmse, min_cosine):
    require(len(cpu_logits) == len(cuda_logits), "CPU and CUDA returned different raw logit counts")
    require(len(cpu_scores) == len(cuda_scores), "CPU and CUDA generated different step counts")
    require(len(cpu_logits) == token_ids.shape[1], "generated logit/token counts differ")
    require(len(cpu_scores) == token_ids.shape[1], "generated score/token counts differ")

    rows = []
    for step, (cpu_logit, cuda_logit, cpu_score, cuda_score) in enumerate(
        zip(cpu_logits, cuda_logits, cpu_scores, cuda_scores)
    ):
        require(cpu_logit.shape == cuda_logit.shape,
                f"raw logit shape differs at step {step + 1}")
        require(cpu_score.shape == cuda_score.shape,
                f"processed score shape differs at step {step + 1}")
        require(torch.isfinite(cpu_logit).all().item(),
                f"CPU raw logits are non-finite at step {step + 1}")
        require(torch.isfinite(cuda_logit).all().item(),
                f"CUDA raw logits are non-finite at step {step + 1}")
        require(not torch.isnan(cpu_score).any().item(),
                f"CPU processed scores contain NaN at step {step + 1}")
        require(not torch.isnan(cuda_score).any().item(),
                f"CUDA processed scores contain NaN at step {step + 1}")

        cpu_vector = cpu_logit.reshape(-1).to(torch.float64)
        cuda_vector = cuda_logit.reshape(-1).to(torch.float64)
        delta = cuda_vector - cpu_vector
        denominator = torch.linalg.vector_norm(cpu_vector).clamp_min(1.0e-12)
        relative_rmse = (torch.linalg.vector_norm(delta) / denominator).item()
        cosine = torch.nn.functional.cosine_similarity(
            cpu_vector.unsqueeze(0), cuda_vector.unsqueeze(0), dim=1
        ).item()
        cpu_top = int(torch.argmax(cpu_score.reshape(-1)))
        cuda_top = int(torch.argmax(cuda_score.reshape(-1)))
        generated = int(token_ids[0, step])
        require(cpu_top == cuda_top, f"CPU/CUDA greedy logit argmax differs at step {step + 1}")
        require(generated == cpu_top, f"generated token is not the greedy argmax at step {step + 1}")
        require(
            relative_rmse <= max_relative_rmse,
            f"relative logit RMSE {relative_rmse:.6g} exceeds {max_relative_rmse} at step {step + 1}",
        )
        require(
            cosine >= min_cosine,
            f"logit cosine {cosine:.6g} is below {min_cosine} at step {step + 1}",
        )
        rows.append((step + 1, generated, relative_rmse, cosine))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path,
                        help="local directory containing the pinned Qwen3-0.6B model")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--new-tokens", type=int, default=3,
                        help="maximum new tokens before stopping (default: 3)")
    parser.add_argument("--require-new-tokens", type=int, default=0,
                        help="post-run minimum token-count gate; natural EOS remains enabled")
    parser.add_argument("--device", default="cuda:0",
                        help="CUDA device for FP16 inference, such as cuda:0")
    parser.add_argument("--max-relative-logit-rmse", type=float, default=0.015)
    parser.add_argument("--min-logit-cosine", type=float, default=0.9999)
    args = parser.parse_args()

    require(transformers.__version__ == TRANSFORMERS_VERSION,
            f"expected Transformers {TRANSFORMERS_VERSION}, found {transformers.__version__}")
    require(args.new_tokens >= 1, "--new-tokens must be at least 1")
    require(args.require_new_tokens >= 0,
            "--require-new-tokens must be zero (disabled) or a positive count")
    require(args.require_new_tokens <= args.new_tokens,
            "--require-new-tokens cannot exceed --new-tokens")
    require(args.max_relative_logit_rmse > 0, "logit RMSE threshold must be positive")
    require(-1.0 <= args.min_logit_cosine <= 1.0, "logit cosine threshold must be in [-1, 1]")
    require(args.model.is_dir(), f"local model directory does not exist: {args.model}")
    require(torch.cuda.is_available(), "PyTorch reports no CUDA device")
    config = AutoConfig.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=False,
    )
    for name, expected in EXPECTED_MODEL_CONFIG.items():
        actual = getattr(config, name, None)
        require(actual == expected, f"expected model config {name}={expected}, found {actual}")
    require(
        "Qwen3ForCausalLM" in (getattr(config, "architectures", None) or []),
        "the local config does not identify Qwen3ForCausalLM",
    )

    cuda_device = torch.device(args.device)
    require(cuda_device.type == "cuda", "--device must name a CUDA device")
    torch.cuda.set_device(cuda_device)
    cuda_device = torch.device("cuda", torch.cuda.current_device())

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=False,
    )
    require(tokenizer.chat_template, "the local tokenizer has no chat template")
    encoded_prompt = encode_prompt(tokenizer, args.prompt)
    require(encoded_prompt["input_ids"].shape[0] == 1, "expected one prompt sequence")

    print(
        f"INFO Transformers {transformers.__version__}; model_type={config.model_type}; "
        f"architecture={config.architectures}; config={EXPECTED_MODEL_CONFIG}; model={args.model}"
    )
    print(f"INFO prompt={args.prompt!r}; prompt_tokens={encoded_prompt['input_ids'].shape[1]}")
    print("INFO chat template uses enable_thinking=False; CPU FP32 and CUDA FP16; greedy generation")
    print("INFO natural EOS is enabled; no min_new_tokens processor is applied")

    cpu_result = run_device(
        tokenizer, args.model, config, encoded_prompt, torch.device("cpu"), torch.float32,
        args.new_tokens,
    )
    print(
        f"INFO CPU parameters={cpu_result['parameter_count']}; "
        f"KV tensors={cpu_result['cache_tensor_count']}; "
        f"KV seq={cpu_result['cache_sequence_length']}; shape={cpu_result['cache_shape']}"
    )

    cuda_result = run_device(
        tokenizer, args.model, config, encoded_prompt, cuda_device, torch.float16,
        args.new_tokens,
    )
    print(
        f"INFO CUDA device={cuda_device}; parameters={cuda_result['parameter_count']}; "
        f"KV tensors={cuda_result['cache_tensor_count']}; "
        f"KV seq={cuda_result['cache_sequence_length']}; shape={cuda_result['cache_shape']}"
    )

    require(
        torch.equal(cpu_result["generated_ids"], cuda_result["generated_ids"]),
        "CPU FP32 and CUDA FP16 generated different token IDs",
    )
    metrics = compare_logits(
        cpu_result["logits"], cuda_result["logits"],
        cpu_result["scores"], cuda_result["scores"], cpu_result["generated_ids"],
        args.max_relative_logit_rmse, args.min_logit_cosine,
    )
    require(
        cpu_result["decoded"] == cuda_result["decoded"],
        "CPU and CUDA decoded outputs differ despite matching token IDs",
    )

    generated_count = int(cuda_result["generated_ids"].shape[1])
    for step, token_id, relative_rmse, cosine in metrics:
        print(
            f"PASS generated step {step}: token_id={token_id}; "
            f"relative_logit_rmse={relative_rmse:.6g}; cosine={cosine:.8f}"
        )
    print(f"PASS exact greedy token IDs for {len(metrics)} new tokens")
    print(
        f"INFO generated token count={generated_count}; "
        f"last token is EOS={ends_with_eos(cuda_result['generated_ids'], tokenizer.eos_token_id)}"
    )
    print(f"OUTPUT {cuda_result['decoded']}")
    if args.require_new_tokens and generated_count < args.require_new_tokens:
        raise RuntimeError(
            f"generated {generated_count} token(s) before natural EOS, "
            f"below --require-new-tokens {args.require_new_tokens}; "
            "change the prompt to request a longer answer"
        )
    if args.require_new_tokens:
        print(f"PASS minimum generated-token gate: {generated_count} >= {args.require_new_tokens}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as error:
        raise SystemExit(f"FAIL pretrained Qwen3 inference: {error}") from error
