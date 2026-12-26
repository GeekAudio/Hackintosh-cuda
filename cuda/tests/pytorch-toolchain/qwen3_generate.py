"""Local Qwen3-0.6B generation and paired benchmarks on the sm_86 NVK CUDA SDK."""
import argparse
import os
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AttentionInterface, AttentionMaskInterface, AutoModelForCausalLM, AutoTokenizer

from pytorch_qwen3_pretrained import (
    EXPECTED_MODEL_CONFIG, TRANSFORMERS_VERSION, check_model_state_device, encode_prompt,
    native_gqa_attention, require,
)
from qwen3_fused import fused_qwen3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local Qwen3-0.6B directory")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--new-tokens", type=int, default=64, help="maximum, natural EOS enabled")
    parser.add_argument("--compare", action="store_true",
                        help="warm both paths, alternate timed runs and compare every token")
    parser.add_argument("--runs", type=int, default=3, help="timed samples per path in --compare")
    parser.add_argument("--no-fusion", action="store_true", help="use the original FP16 GQA model")
    args = parser.parse_args()
    if args.new_tokens < 1 or args.runs < 1 or not args.prompt.strip():
        parser.error("provide a prompt and positive token and run counts")
    if args.compare and args.no_fusion:
        parser.error("--compare includes both paths, omit --no-fusion")
    if not args.model.is_dir():
        parser.error("model must be a local directory")
    require(transformers.__version__ == TRANSFORMERS_VERSION,
            f"expected Transformers {TRANSFORMERS_VERSION}")
    require(torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (8, 6),
            "requires the CUDA-enabled Darwin PyTorch build and sm_86")
    require("NVK_CUDA_SDK" in os.environ, "select the unpacked SDK with NVK_CUDA_SDK")
    device = torch.device("cuda:0")
    local = dict(local_files_only=True, trust_remote_code=False)
    config = transformers.AutoConfig.from_pretrained(args.model, **local)
    for name, expected in EXPECTED_MODEL_CONFIG.items():
        require(getattr(config, name, None) == expected, f"unexpected Qwen3-0.6B config field {name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, **local)
    tokens = encode_prompt(tokenizer, args.prompt)
    length = tokens["input_ids"].shape[1]
    require(length + args.new_tokens <= config.max_position_embeddings, "context limit exceeded")
    AttentionInterface.register("nvk_qwen3_gqa", native_gqa_attention)
    AttentionMaskInterface.register("nvk_qwen3_gqa", AttentionMaskInterface()["sdpa"])
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, attn_implementation="nvk_qwen3_gqa", **local
    ).to(device).eval()
    check_model_state_device(model, device, torch.float16)
    inputs = {k: v.to(device) for k, v in tokens.items()}
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    print(f"GPU {torch.cuda.get_device_name(0)}, FP16 cuDNN GQA, prompt tokens={length}",
          file=sys.stderr)
    rates = {"original": [], "fused": []}
    expected = None

    def generate(fused, measure):
        nonlocal expected
        mode = "fused" if fused else "original"
        with fused_qwen3(model, native_gqa_attention) if fused else nullcontext() as kernels:
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            result = model.generate(**inputs, use_cache=True, do_sample=False,
                                    max_new_tokens=args.new_tokens, pad_token_id=pad)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            ids = result[0, length:].cpu().tolist()
            if fused:
                require(kernels.norm_count == len(ids) * (2 * config.num_hidden_layers + 1)
                        and kernels.rotary_count == len(ids) * config.num_hidden_layers,
                        "some layers bypassed fused inference")
            if expected is None:
                expected = ids
            elif ids != expected:
                first = next((i for i, (x, y) in enumerate(zip(ids, expected)) if x != y),
                             min(len(ids), len(expected)))
                raise RuntimeError(f"{mode} output diverged at zero-based token {first}")
            if measure:
                rate = len(ids) / elapsed
                rates[mode].append(rate)
                print(f"RUN {mode} tokens={len(ids)} seconds={elapsed:.6f} token/s={rate:.3f}",
                      file=sys.stderr)

    with torch.inference_mode(), sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        if args.compare:
            for fused in (False, True):
                generate(fused, False)
            for index in range(args.runs):
                for fused in ((False, True) if index % 2 == 0 else (True, False)):
                    generate(fused, True)
            for mode, values in rates.items():
                print(f"MEDIAN {mode} token/s={statistics.median(values):.3f}", file=sys.stderr)
            print(f"PASS {len(expected)} identical generated token IDs", file=sys.stderr)
        else:
            generate(not args.no_fusion, True)
    print(tokenizer.decode(expected, skip_special_tokens=True))


if __name__ == "__main__":
    main()
