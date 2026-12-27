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
from qwen3_decode_graph import MAX_KEYS, decode_graph, plain_greedy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local Qwen3-0.6B directory")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--new-tokens", type=int, default=64, help="maximum, natural EOS enabled")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", action="store_true", help="compare original and fused eager generation")
    mode.add_argument("--compare-graph", action="store_true",
                      help="alternate fused eager and graph runs and verify every token")
    mode.add_argument("--compare-kv", action="store_true",
                      help="compare graph replay with separate and fused KV writes")
    mode.add_argument("--no-graph", action="store_true", help="use fused eager generation")
    mode.add_argument("--no-fusion", action="store_true", help="use the original FP16 GQA model")
    parser.add_argument("--runs", type=int, default=3, help="timed samples per path in comparisons")
    args = parser.parse_args()
    if args.new_tokens < 1 or args.runs < 1 or not args.prompt.strip():
        parser.error("provide a prompt and positive token and run counts")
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
    capacity = length + args.new_tokens - 1
    graph_supported = args.new_tokens > 1 and capacity <= MAX_KEYS
    if (args.compare_graph or args.compare_kv) and not graph_supported:
        parser.error(f"graph comparison requires at least two requested tokens and at most {MAX_KEYS} KV positions")
    use_graph = graph_supported and not (args.compare or args.no_fusion or args.no_graph)
    AttentionInterface.register("nvk_qwen3_gqa", native_gqa_attention)
    AttentionMaskInterface.register("nvk_qwen3_gqa", AttentionMaskInterface()["sdpa"])
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, attn_implementation="nvk_qwen3_gqa", **local
    ).to(device).eval()
    if use_graph and not plain_greedy(model.generation_config):
        if args.compare_graph or args.compare_kv:
            parser.error("the checkpoint has custom generation settings, use --no-graph")
        print("Using Transformers eager generation for custom generation settings", file=sys.stderr)
        use_graph = False
    check_model_state_device(model, device, torch.float16)
    inputs = {k: v.to(device) for k, v in tokens.items()}
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    print(f"GPU {torch.cuda.get_device_name(0)}, FP16 cuDNN GQA, prompt tokens={length}",
          file=sys.stderr)
    rates = {}
    expected = None
    first_start = None

    def generate(mode, measure, kernels=None, graph=None):
        nonlocal expected
        adapter = (fused_qwen3(model, native_gqa_attention)
                   if mode == "fused" and kernels is None else nullcontext(kernels))
        replay = mode in ("graph", "scatter", "direct")
        with adapter as ops:
            if replay:
                captures = graph.capture_count
                if args.compare_kv:
                    ops.fuse_cache = mode == "direct"
            if ops:
                before = ops.norm_count, ops.rotary_count, ops.cache_count
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            if replay:
                result = graph.generate(inputs, args.new_tokens, pad)
            else:
                result = model.generate(**inputs, use_cache=True, do_sample=False,
                                        max_new_tokens=args.new_tokens, pad_token_id=pad)
            torch.cuda.synchronize(device)
            end = time.perf_counter()
            elapsed = end - start
            ids = result[0, length:].cpu().tolist()
            if ops:
                # The first graph request records a single extra forward
                # after real prefill, without executing a synthetic step.
                steps = len(ids)
                if replay:
                    steps = 1 + graph.capture_count - captures
                    require(graph.replays == len(ids) - 1, "incorrect graph replay count")
                    writes = (steps - 1) * config.num_hidden_layers if ops.fuse_cache else 0
                    require(ops.cache_count - before[2] == writes, "incorrect KV write path")
                require(ops.norm_count - before[0] == steps * (2 * config.num_hidden_layers + 1)
                        and ops.rotary_count - before[1] == steps * config.num_hidden_layers,
                        "some layers bypassed fused inference")
            if expected is None:
                expected = ids
                if mode == "graph":
                    total = end - first_start
                    print(f"FIRST graph tokens={len(ids)} capacity={graph.capacity} "
                          f"capture_seconds={graph.capture_seconds:.6f} "
                          f"seconds={total:.6f} token/s={len(ids)/total:.3f}", file=sys.stderr)
            elif ids != expected:
                first = next((i for i, (x, y) in enumerate(zip(ids, expected)) if x != y),
                             min(len(ids), len(expected)))
                raise RuntimeError(f"{mode} output diverged at zero-based token {first}")
            if measure:
                rate = len(ids) / elapsed
                rates.setdefault(mode, []).append(rate)
                print(f"RUN {mode} tokens={len(ids)} seconds={elapsed:.6f} token/s={rate:.3f}",
                      file=sys.stderr)

    def compare(pair, kernels=None, graph=None, kv_graphs=None):
        def run(mode, measure):
            if kv_graphs is None:
                generate(mode, measure, kernels, graph)
            else:
                decoder = kv_graphs[mode]
                with torch.cuda.stream(decoder.stream):
                    generate(mode, measure, kernels, decoder)
                require(decoder.replays > 0 and decoder.capture_count == 1,
                        "KV comparison needs a replay and one capture per path")

        for mode in reversed(pair) if graph is not None else pair:
            run(mode, False)
        for index in range(args.runs):
            for mode in (pair if index % 2 == 0 else pair[::-1]):
                run(mode, True)
        if kv_graphs is not None:
            gains = [100 * (y / x - 1) for x, y in zip(rates["scatter"], rates["direct"])]
            print(f"PAIRED direct vs scatter median={statistics.median(gains):+.2f}%",
                  file=sys.stderr)
        for mode, values in rates.items():
            print(f"MEDIAN {mode} token/s={statistics.median(values):.3f} "
                  f"min={min(values):.3f} max={max(values):.3f}", file=sys.stderr)
        print(f"PASS {len(expected)} identical generated token IDs", file=sys.stderr)

    with torch.inference_mode(), sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        if use_graph:
            torch.cuda.synchronize(device)
            first_start = time.perf_counter()
            with fused_qwen3(model, native_gqa_attention) as kernels, decode_graph(model, capacity) as graph:
                if args.compare_kv:
                    with decode_graph(model, capacity) as direct:
                        compare(("scatter", "direct"), kernels,
                                kv_graphs={"scatter": graph, "direct": direct})
                elif args.compare_graph:
                    compare(("fused", "graph"), kernels, graph)
                else:
                    generate("graph", False, kernels, graph)
        elif args.compare:
            compare(("original", "fused"))
        else:
            generate("original" if args.no_fusion else "fused", True)
    print(tokenizer.decode(expected, skip_special_tokens=True))


if __name__ == "__main__":
    main()
