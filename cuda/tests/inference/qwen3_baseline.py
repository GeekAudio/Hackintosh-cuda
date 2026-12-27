"""Benchmark an unpacked sm_86 SDK. Keep tracing out of the timed processes."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

CASES = {
    "zh": ("请用中文写一句完整的话，说明为什么天空看起来是蓝色的。", 28, 32, 23),
    "en": ("List the integers from 1 through 50 in ascending order, separated by commas. "
           "Output only the list.", 35, 64, 64),
}
TRACE = ("NVK_CUDA_TRACE_GRAPH_UPLOAD", "NVK_CUDA_TRACE_LAUNCH")


def worker(model_dir, case, process_start):
    sdk = Path(os.environ["NVK_CUDA_SDK"]).resolve()
    sys.path.insert(0, str(sdk / "tests/pytorch-toolchain"))
    import torch
    import transformers as hf
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from pytorch_qwen3_pretrained import (check_model_state_device, encode_prompt,
                                         native_gqa_attention, require, TRANSFORMERS_VERSION)
    from qwen3_fused import fused_qwen3
    from qwen3_decode_graph import decode_graph

    require(hf.__version__ == TRANSFORMERS_VERSION and
            torch.cuda.get_device_capability(0) == (8, 6), "wrong stack or GPU")
    torch.manual_seed(107)
    hf.AttentionInterface.register("nvk_qwen3_gqa", native_gqa_attention)
    hf.AttentionMaskInterface.register("nvk_qwen3_gqa", hf.AttentionMaskInterface()["sdpa"])
    local = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = hf.AutoTokenizer.from_pretrained(model_dir, **local)
    text, length, limit, expected = CASES[case]
    inputs = {k: v.cuda() for k, v in encode_prompt(tokenizer, text).items()}
    require(inputs["input_ids"].shape == (1, length), "unexpected prompt length")
    model = hf.AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float16, attn_implementation="nvk_qwen3_gqa", **local
    ).cuda().eval()
    check_model_state_device(model, torch.device("cuda:0"), torch.float16)
    pad = tokenizer.pad_token_id
    result = dict(device=torch.cuda.get_device_name(0), torch=torch.__version__,
                  transformers=hf.__version__, prompt_ids=inputs["input_ids"][0].tolist())
    with torch.inference_mode(), sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        torch.cuda.synchronize()
        print("BEGIN cold", file=sys.stderr, flush=True)
        start = time.perf_counter()
        with fused_qwen3(model, native_gqa_attention), decode_graph(model, length + limit - 1) as graph:
            # Both fixed prompts continue beyond step zero. seed is called
            # immediately after the first host EOS read. No extra GPU fence.
            seed = graph.cache.seed
            first = []

            def timed_seed(*args):
                first.append(time.perf_counter())
                return seed(*args)

            graph.cache.seed = timed_seed
            for phase in ("cold", "warm"):
                first.clear()
                if phase == "warm":
                    torch.cuda.synchronize()
                    print("BEGIN warm", file=sys.stderr, flush=True)
                    start = time.perf_counter()
                output = graph.generate(inputs, limit, pad)
                torch.cuda.synchronize()
                end = time.perf_counter()
                print("END", file=sys.stderr, flush=True)
                ids = output[0, length:].tolist()
                require(len(first) == 1 and len(ids) == expected and graph.replays == expected - 1,
                        "invalid prefill, replay count or EOS")
                result[phase] = dict(ttft_ms=(first[0] - start)*1000, total_ms=(end - start)*1000,
                                     request_tps=len(ids)/(end - start),
                                     after_first_tps=(len(ids)-1)/(end - first[0]),
                                     capture_ms=1000*graph.capture_seconds if phase == "cold" else 0,
                                     replays=graph.replays)
                if phase == "cold":
                    # Parent and child use the same system monotonic clock.
                    result[phase].update(setup_ms=(start - process_start)*1000,
                                         process_ttft_ms=(first[0] - process_start)*1000,
                                         process_total_ms=(end - process_start)*1000)
                require(result.setdefault("ids", ids) == ids, "warm IDs differ")
        # Outside both timed sections. No fusion adapter and no graph.
        eager = model.generate(**inputs, do_sample=False, use_cache=True,
                               max_new_tokens=limit, pad_token_id=pad)
        require(eager[0, length:].tolist() == result["ids"], "eager IDs differ")
    print(json.dumps(result), flush=True)


def counts(log, phase):
    block = log.split("BEGIN " + phase + "\n", 1)[1].split("\nEND\n", 1)[0]
    direct = block.count("nvk-cuda launch: ")
    groups = [int(n) for n in re.findall(r"nvk-cuda graph submit: (\d+) kernels", block)]
    if not direct or not groups:
        raise ValueError("incomplete direct or graph trace")
    return dict(direct=direct, graph_submits=len(groups), graph_kernels=sum(groups),
                kernel_count=direct + sum(groups))


def measure(args):
    env = dict(os.environ)
    for name in (*TRACE, "NVK_CUDA_KERNEL_PROFILE", "NVK_CUDA_TRACE"):
        env.pop(name, None)
    sdk = Path(env["NVK_CUDA_SDK"])
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"sdk": (sdk / "VERSION").read_text().splitlines(), "cases": {}}
    for case in CASES:
        series = {"samples": []}
        for index in range(args.runs + 1):
            trace = index == args.runs
            log = args.out / f"{case}-{index}.log"
            child = [sys.executable, __file__, "--model", str(args.model), "--worker", case]
            with log.open("w") as err:
                child.extend(("--process-start", str(time.perf_counter())))
                run = subprocess.run(child, env={**env, **(dict.fromkeys(TRACE, "1") if trace else {})},
                                     stdout=subprocess.PIPE, stderr=err, text=True, timeout=180)
            if run.returncode:
                raise RuntimeError(f"worker failed, see {log}")
            row = json.loads(run.stdout.strip().splitlines()[-1])
            for key in ("device", "torch", "transformers", "prompt_ids", "ids"):
                value = row.pop(key)
                if series.setdefault(key, value) != value:
                    raise ValueError(f"{case} inconsistent {key}")
            if trace:
                series["trace"] = {p: counts(log.read_text(), p) for p in row}
            else:
                series["samples"].append(row)
            print(case, index, "traced" if trace else "timed", row, flush=True)
        for phase in ("cold", "warm"):
            series[phase] = {k: statistics.median(r[phase][k] for r in series["samples"])
                             for k in series["samples"][0][phase]}
        report["cases"][case] = series
        (args.out / f"{case}.json").write_text(json.dumps(series, indent=2) + "\n")
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--process-start", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if args.process_start is None:
            parser.error("worker needs the parent start timestamp")
        worker(args.model, args.worker, args.process_start)
    elif args.runs < 1 or args.out is None:
        parser.error("provide --out and a positive run count")
    else:
        measure(args)
