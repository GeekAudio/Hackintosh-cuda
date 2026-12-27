"""Compare every greedy step and all cache tensors across reused CUDA graphs."""
import argparse
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AttentionInterface, AttentionMaskInterface, AutoModelForCausalLM, AutoTokenizer

from pytorch_qwen3_pretrained import (
    CUDNN_SDPA_OPERATOR, DEFAULT_PROMPT, SDPA_BACKEND_OPERATORS, check_model_state_device,
    encode_prompt, native_gqa_attention, require,
)
from qwen3_decode_graph import MAX_KEYS, decode_graph
from qwen3_fused import fused_qwen3


def equal(reference, replay):
    torch.testing.assert_close(replay.sequences.cpu(), reference.sequences.cpu(), atol=0, rtol=0)
    for name in ("logits", "scores"):
        expected, actual = getattr(reference, name), getattr(replay, name)
        require(len(actual) == len(expected) > 0, f"{name} count differs")
        for i, (a, b) in enumerate(zip(actual, expected)):
            torch.testing.assert_close(a.cpu(), b.cpu(), rtol=0, atol=0,
                                       msg=f"{name} mismatch at step {i}")
    expected = reference.past_key_values
    actual = replay.past_key_values
    require(len(actual) == len(expected) == 28 and
            actual.get_seq_length() == expected.get_seq_length(), "incorrect active KV extent")
    for a, b in zip(actual, expected):
        for x, y in zip(a, b):
            torch.testing.assert_close(x.cpu(), y.cpu(), atol=0, rtol=0)


def check_rebinding(decoder, inputs, pad):
    """Exercise actual captured weights and RoPE views, then restore both."""
    model = decoder.model
    norm = model.model.norm.weight
    rotary = model.model.rotary_emb
    original = norm.data
    freq = rotary.inv_freq
    require(decoder.capture_count == 1 and decoder.rebuild_count == 0,
            "prompt or generation length caused a rebuild")

    def check(rebuild):
        before = decoder.executable
        count = decoder.capture_count
        result = decoder.generate(inputs, 4, pad, details=True)
        reference = model.generate(**inputs, do_sample=False, use_cache=True,
                                   max_new_tokens=4, pad_token_id=pad,
                                   return_dict_in_generate=True,
                                   output_scores=True, output_logits=True)
        equal(reference, result)
        require(decoder.replays == 3, "probe did not exercise three replay steps")
        require((decoder.executable is not before) == rebuild and
                decoder.capture_count == count + int(rebuild), "incorrect capture decision")
        if rebuild:
            require(not before.handle.value, "old executable survived replacement")
        return result

    initial = check(False)
    try:
        # A .data replacement keeps the Parameter object and changes its address.
        norm.data = original.mul(0.75)
        require(norm.data_ptr() != original.data_ptr(), "weight address did not change")
        decoder.generate(inputs, 1, pad)
        require(decoder.capture_count == 1, "single token unnecessarily rebuilt the graph")
        moved = check(True)
        require(not torch.equal(moved.logits[1].cpu(), initial.logits[1].cpu()),
                "weight perturbation did not affect replay")
        norm.data.copy_(original)
        equal(initial, check(False))  # Values changed at the same address.
        norm.data = original
        equal(initial, check(True))

        # Both RoPE views start at the same address and have the same shape.
        # Only the element stride changes between the two captures.
        storage = torch.cat((freq, freq))
        rotary.inv_freq = storage[:freq.numel()]
        equal(initial, check(True))
        rotary.inv_freq = storage[::2]
        require(rotary.inv_freq.data_ptr() == storage.data_ptr()
                and rotary.inv_freq.stride() != freq.stride(), "missing stride change")
        changed = check(True)
        require(not torch.equal(changed.logits[1].cpu(), initial.logits[1].cpu()),
                "RoPE layout perturbation did not affect replay")
        equal(changed, check(False))
    finally:
        norm.data = original
        rotary.inv_freq = freq
    equal(initial, check(True))
    require(decoder.rebuild_count == 5, "incorrect total rebuild count")
    print(f"PASS weight and RoPE rebinding, captures={decoder.capture_count} "
          f"rebuilds={decoder.rebuild_count}, exact results after restoration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    local = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **local)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    AttentionInterface.register("nvk_qwen3_gqa", native_gqa_attention)
    AttentionMaskInterface.register("nvk_qwen3_gqa", AttentionMaskInterface()["sdpa"])
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, attn_implementation="nvk_qwen3_gqa", **local
    ).cuda().eval()
    check_model_state_device(model, torch.device("cuda:0"), torch.float16)
    prompts = [
        ("请用中文写一句完整的话，说明为什么天空看起来是蓝色的。", 32, 23),
        ("List the integers from 1 through 50 in ascending order, separated by commas. "
         "Output only the list.", 64, 64),
        (DEFAULT_PROMPT, 3, 2),
        (DEFAULT_PROMPT, 1, 1),
    ]
    cases = [({k: v.cuda() for k, v in encode_prompt(tokenizer, text).items()}, limit, expected)
             for text, limit, expected in prompts]
    capacity = max(x["input_ids"].shape[1] + limit - 1 for x, limit, _ in cases)
    with torch.inference_mode(), sdpa_kernel([SDPBackend.CUDNN_ATTENTION]), \
            fused_qwen3(model, native_gqa_attention):
        # A session may close before the first replay. Even a large capacity
        # should only allocate the position vector and prefill outputs.
        with decode_graph(model, MAX_KEYS) as single_only:
            single, _, _ = cases[3]
            one = single_only.generate(single, 1, pad)
            require(single_only.cache.data is None and single_only.graph is None,
                    "one-token session allocated the decode cache")
        require(single_only.closed and single_only.executable is None,
                "unprepared decoder did not close cleanly")
        with decode_graph(model, capacity) as decoder:
            require(decoder.executable is None, "unnecessary initial capture")
            single, _, _ = cases[3]
            first_token = decoder.generate(single, 1, pad)
            require(torch.equal(one.cpu(), first_token.cpu()), "capacity changed first token")
            require(decoder.executable is None and decoder.replays == 0,
                    "a one-token request should not prepare a graph")
            require(decoder.cache.data is None and decoder.graph is None
                    and decoder.token is None and decoder.mask is None and decoder.slot is None,
                    "single token allocated decode-only resources")
            config = model.generation_config
            original_eos = config.eos_token_id
            try:
                config.eos_token_id = [pad, first_token[0, -1].item()]
                stopped = decoder.generate(single, 3, pad)
                require(torch.equal(stopped.cpu(), first_token.cpu()) and decoder.executable is None,
                        "first-step EOS must not prepare a graph")
            finally:
                config.eos_token_id = original_eos
            require(decoder.graph is None and decoder.cache.data is None,
                    "first token EOS created graph state")
            first = None
            executable = None
            for index in (0, 1, 2, 3, 0):
                inputs, limit, expected = cases[index]
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    replay = decoder.generate(inputs, limit, pad, details=True)
                names = [event.key for event in prof.events() if event.key in SDPA_BACKEND_OPERATORS]
                calls = 56 if executable is None else 28
                require(names == [CUDNN_SDPA_OPERATOR] * calls, "unexpected prefill/capture attention")
                if executable is None:
                    executable = decoder.executable
                require(executable is not None and executable is decoder.executable,
                        "expected one executable across prompt changes")
                eager = model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=limit,
                                       pad_token_id=pad, return_dict_in_generate=True,
                                       output_scores=True, output_logits=True)
                equal(eager, replay)
                if index == 0:
                    if first is not None:
                        equal(first, replay)
                    first = replay
                require(decoder.replays == expected - 1 and len(replay.logits) == expected,
                        "unexpected generation length")
                require("forward" not in model.__dict__, "forward override leaked")
                print(f"PASS prompt={inputs['input_ids'].shape[1]} tokens={expected} "
                      f"replays={decoder.replays} exact IDs, logits, scores and 56 KV tensors")
            inputs = cases[0][0]
            penalty = config.repetition_penalty
            try:
                config.repetition_penalty = 1.1
                try:
                    decoder.generate(inputs, 3, pad)
                except ValueError:
                    pass
                else:
                    raise AssertionError("score processor was ignored")
            finally:
                config.repetition_penalty = penalty
            padded = dict(inputs, attention_mask=torch.zeros_like(inputs["input_ids"]))
            for x, limit in ((inputs, decoder.capacity), (padded, 3)):
                try:
                    decoder.generate(x, limit, pad)
                except ValueError:
                    continue
                raise AssertionError("invalid input was accepted")
            check_rebinding(decoder, inputs, pad)
        require(decoder.closed and decoder.executable is None and decoder.graph is None,
                "decoder kept an executable after closing")
        require("forward" not in model.__dict__, "decoder cleanup failed")
        print("PASS fresh cache after prompt changes, retained snapshots, padding and capacity checks")


if __name__ == "__main__":
    main()
