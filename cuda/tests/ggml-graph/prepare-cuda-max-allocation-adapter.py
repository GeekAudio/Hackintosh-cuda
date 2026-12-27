#!/usr/bin/env python3
"""Apply the pinned host allocation and graph adapters to ggml-cuda.cu."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path


DECLARATION = '''extern "C" CUresult nvkCudaDeviceGetMaxAllocationSize(size_t *bytes, CUdevice device);

'''

CALLBACK = '''extern "C" CUresult nvkCudaDeviceGetMaxAllocationSize(size_t *bytes, CUdevice device);

static size_t ggml_backend_cuda_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const ggml_backend_cuda_buffer_type_context * ctx =
        (const ggml_backend_cuda_buffer_type_context *) buft->context;
    const int device = ctx->device;
    static std::mutex cache_mutex;
    static std::array<size_t, GGML_CUDA_MAX_DEVICES> max_sizes = {};
    static std::array<bool, GGML_CUDA_MAX_DEVICES> warned = {};

    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: invalid CUDA device index %d; using upstream unlimited allocator limit\\n",
                      __func__, device);
        return std::numeric_limits<size_t>::max();
    }

    std::lock_guard<std::mutex> lock(cache_mutex);
    if (max_sizes[device] != 0) {
        return max_sizes[device];
    }

    size_t queried_max_size = 0;
    const CUresult result = nvkCudaDeviceGetMaxAllocationSize(&queried_max_size, device);
    if (result != CUDA_SUCCESS || queried_max_size == 0) {
        if (!warned[device]) {
            GGML_LOG_WARN("%s: querying maximum allocation size for device %d failed: %d; "
                          "using upstream unlimited allocator limit\\n",
                          __func__, device, (int) result);
            warned[device] = true;
        }
        return std::numeric_limits<size_t>::max();
    }

    max_sizes[device] = queried_max_size;
    return max_sizes[device];
}

'''

GRAPH_KEY = """static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
"""
QWEN_GRAPH_SLOTS = """    // Keep full prompt chunks, prompt tails and single-token decode in
    // different slots in this backend context. The usual graph property
    // checks still apply in each slot. No inputs or KV data are retained.
    static const bool split = ggml_cuda_env_flag("NVK_QWEN_GRAPH_SLOTS");
    if (split && cgraph->n_nodes > 0) {
        const auto * first = cgraph->nodes[0];
        // b12921 rounds the live KV length up to 256. Keep one decode
        // graph per padded extent, bounded by this client's 2,048 cells.
        // All usual property checks and eviction rules remain active.
        if (first->op == GGML_OP_GET_ROWS && first->ne[0] == 4096 && first->ne[1] == 1) {
            for (int i = 1; i < cgraph->n_nodes; ++i) {
                const auto * node = cgraph->nodes[i];
                if (node->op != GGML_OP_FLASH_ATTN_EXT) continue;
                const auto * key = node->src[1];
                if (!key || key->ne[0] != 128 || key->ne[2] != 8 || key->ne[3] != 1) break;
                const auto length = key->ne[1];
                if (length <= 0 || length > 2048 || length % 256) break;
                static char decode[8];
                return &decode[length / 256 - 1];
            }
        }
        if (first->op == GGML_OP_GET_ROWS && first->ne[0] == 4096 && first->ne[1] > 1) {
            static char prefill[2];
            return &prefill[first->ne[1] == 64];
        }
    }
"""

MAX_SIZE_FIELD = re.compile(
    r"(?m)^(?P<prefix>\s*/\* \.get_max_size\s*=\s*\*/ )NULL, // defaults to SIZE_MAX$"
)


def fail(message: str) -> None:
    raise SystemExit(f"prepare-cuda-max-allocation-adapter: {message}")


def expected_hash(manifest: Path) -> str:
    matches = []
    for line in manifest.read_text(encoding="ascii").splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1] == "ggml-cuda.cu":
            matches.append(fields[0])
    if len(matches) != 1 or not re.fullmatch(r"[0-9a-f]{64}", matches[0]):
        fail("source manifest must contain exactly one SHA-256 for ggml-cuda.cu")
    return matches[0]


def adapt(source: str) -> str:
    context = '''struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};
'''
    if source.count(context) != 1:
        fail("pinned CUDA buffer context block changed")
    if source.count(DECLARATION) or source.count("nvkCudaDeviceGetMaxAllocationSize"):
        fail("source already contains the local allocation-size adapter")

    max_size_field = list(MAX_SIZE_FIELD.finditer(source))
    if len(max_size_field) != 1:
        fail("expected exactly one optional device-buffer get_max_size initializer")

    source = source.replace(context, context + "\n" + CALLBACK, 1)
    max_size_field = list(MAX_SIZE_FIELD.finditer(source))
    if len(max_size_field) != 1:
        fail("could not locate the pinned get_max_size field after inserting callback")
    source = MAX_SIZE_FIELD.sub(
        lambda match: match.group("prefix") + "ggml_backend_cuda_buffer_type_get_max_size,",
        source,
        count=1,
    )
    if source.count(GRAPH_KEY) != 1:
        fail("pinned graph key function changed")
    return source.replace(GRAPH_KEY, GRAPH_KEY + QWEN_GRAPH_SLOTS, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    raw = args.source.read_bytes()
    source_sha = hashlib.sha256(raw).hexdigest()
    expected = expected_hash(args.manifest)
    if source_sha != expected:
        fail(f"upstream ggml-cuda.cu SHA mismatch: got {source_sha}, expected {expected}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        fail(f"ggml-cuda.cu is not UTF-8: {error}")

    adapted = adapt(text).encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_bytes(adapted)
    temporary.replace(args.output)
    adapter_sha = hashlib.sha256(adapted).hexdigest()
    generator_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    proof = (
        "Upstream file: ggml-cuda.cu\n"
        f"Upstream SHA-256: {source_sha}\n"
        f"Adapter generator SHA-256: {generator_sha}\n"
        f"Adapter output SHA-256: {adapter_sha}\n"
        "Changed host behavior: get_max_size callback and opt-in Qwen3 prefill and KV-length graph slots\n"
        "Capacity source: nvkCudaDeviceGetMaxAllocationSize(CUdevice)\n"
        "GPU source kernels: verified separately by byte-identical PTX and cubin builds\n"
    )
    proof_path = args.output.with_suffix(args.output.suffix + ".provenance.txt")
    proof_path.write_text(proof, encoding="ascii")
    print(f"PASS pinned host adapter source: {source_sha}")
    print(f"PASS generated adapter source: {adapter_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
