#!/usr/bin/env python3
"""Exercise the SDK's automatic NVK selection using public CUDA clients on Intel macOS."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from cuda_large_section_renderer_regression import build_fixture


def run(sdk, executable, *args):
    env = os.environ.copy()
    for name in ("CUDA_VK_ICD_LIBRARY", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"):
        env.pop(name, None)
    env["DYLD_PRINT_LIBRARIES"] = "1"
    env["NVK_CUDA_VK_DEBUG"] = "1"
    program = sdk / "bin" / executable
    result = subprocess.run([program, *args], env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    lines = result.stdout.splitlines()
    if result.returncode or not any(line.startswith("PASS ") for line in lines):
        raise RuntimeError(f"{program.name} failed ({result.returncode})\n" + "\n".join(lines[-16:]))
    for relative in ("bin/libcuda_nvk.dylib", "renderer/libvulkan_nouveau.dylib"):
        expected = sdk / relative
        loaded = [line for line in lines if line.endswith("/" + expected.name)]
        if not loaded or any(not line.endswith(" " + str(expected)) for line in loaded):
            raise RuntimeError(f"{program.name} did not load only {relative}: {loaded}")
    print("PASS", program.name, "loaded the SDK Driver and renderer")
    for line in lines:
        if line.startswith("PASS "):
            print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--external-call", action="store_true",
                        help="also exercise device function linking (needs NVIDIA nvJitLink)")
    parser.add_argument("--module-globals", action="store_true",
                        help="check module and library symbols (needs clang and NVK_CUDA_NVJITLINK)")
    args = parser.parse_args()
    sdk = args.sdk.resolve()
    metadata = dict(line.split("=", 1) for line in (sdk / "VERSION").read_text().splitlines()
                    if "=" in line)
    if metadata.get("renderer_default") != "SDK-bundled":
        raise ValueError("this test requires an SDK with a bundled renderer")
    library = sdk / "renderer/libvulkan_nouveau.dylib"
    if library.is_symlink() or hashlib.sha256(library.read_bytes()).hexdigest() != metadata.get("renderer_sha256"):
        raise ValueError("renderer does not match VERSION")
    subprocess.run(["codesign", "--verify", "--strict", library], check=True)
    kernels = sdk / "cuda/kernels"
    with tempfile.TemporaryDirectory(prefix="CUDA module ") as directory:
        path = Path(directory) / "vector_add.large.cubin"
        path.write_bytes(build_fixture((kernels / "vector_add.sm_86.cubin").read_bytes(), 5282))
        run(sdk, "vector_add", "--memory", path)
        print("PASS large module import and execution (5282 sections)")
    run(sdk, "generic_address_spaces", kernels / "generic_address_spaces.sm_86.cubin", "both")
    run(sdk, "context_events", kernels / "vector_add.sm_86.cubin")
    if args.external_call:
        run(sdk, "driver_link", "--require-external-call")
    if args.module_globals:
        run(sdk, "graph_symbols")
        run(sdk, "graph_symbols_ptds")
        run(sdk, "graph_symbol_lifetime", kernels / "runtime_device_globals.sm_86.nvfatbin")
        probes = sdk / "tests/device_globals"
        with tempfile.TemporaryDirectory(prefix="CUDA globals ") as directory:
            cubin = Path(directory) / "globals.cubin"
            client = Path(directory) / "driver_device_globals"
            env = dict(os.environ, PTXJIT=str(sdk / "bin/ptxjit"))
            subprocess.run([probes / "build_probe.sh", cubin], env=env, check=True)
            subprocess.run([probes / "build_driver_probe.sh", sdk / "bin", client], check=True)
            run(sdk, client, cubin, "--address-api")
            run(sdk, client, cubin, "--library-address-api")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"FAIL: {exc}")
