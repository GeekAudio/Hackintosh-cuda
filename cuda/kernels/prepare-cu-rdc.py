#!/usr/bin/env python3
"""Prepare NVK's device-link inputs and Clang CUDA registration glue."""

from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path

from verify_host_entries import (
    VerificationError,
    cubin_text_names,
    ptx_kernel_entries,
    registered_kernel_names,
)


_LINKED_BINARY_CALL = re.compile(r"\bcall void @__cudaRegisterLinkedBinary(__nv_[0-9a-f]+)\(")

# Clang keeps host-referenced extern declarations live using a compiler-only
# address table. Device references have already reached PTX. Leaving the
# table in the final cubin creates data relocations for the NVK importer,
# although no kernel or host registration reads the table.
_EXTERN_ANCHORS = re.compile(
    rb"^[ \t]*\.global[ \t]+\.align[ \t]+8[ \t]+\.u64[ \t]+"
    rb"__clang_gpu_used_external\[[0-9]+\][ \t]*=[ \t]*"
    rb"\{[ \t]*generic\([^()]+\)(?:[ \t]*,[ \t]*generic\([^()]+\))*[ \t]*\};[ \t]*\n",
    re.MULTILINE,
)


def write_manifest(directory: Path, inputs: list[Path]) -> None:
    # ptxjit's NVKLINK1 PTX inputs are numbered and NUL terminated.
    if not 1 <= len(inputs) <= 64:
        raise VerificationError("ptxjit accepts 1 to 64 translation units")
    manifest = bytearray(b"NVKLINK1" + struct.pack("<I", len(inputs)))
    for index, path in enumerate(inputs):
        name = f"unit-{index}.ptx".encode("ascii")
        manifest.extend(struct.pack("<II", 2, len(name)))
        manifest.extend(name)
        ptx = _EXTERN_ANCHORS.sub(b"", path.read_bytes())
        (directory / f"input-{index:04d}.ptx").write_bytes(ptx + b"\0")
    (directory / "inputs.manifest").write_bytes(manifest)


def write_registration(output: Path, cubin: Path, ptx: list[Path],
                       host_ir: list[Path]) -> None:
    device_names = set().union(*(ptx_kernel_entries(path.read_text()) for path in ptx))
    if not device_names:
        raise VerificationError("the linked CUDA application has no device kernels")

    modules = []
    host_names = set()
    for path in host_ir:
        ir = path.read_text()
        calls = _LINKED_BINARY_CALL.findall(ir)
        if len(calls) != 1 or f"@__fatbinwrap{calls[0]} = alias " not in ir:
            raise VerificationError(f"{path.name}: unsupported Clang RDC registration ABI")
        modules.append(calls[0])
        host_names.update(registered_kernel_names(ir))

    if len(set(modules)) != len(modules):
        raise VerificationError("multiple CUDA translation units have the same Clang module ID")
    if missing := host_names - device_names:
        raise VerificationError("host registrations missing PTX entries: " + ", ".join(sorted(missing)))
    if missing := device_names - cubin_text_names(cubin.read_bytes()):
        raise VerificationError("PTX entries missing linked cubin code: " + ", ".join(sorted(missing)))

    # The first object owns the linked binary. All of Clang's per-unit
    # callbacks register their host addresses against the same Runtime handle.
    glue = f"""#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

extern const unsigned char __fatbinwrap{modules[0]};
static void **registered_image;

static void unregister_image(void)
{{
    __cudaUnregisterFatBinary(registered_image);
}}

static void register_unit(void (*callback)(void **))
{{
    if (!registered_image) {{
        registered_image = __cudaRegisterFatBinary((void *)&__fatbinwrap{modules[0]});
        if (!registered_image || atexit(unregister_image) != 0) {{
            fputs("CUDA: could not register the linked device image\\n", stderr);
            abort();
        }}
    }}
    callback(registered_image);
    __cudaRegisterFatBinaryEnd(registered_image);
}}
"""
    for module in modules:
        glue += f"""
void __cudaRegisterLinkedBinary{module}(void (*callback)(void **),
                                         void *wrapper, void *module_id,
                                         void *dummy)
{{
    (void)wrapper;
    (void)module_id;
    (void)dummy;
    register_unit(callback);
}}
"""
    output.write_text(glue)
    print(f"Verified {len(host_names)} host kernel names and {len(device_names)} linked entries")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("manifest")
    manifest.add_argument("directory", type=Path)
    manifest.add_argument("inputs", nargs="+", type=Path)
    registration = commands.add_parser("registration")
    registration.add_argument("output", type=Path)
    registration.add_argument("cubin", type=Path)
    registration.add_argument("--ptx", nargs="+", required=True, type=Path)
    registration.add_argument("--host-ir", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "manifest":
            write_manifest(args.directory, args.inputs)
        else:
            write_registration(args.output, args.cubin, args.ptx, args.host_ir)
    except (OSError, VerificationError) as error:
        parser.exit(1, f"prepare-cu-rdc: {error}\n")


if __name__ == "__main__":
    main()
