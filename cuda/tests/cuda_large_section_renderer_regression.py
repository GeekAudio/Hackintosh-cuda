#!/usr/bin/env python3
"""Generate a >4096-section CUDA ELF and launch through public cuModuleLoadDataEx."""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

ELF_HEADER = struct.Struct("<16sHHIQQQIHHHHHH")
SECTION_HEADER = struct.Struct("<IIQQQQIIQQ")
SHN_LORESERVE = 0xFF00
SHT_PROGBITS = 1
SHT_STRTAB = 3
SHT_NOBITS = 8
SHF_EXECINSTR = 4


def parse(image: bytes):
    if len(image) < ELF_HEADER.size:
        raise ValueError("truncated ELF header")
    header = ELF_HEADER.unpack_from(image)
    ident, kind, machine, shoff, flags, ehsize, entsize, count, names_index = (
        header[0], header[1], header[2], header[6], header[7], header[8], header[11], header[12], header[13]
    )
    sm = (flags & 0xFF) if ident[8] == 7 else ((flags >> 8) & 0xFF)
    if ident[:7] != b"\x7fELF\x02\x01\x01" or ident[8] not in (7, 8) or (kind, machine, sm) != (2, 190, 86):
        raise ValueError("expected a little-endian sm_86 CUDA ELF cubin")
    if ehsize < ELF_HEADER.size or entsize != SECTION_HEADER.size or not count or count >= SHN_LORESERVE:
        raise ValueError("unsupported ELF section table")
    if names_index >= count or shoff + count * entsize > len(image):
        raise ValueError("ELF section table is out of bounds")
    headers = [SECTION_HEADER.unpack_from(image, shoff + i * entsize) for i in range(count)]
    table = headers[names_index]
    if table[1] != SHT_STRTAB or not table[5] or table[4] + table[5] > len(image):
        raise ValueError("invalid ELF section-name table")
    strings = image[table[4] : table[4] + table[5]]
    names, payloads = [], []
    for section in headers:
        off, size = section[4], section[5]
        if section[0] >= len(strings):
            raise ValueError("section name offset is out of bounds")
        end = strings.find(b"\0", section[0])
        if end < 0 or (section[1] != SHT_NOBITS and (off > len(image) or size > len(image) - off)):
            raise ValueError("invalid section name or payload range")
        names.append(strings[section[0] : end])
        payloads.append(b"" if section[1] == SHT_NOBITS else image[off : off + size])
    text = next((s for n, s in zip(names, headers) if n == b".text.vector_add"), None)
    if not text or text[1] != SHT_PROGBITS or not (text[2] & SHF_EXECINSTR) or not text[5]:
        raise ValueError("missing executable .text.vector_add")
    if b".nv.info" not in names or b".nv.info.vector_add" not in names:
        raise ValueError("missing original NVIDIA kernel metadata")
    return shoff, names_index, headers, names, strings, payloads


def build_fixture(cubin: bytes, target: int) -> bytes:
    shoff, names_index, headers, names, strings, payloads = parse(cubin)
    old_count = len(headers)
    if target <= 4096 or target < old_count or target >= SHN_LORESERVE:
        raise ValueError("section count must exceed 4096 and stay below SHN_LORESERVE")

    extended_strings = bytearray(strings)
    additions = []
    for i in range(target - old_count):
        name = f".debug.nvk_cuda_large_section_{i:05d}".encode("ascii")
        name_offset = len(extended_strings)
        extended_strings.extend(name + b"\0")
        additions.append((name, name_offset))

    image = bytearray(cubin)
    strings_offset = len(image)
    image.extend(extended_strings)
    added_headers = []
    for i, (name, name_offset) in enumerate(additions):
        data = b"NVK-SM86-SECTION" + struct.pack("<I", i)
        data_offset = len(image)
        image.extend(data)
        added_headers.append(SECTION_HEADER.pack(name_offset, SHT_PROGBITS, 0, 0, data_offset, len(data), 0, 0, 1, 0))

    old_headers = []
    for i, section in enumerate(headers):
        if i == names_index:
            section = list(section)
            section[4], section[5] = strings_offset, len(extended_strings)
            old_headers.append(SECTION_HEADER.pack(*section))
        else:
            old_headers.append(cubin[shoff + i * SECTION_HEADER.size : shoff + (i + 1) * SECTION_HEADER.size])
    image.extend(bytes((-len(image)) % 8))
    new_shoff = len(image)
    for section in (*old_headers, *added_headers):
        image.extend(section)
    struct.pack_into("<Q", image, 40, new_shoff)
    struct.pack_into("<H", image, 60, target)

    fixture = bytes(image)
    new = parse(fixture)
    if len(new[2]) != target or new[3][:old_count] != names or new[4][: len(strings)] != strings:
        raise ValueError("expanded fixture changed original section indexes or names")
    for i in range(old_count):
        if i != names_index and (new[2][i] != headers[i] or new[5][i] != payloads[i]):
            raise ValueError(f"expanded fixture changed original section {i}")
    for name, section, data in zip(new[3][old_count:], new[2][old_count:], new[5][old_count:]):
        if not name.startswith(b".debug.nvk_cuda_large_section_") or section[1] != SHT_PROGBITS:
            raise ValueError("added sections must be named SHT_PROGBITS")
        if section[2] != 0 or not section[5] or not data:
            raise ValueError("added sections must have non-empty payloads and no alloc flags")
    return fixture


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector-add", type=Path, help="built public bin/vector_add executable")
    parser.add_argument("--cubin", type=Path, default=root / "kernels/vector_add.sm_86.cubin")
    parser.add_argument("--sections", type=int, default=5282)
    parser.add_argument("--fixture-only", action="store_true", help="skip the GPU import and launch")
    parser.add_argument("--output-cubin", type=Path, help="optionally save the generated fixture")
    args = parser.parse_args()
    if not args.cubin.is_file():
        parser.error(f"cubin not found: {args.cubin}")
    if not args.fixture_only and (args.vector_add is None or not args.vector_add.is_file()):
        parser.error("pass --vector-add /path/to/bin/vector_add, or use --fixture-only")

    fixture = build_fixture(args.cubin.read_bytes(), args.sections)
    print(f"Fixture: sm_86, {args.sections} sections, {len(fixture)} bytes; original indexes and metadata preserved")
    if args.output_cubin:
        args.output_cubin.write_bytes(fixture)
    if args.fixture_only:
        print("PASS CPU-only ELF fixture validation; no GPU library loaded")
        return 0

    if args.output_cubin:
        result = subprocess.run([str(args.vector_add), "--memory", str(args.output_cubin)], check=False)
    else:
        with tempfile.TemporaryDirectory(prefix="cuda-large-section-") as directory:
            path = Path(directory) / "vector_add.large-sections.cubin"
            path.write_bytes(fixture)
            result = subprocess.run([str(args.vector_add), "--memory", str(path)], check=False)
    if result.returncode:
        raise RuntimeError(f"public vector_add exited with status {result.returncode}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"FAIL: {error}")
