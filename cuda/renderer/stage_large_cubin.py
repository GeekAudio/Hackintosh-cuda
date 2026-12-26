#!/usr/bin/env python3
"""Stage a pinned SDK-local renderer from the public base and overlay ZIPs."""

import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
import subprocess
import tempfile
from zipfile import BadZipFile, ZipFile


BASE = "Hackintosh-cuda-v0.2.3/renderer/"
OVERLAY = "Hackintosh-cuda-RTX5060-warmup-test-v0.2.3-v4/"
BASE_HASH = "b797e4ca3791624e2741943ccbe45d50da3d0792bc080b4417bf391030203c9d"
OVERLAY_HASH = "e3e21a7618367b0ce658ba845c26d1989edd671f6389bce5713d26dc1d5112b5"
RENDERER_HASH = "54fb8911dd66510b84292792aabccd78a877f8bb1fda5b0604a4caea0f9ccf0c"
REVISION = "454e5523744ac9f42ba4b4e62d1f5b57e8349a3c"
LIB = "libvulkan_nouveau.dylib"
PATCH = "nvk-large-cubin-sections.patch"
INJECTOR = "nvk/dlss/patch_dlss_cache.py"
INPUTS_HASH = "7d4997087862329fd0f0d61f8bf4d5b67e9948b3d6584976bed8f454871c712b"
PATCHED_HASH = "7b945d99c5901b2dd0822d4c312619d5315bbdf83f2c04c6c4b84ed28e9580ce"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def archive(path, expected):
    check(path.is_file() and not path.is_symlink(), f"not a regular archive: {path}")
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
        check(sha.hexdigest() == expected, f"SHA-256 mismatch for {path.name}")
        stream.seek(0)
        with ZipFile(stream) as source:
            yield source


def write(path, data, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(data)
    path.chmod(mode)


def copy_source(base, overlay, root):
    # The only changed build input in the renderer is the CUDA linker injector.
    original = base.read(BASE + "source-inputs.txt")
    check(digest(original) == "399ed8dfa4547ad127f2be497fc2ce82ebb4a30f36fc90b01ecb71bd0c5888f7",
          "unexpected base renderer manifest")
    for entry in original.decode("ascii").splitlines()[1:]:
        expected, relative = entry.split()
        check(relative.startswith("nvk/") and ".." not in Path(relative).parts, "invalid source path")
        data = base.read(BASE + "source/" + relative)
        check(digest(data) == expected, f"bad base source: {relative}")
        write(root / "source" / relative, data)
    for relative in ("source/nvk/MESA_BASE", "source/nvk/WARNINGS", "source/build/build_nvk.sh",
                     "licenses/Mesa-license.rst", "licenses/nvk-rust-crates.txt",
                     "licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt"):
        write(root / relative, base.read(BASE + relative), 0o755 if relative.endswith(".sh") else 0o644)
    patch = overlay.read(OVERLAY + "source/" + PATCH)
    check(patch == Path(__file__).with_name(PATCH).read_bytes(), "renderer patch mismatch")
    write(root / "source" / PATCH, patch)
    subprocess.run(["patch", "-s", "-p1"], input=patch, cwd=root / "source",
                   stdout=subprocess.PIPE, check=True)
    check(digest((root / "source" / INJECTOR).read_bytes()) == PATCHED_HASH,
          "patched CUDA injector digest differs from the renderer build")
    manifest = original.replace(b"a1e305b90c0877db973b460ea794d891ac901418b49419b716360edc28a067eb",
                                PATCHED_HASH.encode("ascii"))
    check(digest(manifest) == INPUTS_HASH, "patched source manifest mismatch")
    write(root / "source-inputs.txt", manifest)


def stage(base, overlay, root):
    components = overlay.read(OVERLAY + "COMPONENTS.txt").decode().splitlines()
    for key, value in (("renderer_source_revision", REVISION), ("renderer_overlay_sha256", RENDERER_HASH),
                       ("base_archive_sha256", BASE_HASH)):
        check(f"{key}={value}" in components, f"component record mismatch: {key}")
    # Do not unpack the inference application's sm_120 binaries or test models.
    renderer = overlay.read(OVERLAY + "renderer/" + LIB)
    check(digest(renderer) == RENDERER_HASH, "renderer digest mismatch")
    library = root / LIB
    write(library, renderer, 0o755)
    subprocess.run(["codesign", "--verify", "--strict", library], check=True)
    arch = subprocess.check_output(["lipo", "-archs", library], text=True).strip()
    check(arch == "x86_64", "expected a thin x86_64 renderer")
    lines = subprocess.check_output(["otool", "-L", library], text=True).splitlines()[1:]
    dependencies = [line.strip().split(" (compatibility version")[0] for line in lines]
    check(dependencies and dependencies[0] == "@rpath/" + LIB, "unexpected renderer install name")
    check(all(name.startswith(("/System/Library/", "/usr/lib/")) for name in dependencies[1:]),
          "non-system renderer dependency")
    write(root / "DEPENDENCIES.txt", ("\n".join(["renderer/" + LIB] + lines) + "\n").encode())
    copy_source(base, overlay, root)
    write(root / "PROVENANCE.txt", f"""Hackintosh-cuda NVK for large CUDA modules
base=https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.3
base_sha256={BASE_HASH}
overlay=https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/rtx5060-warmup-test-v4
overlay_sha256={OVERLAY_HASH}
overlay_member={OVERLAY}renderer/{LIB}
renderer_sha256={RENDERER_HASH}
renderer_source_revision={REVISION}
source_inputs_sha256={INPUTS_HASH}

The signed renderer is unchanged. The source directory contains the base build
inputs with {PATCH} already applied. See licenses/ for notices.

渲染器保留原签名和原始字节。source 目录包含已应用 {PATCH}
的构建输入。许可证和声明见 licenses/。
""".encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_zip", type=Path)
    parser.add_argument("overlay_zip", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    dest = args.destination
    check(not dest.exists() and not dest.is_symlink(), "renderer destination exists")
    with archive(args.base_zip, BASE_HASH) as base, archive(args.overlay_zip, OVERLAY_HASH) as overlay:
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            root = Path(temp) / "renderer"
            stage(base, overlay, root)
            root.rename(dest)
    print("renderer=Hackintosh-cuda-NVK-large-cubin")
    print(f"renderer_source_revision={REVISION}")
    print(f"renderer_sha256={RENDERER_HASH}")
    print("renderer_default=SDK-bundled")


if __name__ == "__main__":
    try:
        main()
    except (BadZipFile, OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"renderer staging failed: {exc}")
