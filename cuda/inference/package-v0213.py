#!/usr/bin/env python3
"""Assemble the Intel macOS v0.2.13 inference prerelease from the published
v0.2.12 ZIP and the hardware-tested sm_86 files. Run from a clean checkout.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'cuda/inference'
KERNELS = ROOT / 'cuda/kernels/inference'
TAG = 'v0.2.13'
NAME = 'Hackintosh-cuda-' + TAG
BASE = '7a7027a978d6493bb51af8b900b79cf570c8d2d20d761029fadeb73248ef50bb'
TESTED = 'a7033162fbbdb06057531ab9c2c6ca1ce40124aa'
SM = 'targets/sm_86/'
# Source in the tested bundle, destination in the ZIP, binary digest.
BINARIES = [
    ('bin/qwen3-gguf', 'bin/qwen3-gguf',
     'b44f95722a0c16947464483e1f186d79fbd1fb6c019915ba7ed79f36077fb4a3'),
    (SM+'bin/libcuda_nvk.dylib', SM+'bin/libcuda_nvk.dylib',
     '00593b8630ae7e399c661714ead77ec4ca3e5dae5ef43eff7b37f9bc1956c69b'),
    (SM+'bin/libcudart_nvk.dylib', SM+'bin/libcudart_nvk.dylib',
     'a1b39d635b21c568d0443c0a7a4c105fd458f1c8868b0e8a7a4636cf34c2c23b'),
    (SM+'bin/libggml-cuda-fa.so', SM+'bin/libggml-cuda-dspark.dylib',
     '6fbff28313172bb7e763da88c6dcfb4b989f3e7ff8468cbc7f3e4945716d2f10'),
]
IMAGES = {
    'q4k_mmv': '76b01ba1e875b896724016c93c0125bb3e994b5e4ecb1cc97d0c1a36727119ba',
    'qwen3_projection': 'f8104236e3af91346df9cfeb7ef9637b32de423aaa98535e473df3c7ba0c618d',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected):
    if sha(path) != expected:
        sys.exit(f'Unexpected content in {path.name}')


def update(path, entries):
    values = dict(line.split('=', 1) for line in path.read_text().splitlines() if line)
    values.update(entries)
    path.write_text(''.join(f'{k}={v}\n' for k, v in values.items()))


def inventory(root):
    return {p.relative_to(root).as_posix(): sha(p)
            for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink()
            and p.name != 'SHA256SUMS'}


def check_archive(archive, files, links):
    with zipfile.ZipFile(archive) as z:
        entries = [item for item in z.infolist() if not item.is_dir()]
        expected = {NAME + '/' + path for path in [*files, *links, 'SHA256SUMS']}
        if len(entries) != len(expected) or {i.filename for i in entries} != expected:
            sys.exit('Archive inventory mismatch')
        for item in entries:
            path = item.filename[len(NAME) + 1:]
            mode = item.external_attr >> 16
            if path in links:
                if not stat.S_ISLNK(mode) or z.read(item).decode() != links[path]:
                    sys.exit(f'Invalid symlink {path}')
            elif path in files:
                if not stat.S_ISREG(mode) or hashlib.sha256(z.read(item)).hexdigest() != files[path]:
                    sys.exit(f'Archive mismatch for {path}')
            if path in ('install.sh', 'qwen3-8b', 'bin/qwen3-gguf') and not mode & 0o111:
                sys.exit(f'Non-executable {path}')
        if z.testzip():
            sys.exit('ZIP integrity check failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base_zip', type=Path, help='Published Hackintosh-cuda-v0.2.12.zip')
    parser.add_argument('tested_root', type=Path, help='Directory containing the signed sm_86 binaries')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    os.environ['COPYFILE_DISABLE'] = '1'
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / (NAME + '.zip')
    checksum = args.output / (archive.name + '.sha256')
    if archive.exists() or checksum.exists():
        sys.exit('Use an empty output directory')
    verify(args.base_zip, BASE)
    git = ['git', '-C', str(ROOT)]
    commit = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
    subprocess.run([*git, 'merge-base', '--is-ancestor', TESTED, commit], check=True)
    subprocess.run([*git, 'diff', '--quiet', 'HEAD', '--', 'cuda'], check=True)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        tmp = Path(tmp).resolve()
        subprocess.run(['unzip', '-q', args.base_zip.resolve(), '-d', tmp], check=True)
        root = tmp / NAME
        (tmp / 'Hackintosh-cuda-v0.2.12').rename(root)
        base_files = {line[66:]: line[:64] for line in (root/'SHA256SUMS').read_text().splitlines()}
        if inventory(root) != base_files:
            sys.exit('Base payload mismatch')
        for name in ('README.md', 'qwen3-8b', 'install.sh'):
            shutil.copy2(SRC/name, root/name)
        for src, dst, digest in BINARIES:
            verify(args.tested_root/src, digest)
            if (root/dst).is_symlink():
                sys.exit(f'Unexpected destination link {dst}')
            shutil.copy2(args.tested_root/src, root/dst)
            verify(root/dst, digest)
            subprocess.run(['codesign', '--verify', '--strict', root/dst], check=True)
            subprocess.run(['lipo', root/dst, '-verify_arch', 'x86_64'], check=True)

        target = root / SM
        plugin = target / 'bin/libggml-cuda-fa.so'
        subprocess.run([sys.executable, SRC/'verify-backend.py', plugin, '86'], check=True)
        metadata = {
            'source_commit': commit, 'cuda_runtime_source_commit': TESTED,
            'cuda_source_commit': TESTED, 'cudart_source_commit': TESTED,
            'cuda_sha256': sha(target/'bin/libcuda_nvk.dylib'),
            'cudart_sha256': sha(target/'bin/libcudart_nvk.dylib'),
            'dspark_backend_source_commit': TESTED, 'dspark_backend_sha256': sha(plugin),
            'qwen3_graph_slots': 'kv256', 'qwen3_preload': '1', 'qwen3_gpu_greedy': '1',
        }
        dest = target / 'cuda/kernels/inference'
        dest.mkdir(parents=True, exist_ok=True)
        for kernel, digest in IMAGES.items():
            filename = kernel + '.sm_86.cubin'
            verify(KERNELS/filename, digest)
            shutil.copy2(KERNELS/filename, dest/filename)
            metadata[kernel + '_sha256'] = digest
        update(target/'COMPONENTS.txt', metadata)
        update(root/'VERSION', {
            'version': TAG, 'release_commit': commit, 'source_commit': commit,
            'base_release': 'v0.2.12', 'base_archive_sha256': BASE,
            'qwen3_projection_profile': 'sm_86', 'qwen3_client_source_commit': TESTED,
            'qwen3_client_sha256': sha(root/'bin/qwen3-gguf'),
        })
        files = inventory(root)
        for path, digest in base_files.items():
            if path.startswith(('targets/sm_89/', 'targets/sm_120/')) and files.get(path) != digest:
                sys.exit(f'Unexpected change to {path}')
        links = dict(line.split('\t', 1) for line in (root/'SYMLINKS').read_text().splitlines())
        for path, dst in links.items():
            if os.readlink(root/path) != dst or not (root/path).is_file():
                sys.exit(f'Broken link {path}')
        (root/'SHA256SUMS').write_text(''.join(f'{h}  {name}\n' for name, h in files.items()))
        subprocess.run(['zip', '-q', '-r', '-y', archive.name, NAME, '-x',
                        '*/.DS_Store', '*/._*'], cwd=tmp, check=True)
        check_archive(tmp/archive.name, files, links)
        digest = sha(tmp/archive.name)
        (tmp/archive.name).rename(archive)
        checksum.write_text(f'{digest}  {archive.name}\n')
        print(checksum.read_text(), end='')


if __name__ == '__main__':
    main()
