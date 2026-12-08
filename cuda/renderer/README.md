# NVK large-cubin section-count patch

This patch updates the NVK build-time CUDA linker injector to accept directly
encoded ELF64 section counts below `SHN_LORESERVE` (`0xff00`), instead of
rejecting counts above 4,096. It retains the file-bounded section-table check
and rejects extended section-count encoding.

The reproducible base inputs are in the public [Hackintosh-cuda v0.2.3
release](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.3).
Its `renderer/source-inputs.txt` pins Mesa
[`fec8830e9c94b1d67f3d8469467d5529fb2978cd`](https://gitlab.freedesktop.org/mesa/mesa/-/commit/fec8830e9c94b1d67f3d8469467d5529fb2978cd)
and records SHA-256 `a1e305b90c0877db973b460ea794d891ac901418b49419b716360edc28a067eb`
for `nvk/dlss/patch_dlss_cache.py`. This patch SHA-256
`d878bdf8042cadf40d975f7499306797d924373e78a43de24099ea2a115e6e78` matches
the RTX 5060 v4 component record and derives from the public [HighDelay NVK
change 6fbaddc](https://github.com/HighDelay/nvidia-macos-driver-nvk/commit/6fbaddc219274488446c4d5a78a37108497cf67f).

## Apply and build

Extract the v0.2.3 SDK source bundle. From its `renderer/` directory, verify
and patch the source input:

```sh
shasum -a 256 source/nvk/dlss/patch_dlss_cache.py
patch --dry-run -p1 -d source < /path/to/Hackintosh-cuda/cuda/renderer/nvk-large-cubin-sections.patch
patch -p1 -d source < /path/to/Hackintosh-cuda/cuda/renderer/nvk-large-cubin-sections.patch
shasum -a 256 source/nvk/dlss/patch_dlss_cache.py
```

The pre-patch injector SHA-256 must be
`a1e305b90c0877db973b460ea794d891ac901418b49419b716360edc28a067eb`; the
post-patch injector SHA-256 is
`7b945d99c5901b2dd0822d4c312619d5315bbdf83f2c04c6c4b84ed28e9580ce`.

Clone the pinned public build inputs, then run the bundled builder from the
extracted `renderer/` directory:

```sh
git clone --filter=blob:none --no-checkout https://gitlab.freedesktop.org/mesa/mesa.git mesa
git -C mesa fetch origin fec8830e9c94b1d67f3d8469467d5529fb2978cd
git -C mesa checkout --detach fec8830e9c94b1d67f3d8469467d5529fb2978cd
git clone https://github.com/NVIDIA/open-gpu-kernel-modules.git ogkm
git -C ogkm checkout --detach e4a5faa2567f28c8eabe0ebb6422b6d0abcf37eb
bash source/build/build_nvk.sh "$PWD/mesa" "$PWD/ogkm" "$PWD/out" 3.0
```

The builder runs the patched injector and records source hashes in
`out/source-inputs.txt`. Confirm the generated
`out/mesa/src/nouveau/vulkan/nvk_cubin.c` contains `shnum >= 0xff00`. The build
exports Mesa without a `.git` directory, so the patch dry-run and generated
source check are the applicable checks there. Build success is separate from
GPU validation; use the renderer test report for hardware claims.

## Verified behavior

On an RTX 3080 (`sm_86`), a compact cubin fixture with 5,282 sections and a
636,408-byte cubin image failed with renderer
`f1bf426d014088a5e108bd16acff7376fb7a04be5ec541f08f016db978e8f4a8` as
`CUDA_ERROR_INVALID_IMAGE (200)`. Renderer
`54fb8911dd66510b84292792aabccd78a877f8bb1fda5b0604a4caea0f9ccf0c` accepted
that fixture and passed `vector_add` with guard checks at element counts 1, 64,
65, and 4,099.

## 中文说明

此补丁更新 NVK 构建期的 CUDA 链接器注入脚本：允许直接编码的 ELF64 节数量小于
`SHN_LORESERVE`（`0xff00`），不再拒绝超过 4,096 节的文件；同时保留节表完整的文件
范围检查，并继续拒绝扩展节数量编码。

可复现的基础源码输入来自公开的
[Hackintosh-cuda v0.2.3 Release](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.3)。
其 `renderer/source-inputs.txt` 固定 Mesa 提交
[`fec8830e9c94b1d67f3d8469467d5529fb2978cd`](https://gitlab.freedesktop.org/mesa/mesa/-/commit/fec8830e9c94b1d67f3d8469467d5529fb2978cd)，
并记录 `nvk/dlss/patch_dlss_cache.py` 的 SHA-256 为
`a1e305b90c0877db973b460ea794d891ac901418b49419b716360edc28a067eb`。本补丁 SHA-256
`d878bdf8042cadf40d975f7499306797d924373e78a43de24099ea2a115e6e78` 与 RTX 5060 v4
组件记录一致，来源对应公开的
[HighDelay NVK 变更 6fbaddc](https://github.com/HighDelay/nvidia-macos-driver-nvk/commit/6fbaddc219274488446c4d5a78a37108497cf67f)。

解压 v0.2.3 SDK 源码包后，在其 `renderer/` 目录核对并修补源码输入。补丁前注入脚本
SHA-256 必须为 `a1e305b90c0877db973b460ea794d891ac901418b49419b716360edc28a067eb`；
应用补丁后必须为
`7b945d99c5901b2dd0822d4c312619d5315bbdf83f2c04c6c4b84ed28e9580ce`。执行方法见上方
英文命令。

克隆固定的公开构建输入后，在解压出的 `renderer/` 目录运行随包提供的构建脚本：

```sh
git clone --filter=blob:none --no-checkout https://gitlab.freedesktop.org/mesa/mesa.git mesa
git -C mesa fetch origin fec8830e9c94b1d67f3d8469467d5529fb2978cd
git -C mesa checkout --detach fec8830e9c94b1d67f3d8469467d5529fb2978cd
git clone https://github.com/NVIDIA/open-gpu-kernel-modules.git ogkm
git -C ogkm checkout --detach e4a5faa2567f28c8eabe0ebb6422b6d0abcf37eb
bash source/build/build_nvk.sh "$PWD/mesa" "$PWD/ogkm" "$PWD/out" 3.0
```

构建器会运行已修补的注入脚本，并在 `out/source-inputs.txt` 记录源码哈希。检查生成的
`out/mesa/src/nouveau/vulkan/nvk_cubin.c` 中包含 `shnum >= 0xff00`。构建器导出 Mesa
源码时不会保留 `.git` 目录，因此在该目录应使用补丁 dry-run 和生成源码检查。编译
通过不等于 GPU 验证通过；硬件结论应以 renderer 测试报告为准。

## 已验证行为

在 RTX 3080（`sm_86`）上，5,282 个节、整份镜像为 636,408 字节的精简 cubin fixture，
使用 SHA-256 为
`f1bf426d014088a5e108bd16acff7376fb7a04be5ec541f08f016db978e8f4a8` 的旧 renderer 时
返回 `CUDA_ERROR_INVALID_IMAGE (200)`。SHA-256 为
`54fb8911dd66510b84292792aabccd78a877f8bb1fda5b0604a4caea0f9ccf0c` 的 renderer 接受
该 fixture，`vector_add` 在 1、64、65 和 4,099 个元素的长度上均通过，包含边界 guard
检查。

Run the regression from the SDK root with the selected renderer.
在解压后的 SDK 根目录用选定的 renderer 运行回归。

```sh
CUDA_VK_ICD_LIBRARY="$RENDERER" python3 tests/cuda_large_section_renderer_regression.py \
  --vector-add "$PWD/bin/vector_add" --cubin "$PWD/cuda/kernels/vector_add.sm_86.cubin"
```
