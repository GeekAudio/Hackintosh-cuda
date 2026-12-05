# CUDASlotInfo

CUDASlotInfo shows the installed NVK CUDA compatibility version in the GPU's
slot value. The login helper reads `cuDriverGetVersion` and uses the SDK's
`nvkCudaEnumeratePciDevices_v1` inventory to match each NVK adapter to a unique
NVIDIA display controller by PCI bus, device and function on segment 0. The
kext adds a continuation line to each matched device's `AAPL,slot-name` and
saves its original value for independent recovery. The LaunchAgent syncs at
login, on SDK path changes, and every five minutes.

Two NVIDIA cards can each show the compatibility version when the NVK
renderer enumerates both with usable compute capabilities and PCI addresses.
With NVIDIA plus Intel integrated graphics or AMD graphics, only the matching
NVIDIA cards receive CUDA version lines. Intel and AMD continue using their
respective graphics drivers. With an older SDK, the helper uses the devices
reported by the bundled inventory library, which uses the SDK's NVK renderer.
The version number comes from the installed SDK. Standard CUDA execution
targets one device per process.

The 1.1.0 display was verified on an RTX 3080 on Intel macOS 26.7.4 with OpenCore
1.0.8. The driver returned `12090`, displayed as `12.9（兼容接口）` in Chinese
System Information. The optional NVIDIA Metal plugin for placing the line
below Metal is maintained with the [NVIDIA macOS driver](https://github.com/GeekAudio/nvidia-macos-driver).

## Build and install

The ZIP includes the OpenCore kext, the login helper and its inventory library.
Use the prebuilt files for installation, or build the kext and helper from
source as described below.

Use the macOS 26.5 or later SDK with Kernel.framework headers, a working
NVIDIA macOS driver, and the installed NVK CUDA SDK. From this directory, run
`bash ./build.sh` to build `build/CUDASlotInfo.kext` and `build/cuda-slot-sync`.
Run the build as the login user to also generate
`build/org.geekaudio.CUDASlotInfo.plist`.

1. Back up the OpenCore configuration and any existing CUDASlotInfo files.
   Copy the kext to `EFI/OC/Kexts` and merge the entry from
   [Kernel-Add.plist](OpenCore/Kernel-Add.plist) into `Kernel → Add`.
   The entry covers x86-64 Darwin 25.5.0–25.99.99. Validate the full
   configuration with its matching OpenCore `ocvalidate`.
2. Copy `User/cuda-slot-sync` and `User/libcuda-slot-inventory.dylib` to
   `~/Library/Application Support/GeekAudio/CUDASlotInfo/`. Put the
   generated LaunchAgent in `~/Library/LaunchAgents/`. To regenerate it
   under the login account, run [make-agent.command](User/make-agent.command)
   or double-click it in Finder. It resolves paths for the current user
   from the [LaunchAgent template](User/org.geekaudio.CUDASlotInfo.plist.in).
3. Reboot and log in. Open System Information → Graphics/Displays and
   refresh the report. The helper reads the SDK through
   `~/Library/Application Support/GeekAudio/NVK-CUDA-SDK/current/bin/libcuda.dylib`.

## Verify and roll back

Run the installed helper with `--probe` to read the PCI address, device ID and
CUDA version of each match, and to check whether the kext service is loaded.
The helper saves per-device results under `Cards` in
`~/Library/Application Support/GeekAudio/CUDASlotInfo/status.plist`.
A card with `Report=matched` appears in the graphics report with its CUDA slot
value.

To roll back, stop the LaunchAgent and restore the saved slot values while the
kext is still loaded:

```sh
launchctl bootout "gui/$(id -u)/org.geekaudio.CUDASlotInfo"
"$HOME/Library/Application Support/GeekAudio/CUDASlotInfo/cuda-slot-sync" --clear
```

Remove the installed CUDASlotInfo files and the corresponding `Kernel → Add`
entry. Restore any replaced files from backup, validate the configuration,
and reboot.

## 简体中文

CUDASlotInfo 在显卡插槽值中显示已安装的 NVK CUDA 兼容接口版本。登录程序调用
`cuDriverGetVersion` 读取版本，通过 SDK 的 `nvkCudaEnumeratePciDevices_v1`
枚举 NVK 设备，再按 PCI 域 0 的总线、设备号和功能号逐卡匹配 NVIDIA 显卡。
kext 给每张唯一匹配的卡在 `AAPL,slot-name` 添加续行，并分别保存原插槽值供恢复。
LaunchAgent 在登录和 SDK 路径变化时同步，并每五分钟检查一次。

如果 NVK 能识别两张 NVIDIA 卡且两张卡都具备所需计算能力和有效 PCI 地址，两张卡
各自显示 CUDA 兼容接口版本。NVIDIA 搭配 Intel 核显或 AMD 显卡时，只有匹配到的
NVIDIA 卡会显示 CUDA 版本。Intel 和 AMD 仍由各自的图形驱动处理。旧 SDK 通过
随包枚举库调用自己的 NVK 渲染器来识别设备。CUDA 版本号始终读取已安装的 SDK。
标准 CUDA 计算仍按每个进程一张卡运行。

1.1.0 的实测环境为 RTX 3080、Intel macOS 26.7.4、OpenCore 1.0.8。驱动返回 `12090`，
中文「系统信息」显示为 `12.9（兼容接口）`。如需将 CUDA 行排到 Metal 下方，
该排版由 [NVIDIA macOS 驱动](https://github.com/GeekAudio/nvidia-macos-driver)的 Metal 插件处理。

### 构建与安装

ZIP 包含 OpenCore kext、登录同步程序和配套枚举库，可直接使用随包文件安装。
也可按下方说明从源码构建 kext 和同步程序。

准备带 Kernel.framework 头文件的 macOS 26.5 或更新 SDK，并确认 NVIDIA 驱动和
NVK CUDA SDK 可用。在当前目录运行 `bash ./build.sh`，生成
`build/CUDASlotInfo.kext` 和 `build/cuda-slot-sync`。用登录账户构建时还会
生成 `build/org.geekaudio.CUDASlotInfo.plist`。

1. 备份 OpenCore 配置和已有的 CUDASlotInfo 文件。复制 kext 到
   `EFI/OC/Kexts`，将 [Kernel-Add.plist](OpenCore/Kernel-Add.plist) 中的条目
   合并到 `Kernel → Add`。该条目适用于 x86-64 Darwin 25.5.0–25.99.99。
   使用与 OpenCore 同版本的 `ocvalidate` 校验完整配置。
2. 将 `User/cuda-slot-sync` 和 `User/libcuda-slot-inventory.dylib` 一同放入
   `~/Library/Application Support/GeekAudio/CUDASlotInfo/`，将生成的
   LaunchAgent 放入 `~/Library/LaunchAgents/`。如需重新生成，可用登录账户
   运行或双击 [make-agent.command](User/make-agent.command)。它按
   [LaunchAgent 模板](User/org.geekaudio.CUDASlotInfo.plist.in)解析当前用户的路径。
3. 重启并登录，打开「系统信息 → 图形卡/显示器」后刷新。同步程序通过
   `~/Library/Application Support/GeekAudio/NVK-CUDA-SDK/current/bin/libcuda.dylib`
   读取当前 SDK。

### 验证与回退

给已安装的同步程序传入 `--probe`，可逐卡查看所匹配的 PCI 地址、设备 ID、
CUDA 版本和 kext 服务状态。
每张卡的同步结果保存在
`~/Library/Application Support/GeekAudio/CUDASlotInfo/status.plist` 的 `Cards` 中，
其中 `Report=matched` 表示系统信息已读到该卡写入的插槽值。

回退时，在 kext 仍加载的情况下执行上方的两个命令，停止 LaunchAgent 并恢复原插槽值。
移除本次安装的 CUDASlotInfo 文件和对应的 `Kernel → Add` 条目。恢复被替换的备份，
校验完整配置后重启。
