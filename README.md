# android-t2i

让一台免 Root、不刷机的安卓设备作为单应用离线文生图引擎运行：支持 Hexagon NPU、MediaTek NNAPI W8 Fast DiT 与 Vulkan GPU 执行路径，失败直接报错，不静默回退 CPU；同时对外提供 OpenAI 兼容 HTTP 接口与离线测量管线。

## 测一遍

```powershell
powershell -File scripts\check-all.ps1
```

依次执行 `python scripts/check.py` 与离线单元测试 `python -m pytest -q tests`（461 例，不碰真机；Fast DiT 量化仿真用例使用 numpy，档位逻辑用例需 PATH 内有 node，脚本语法检查在检测到 Git Bash 时执行）。

## 跑起来

1. **构建并安装一体化 APK**（内置 arm64 Hexagon NPU `stable-diffusion.cpp` 运行时、QNN VAE 解码器与 NPU Fast DiT 编译器、前台服务、Web UI、相册保存、系统分享与可选局域网节点切换）：

```powershell
powershell -File scripts\build-apk.ps1
powershell -File scripts\install-apk.ps1 -Apk artifacts\at2i.apk
```

2. **采集设备事实**（插上 USB 并允许调试后，输出 `artifacts\doctor.json`）：

```powershell
powershell -File scripts\doctor.ps1
```

3. **跑完整测量流程（S0 Spike）与汇总判定**：

```powershell
powershell -File scripts\spike.ps1
powershell -File scripts\conclude.ps1
```

无真机时可用假设备彩排整条编排链路（输出落 `artifacts\rehearsal\`）：

```powershell
powershell -File scripts\rehearse-spike.ps1
```

## 权重管理

仅依赖现代 MOSS-Image 权重（已移除 Stable Diffusion 1.5），首次可在应用内一键断点续传下载（约 6.8 GB），或在宿主机预拉取并校验：

```powershell
powershell -File scripts\fetch-models.ps1 -Id moss-image-sft-q4-k-gguf,qwen3-5-9b-iq2-xxs-gguf,flux2-vae-small,moss-image-tokenizer
```

权重来源与 SHA-256 校验和定义在 `models\models.manifest.json`。内置 4 步加速 LoRA（`moss-image-sft-4step-v2-rank1`）致谢 [BakaPotatoLord](https://civitai.red/models/3077665/moss-image-sft-mini-turbo-loras-348-steps?modelVersionId=3507917)（基于 `akhaliq/MOSS-Image-SFT-4-steps` v2.0 的 rank-1 SVD 截断，Apache-2.0），通过 GitHub Releases 自托管镜像分发；本地存在并经 SHA-256 校验通过时，由 `scripts\build-apk.ps1` 在构建期打包入 APK 资产目录（权重本身不入库）。

## 画面比例、像素规模与多引擎执行

- **比例与等像素预算**：支持 `1:1 / 4:3 / 3:4 / 16:9 / 9:16 / 3:2 / 2:3` 比例与实时比例框示意；NPU 提供 `1K 高清` 与 `FHD 全高清`，Vulkan 提供 `512 / 768 / 1024 / FHD / 2K` 档位。出图请求显式携带界面选择，节点回包与成图尺寸都会核对。
- **双引擎**：自动模式按设备能力选择 Hexagon NPU 或 Vulkan GPU；NPU 走 `diffusion=HTP0,te=HTP0` 与独立 QNN VAE，Vulkan 走 ExecuTorch 分片管线。运行时注入 `GGML_HEXAGON_MBUF=1G,1G` 与 `SD_RAM_HEADROOM_MB=640`，并允许调用方用 `hex_env` 覆盖默认值。
- **NPU Fast DiT（W8）**：在具备 MediaTek NNAPI NPU 且存在原始 DiT 权重时，后台构建并缓存 `dit_w8.bin`，以逐 token 激活量化执行 NNAPI int8 linear/attention，支持 LoRA 合并、4 步加速 LoRA 与 8 步加速缓存；否则走原有 Vulkan 路径。
- **素材库与存储**：生成结果只写入应用画廊并附带 sidecar 元数据，支持收藏、复现、删除、系统分享与显式保存到系统相册；可查看与回收设备存储空间。
- **风格模型（LoRA）**：支持系统文件选择器原生导入、逐 LoRA 独立强度、触发词持久化与生成时隐式注入、临时停用与移除；可用底座模型亦支持导入其它 MOSS-Image GGUF，导入时校验架构并提示 W8A16 量化兼容性。
- **不回退 CPU**：`CPU_ALLOWED = false`，失败直接返回错误；另设 diffusion 阶段 CPU 回退看门狗（子进程持续占满多核即中止）与 `VmRSS` / `MemAvailable` 防崩溃保护（安全底线 512 MB），任务状态持久化，异常中断后可一键重试。

## 目录

```
android-t2i/
  scripts/        工具拉取、权重校验、doctor/spike/conclude、APK 构建与部署脚本
  src/host/at2i/  宿主侧 adb 封装、采集器、像素比对、编排、判定与报表
  src/device/     设备侧脚本与托管界面（index.html）
  src/apk/node/   一体化安卓应用源码
  tests/          离线单元测试
  hooks/          pre-commit：静态检查 + 单测
  report/         脚本生成的实测与判定产物
  models/         权重清单（权重文件本身不进版本库）
  tools/          本地工具链（不进版本库）
  artifacts/      运行证据与构建产物（不进版本库）
```

## 边界

- 不 root、不解锁 bootloader、不刷机、不装系统服务、不做开机自启。
- 设备端服务只在前台会话或显式前台服务中运行，停止即退出。
- 局域网接口明文 HTTP 仅限可信内网使用。

项目约定见 [AGENTS.md](AGENTS.md)。当前版本 `3.3.0`（versionCode 19），变更见 [report/release-3.3.0.md](report/release-3.3.0.md)。
