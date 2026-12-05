# android-t2i

让一台免 Root、不刷机的安卓设备作为单应用离线文生图引擎运行，优先使用 ARM SoC GPU（Vulkan + 按层分片加载）渲染现代 MOSS-Image 模型，同时对外提供 OpenAI 兼容 HTTP 接口与离线测量管线。

## 测一遍

```powershell
powershell -File scripts\check-all.ps1
```

依次执行 `python scripts/check.py` 与离线单元测试 `python -m pytest -q tests`（273 例，只依赖 Python 标准库，不碰真机）。

## 跑起来

1. **构建并安装一体化 APK**（内置 arm64 Vulkan `stable-diffusion.cpp` 运行时、前台服务、Web UI、相册保存、系统分享与可选局域网节点切换）：

```powershell
powershell -File scripts\build-apk.ps1 -Runtime vulkan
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

权重来源与 SHA-256 校验和定义在 `models\models.manifest.json`。

## 画面比例、FHD 像素规模与 GPU 分片加载

- **比例与等像素预算**：支持 `1:1 / 4:3 / 3:4 / 16:9 / 9:16 / 3:2 / 2:3` 比例与实时比例框示意，提供 `1K 高清 (1.05 MP)`、`FHD 全高清 (2.07 MP)`、`2K 超清 (3.69 MP)` 三档等像素规模（已移除低精度预览档），大尺寸自动启用 `--vae-tiling`；进度条实时显示预计完成时间。
- **GPU 分片与加速策略**：默认 `Vulkan0-sharded`（自适应 `1.5 / 2.0 / 3.0 GiB` 分片显存预算）+ `DiT 缓存加速 (EasyCache)` + 多核线程（`-t`），并支持切换 `极速单路 (CFG 1.0)` 及自动加载 `models/loras/` 下的社区 MOSS Turbo LoRA。
- **防 OOM 与中断恢复**：运行时每 2 秒监控 `VmRSS` 与 `MemAvailable`（安全底线 1500 MB），持久化任务状态，断连后自动重连并在异常中断或内存保护触发后提供一键降档重试。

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

项目约定见 [AGENTS.md](AGENTS.md)。