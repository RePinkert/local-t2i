# android-t2i

让一台免 Root、不刷机的安卓设备在局域网内作为轻量文生图节点运行，对外提供 OpenAI 兼容 HTTP 接口，并提供配套的客户端/节点 APK 与离线测量管线。

## 测一遍

```powershell
powershell -File scripts\check-all.ps1
```

依次执行 `python scripts/check.py` 与离线单元测试 `python -m pytest -q tests`（274 例，只依赖 Python 标准库，不碰真机）。

## 跑起来

1. **采集设备事实**（插上 USB 并允许调试后，输出 `artifacts\doctor.json`）：

```powershell
powershell -File scripts\doctor.ps1
```

2. **跑完整测量流程（S0 Spike）**：

```powershell
powershell -File scripts\spike.ps1
```

若需要无人值守等待授权后自动运行，或走无线调试配对：

```powershell
powershell -File scripts\autorun.ps1 -Minutes 360 -RunSpike
powershell -File scripts\pair-wireless.ps1 -Pairing <ip:pair_port> -Code <code> -Connect <ip:port>
```

无真机时可用假设备彩排整条编排链路（输出落 `artifacts\rehearsal\`）：

```powershell
powershell -File scripts\rehearse-spike.ps1
```

3. **汇总判定报告**（根据 `src\host\at2i\verdict.py` 生成 `report\spike.md` 与 `report\verdict.json`）：

```powershell
powershell -File scripts\conclude.ps1
```

4. **启动局域网服务（Termux 节点）**：

```powershell
powershell -File scripts\serve-device.ps1 -Host <device_ip> -Token <token>
```

## 权重管理

```powershell
powershell -File scripts\fetch-models.ps1 -Id taesd,lcm-lora-sdv1-5
powershell -File scripts\fetch-models.ps1 -Id sd15-q4-0-gguf
powershell -File scripts\fetch-models.ps1 -Id sd15-q4-0-gguf -LocalPath <path\to\model.gguf>
```

权重来源与校验和定义在 `models\models.manifest.json`，手动导入与远端下载共用同一条 SHA-256 校验路径。

## 构建与安装 APK

客户端 APK（WebView 壳 + 原生输入与相册保存）：

```powershell
powershell -File scripts\build-apk.ps1 -Variant client
powershell -File scripts\install-apk.ps1 -Apk artifacts\at2i-client.apk
```

节点 APK（内置 arm64 `stable-diffusion.cpp` 运行时与前台服务）：

```powershell
git clone --recursive https://github.com/leejet/stable-diffusion.cpp artifacts\sd-src
powershell -File scripts\build-android-runtime.ps1 -Abi arm64-v8a
powershell -File scripts\build-apk.ps1 -Variant node
powershell -File scripts\install-apk.ps1 -Apk artifacts\at2i-node.apk
```

## 目录

```
android-t2i/
  scripts/        工具拉取、权重校验、doctor/spike/conclude、APK 构建与部署脚本
  src/host/at2i/  宿主侧 adb 封装、采集器、像素比对、编排、判定与报表
  src/device/     设备侧脚本与托管界面（index.html）
  src/apk/        安卓客户端与节点 APK 源码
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
- 局域网接口使用令牌鉴权，明文 HTTP 仅限可信内网使用。

项目约定见 [AGENTS.md](AGENTS.md)。
