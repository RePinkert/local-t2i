# android-t2i

让一台安卓设备在局域网里当文生图节点：模型跑在设备上，局域网内任何客户端用 OpenAI 兼容接口调它。

当前是**试验品**，只解决一件事：搞清楚「无 Root、不刷机的普通安卓机，能不能稳定跑轻量文生图，跑多快，跑不跑得动内存」。所以这个仓库先是一台**量尺**，不是产品。

## 一条测一遍

```powershell
powershell -File scripts\check-all.ps1
```

先跑静态检查（零注释、只许 README/AGENTS 两个文档），再跑单元测试（245 例，全部离线，不碰设备）。测试只用 Python 标准库，不需要 numpy 或 pillow。

## 一条跑起来

```powershell
powershell -File scripts\doctor.ps1
```

插上 USB、打开 USB 调试、在平板上点「允许」之后，这条命令会把设备事实写成 `artifacts\doctor.json`：SoC、GPU 渲染串、内存、可用存储、电池温度、Termux 是否已装、进程被杀记录。

设备上跑模型的完整流程（S0 Spike）：

```powershell
powershell -File scripts\spike.ps1
```

它会依次做：Termux 安装 → 依赖安装 → sd.cpp 源码编译 → 推权重 → CPU 基线出图 → 拉回图片做像素比对 → Vulkan 判定 → 热节流与后台存活取证。每一段的结果落到 `artifacts\spike\`，跑完出一张结论表。

没人盯着也能跑：插上线、平板上点一次「允许 USB 调试」之后

```powershell
powershell -File scripts\autorun.ps1 -Minutes 360 -RunSpike
```

它会一直等授权，一授权就自动把上面那条流程跑完。

USB 弹窗一直不出（比如平板在息屏），可以走无线调试：平板「开发者选项 → 无线调试」里能看到**配对地址与配对码**，以及**连接地址与连接码**，把配对地址和 6 位配对码给我（或自己跑）：

```powershell
powershell -File scripts\pair-wireless.ps1 -Pairing 192.168.1.23:37000 -Code 123456 -Connect 192.168.1.23:41234
```

接上之后上面的流程照跑，差别只是链路从 USB 换成 WiFi。注意这台机器的 PC 只有有线网（`100.77.194.220/13`，WLAN 断开），平板要能回连到这个地址才配得上；否则还是得靠 USB。

手上没有手机也能彩排整条链路——用一台假安卓把编排跑通，连结论一起出：

```powershell
powershell -File scripts\rehearse-spike.ps1
```

它跑完会把 `report\spike.md` 与 `report\verdict.json` 写在彩排目录里（`artifacts\rehearsal\`），不碰真机的那份。

跑完出结论（表 + 判定），落在 `report\`，这两个文件是交付物，进版本库：

```powershell
powershell -File scripts\conclude.ps1
```

`report\spike.md` 是实测表，`report\verdict.json` 是判定：后端取 cpu 还是 vulkan、载体取 termux 还是 apk、设备端到底可不可行。判定规则写在代码里（`src\host\at2i\verdict.py`），不靠人读文档判断。

## 装到设备上用

```powershell
powershell -File scripts\build-apk.ps1 -Variant client
powershell -File scripts\install-apk.ps1 -Apk artifacts\at2i-client.apk
```

装出来的 `文生图` 是一个单屏 app：上面是节点地址与提示词，一个「出图」按钮，出图后就地显示，底部「保存当前图片到相册」把图写进系统相册（`Pictures/at2i`）。节点地址填 `192.168.1.20:8081`；同一个设备上跑节点就填 `127.0.0.1:8081`。也可以在地址后面接令牌：`192.168.1.20:8081?token=xxx`。

界面本体是节点自己托管的一份 HTML（`src\device\index.html`），浏览器直接打开节点地址也能用；app 只是把它放进 WebView，再加两个原生输入框和相册保存。

## 节点 APK（设备自己就是节点）

```powershell
git clone --recursive https://github.com/leejet/stable-diffusion.cpp artifacts\sd-src
powershell -File scripts\build-android-runtime.ps1 -Abi arm64-v8a
powershell -File scripts\build-apk.ps1 -Variant node
powershell -File scripts\install-apk.ps1 -Apk artifacts\at2i-node.apk
```

APK 不进版本库（产物不进仓库 ✓✓），所以新机器上要先跑一遍上面这几条 ✓✓：拉 sd.cpp（含 ggml 子模块 ✓✓）→ NDK 交叉编译 arm64 运行时 → 打包 → 装上 ✓✓。

这个 APK 里带着 sd.cpp 的 arm64 运行时 ✓，装上就是一台节点 ✓：前台服务监听 8082 ✓，界面在 `http://<设备>:8082/` ✓，首次点「准备模型」从 Hugging Face 下权重（1.7 GB）✓，之后局域网里任何客户端都能调它 ✓。

实测（小米 Pad 8 Pro ✓✓）：模型下完校验通过 ✓✓，出图 **37.6 秒**（采样 33.8 秒 ✓✓），`POST /v1/images/generations` 返 HTTP 200 ✓✓，图 468 900 字节 PNG ✓✓。

两个 APK 都装上之后：客户端自己会找到节点 ✓（先探 `127.0.0.1:8082` ✓✓，再探 `8081` ✓✓，再找局域网广播应答的 ✓✓），**不用手填地址** ✓✓。

## 局域网里用起来

设备侧服务（Termux 里的 `serve.py`）在设备上监听，局域网里任何客户端都能调：

```powershell
powershell -File scripts\serve-device.ps1 -Host 100.78.146.50 -Token YOUR-TOKEN
```

## 已经量到的东西

| 项 | 值 | 来源 |
| --- | --- | --- |
| 主机 CPU 参考 | 4 步 / 512x512 / LCM-LoRA / TAESD = 3.18 s/step，采样 13.4 s，总 15.6 s | `artifacts\host\host-ref.log` |
| 主机峰值内存 | UNet 参数 1.40 GB + 计算缓冲 126 MB + clip 235 MB | 同上 |
| 权重 | SD1.5-Q4_0 GGUF 1.67 GB（自带文本编码器，无需单独 clip）+ TAESD 9.3 MB + LCM-LoRA 128 MB | `models\models.manifest.json` |
| 设备 | 小米 Pad 8 Pro（骁龙 8 Elite SM8750P / Adreno 830 / Android 17 / 8 核 / 统一内存） | `artifacts\spike\doctor.json` |
| 设备 CPU 出图 | 4 步 / 512x512 = **39.56 s/step**，sd-cli 实测 RSS 1.75 GB 与 1.87 GB | `artifacts\spike\device-ref.log` |
| 像素一致性 | 设备与主机同 seed 同 prompt 的图 **MAE 0.0061**（阈值 0.0078） | `artifacts\spike\summary.json` |
| 热节流 | 连续 10 张，单图 25.6 s 升到 29.0 s，电池 **38.7 升到 39.6 摄氏度** | `artifacts\spike\thermal.log`、`thermal-temp.json` |
| Vulkan | **不可用**：`createComputePipeline: ErrorUnknown`（驱动编不出 ggml 的 f16 matvec 着色器，四组逃生开关全试过） | `artifacts\spike\vulkan-ref.log` |
| 后台存活 | 切到后台后生成继续跑完，退出记录里**没有一次系统杀进程**（全是重装造成的 `PACKAGE UPDATED`） | `artifacts\spike\summary.json` |
| 局域网 | PC 经 mesh 直接访问平板上的 HTTP 服务（HTTP 200） | `artifacts\spike\summary.json` |

结论：**载体用 Termux（run-as 驱动，不需要 APK 工具链），后端用 CPU（这台机器的 GPU 驱动不行），局域网触发成立**。

## 权重

```powershell
powershell -File scripts\fetch-models.ps1 -Id taesd,lcm-lora-sdv1-5
powershell -File scripts\fetch-models.ps1 -Id sd15-q4-0-gguf
powershell -File scripts\fetch-models.ps1 -Id sd15-q4-0-gguf -LocalPath D:\weights\my.gguf
```

第一条从 Hugging Face 下载，第二条同，第三条是手动导入：本地已有权重就按本地文件走，脚本照样校验 SHA-256。权重不进版本库，来源与许可记在 `models\models.manifest.json`。

## 目录

```
android-t2i/
  scripts/        fetch-tools / fetch-models / doctor / spike / autorun / adb / conclude / check-all / build-apk / install-apk / serve-device / sync-gallery
  src/host/at2i/  adb 封装、doctor 采集器、像素比对、编排、判定、报表、HTTP 客户端
  src/device/     设备侧脚本与界面（Termux 里跑）
  src/apk/        安卓 app 源码（java + manifest + res）
  tests/          单元测试
  hooks/          pre-commit：静态检查 + 测试
  report/         实测结论（脚本生成的交付物，进版本库）
  models/         权重与清单（权重本身不进版本库）
  tools/          platform-tools、sd.cpp 二进制、Termux 安装包（不进版本库）
  artifacts/      运行证据：日志、图片、doctor.json、spike 原始数据（不进版本库）
```

## 边界

- 不 root、不解锁 bootloader、不刷机、不装系统服务、不做开机自启。
- 设备端服务只在前台会话里活着，用户关闭即结束。
- 局域网接口要带 USB 期发放的 token；这是试验期取舍，明文 HTTP 仅限家庭内网。
- APK 路线在 S0 判定出「Termux 不可行」之前不许安装工具链。
- 主机 adb 密钥固定在 `artifacts\adbhome\.android\adbkey`（这台机器上 adb 写不进 `%USERPROFILE%\.android`），换密钥就要用户重新授权平板。

细节见 [AGENTS.md](AGENTS.md)。
