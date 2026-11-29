# android-t2i 项目约定

根级约定见 `../AGENTS.md`。本文件只写"做这个项目的人必须知道什么"——规则、硬约束、判据。调查过程、踩坑时间线、逐轮实测数字都在 `report/spike.md`。

## 设备侧红线

- 不 root、不解锁 bootloader、不刷机、不装系统服务、不做开机自启。代码里出现 `su`、`adb root`、`magisk`、`fastboot flash`、`BOOT_COMPLETED`、`pm enable`、`termux-boot` 即视为违规。
- `termux-wake-lock` 只允许在 serving 态调用，且必须与 `termux-wake-unlock` 成对出现；停止路径必须收尾。
- 设备端不探测 USB 状态（无权限且不可信）。「插着线才算设置期」靠拓扑隔离：setup 只绑回环，宿主用 `adb forward` 打通，宿主侧要求 adb serial 不含冒号（无线调试一律拒绝，除非显式开逃生阀）。

## 采集上下文

- 每条设备事实都要带采集域标记：`shell`（adb shell）或 `app`（设备应用进程内）。shell 测出的结论不能冒充 Termux 里的结论，缺 `ctx` 会让 doctor 的 schema 变红。
- 峰值内存用 `time -v` 的 Maximum RSS 或 `/proc/<pid>/status` 的 `VmHWM`，不用 `dumpsys meminfo` 的瞬时快照。
- 温度从宿主侧 `dumpsys battery` 取，不让应用读 `/sys/class/thermal`。
- 验证结论只认进程表、端口、HTTP 响应与像素统计，截图不算证据。

## 权重

- 权重只经 `models\models.manifest.json` 引用，源码里不写具体权重文件名，不写死 URL。
- 权重与 `tools/`、`artifacts/` 一律不进版本库；`.gitignore` 挡产物。
- 手动导入与远端下载走同一条校验路径，SHA-256 不过就拒。
- 每个下载条目要有自己的固定目标文件，不能跟着当前选中的模型走（`checkpointQ4()` / `checkpointQ8()`）。
- 产物一律写项目目录内，不写 `%TEMP%`：这台机器上 `%TEMP%` 对部分可执行文件不可写（`sd-cli.exe` 存图失败返回 1，`adb keygen` 也 Permission denied）。设备侧同理，一律落 `$HOME/.local/at2i` 内。
- 别信文件名，信张量统计：用 `scripts/gguf-types.py` 只取 GGUF 头部列出类型，取名带 `Q8_0` 实际混着 f16/q4_0 的模型遇到过不止一次。

## 工具链

- adb 一律用 `tools\platform-tools\adb.exe` 绝对路径，不吃 PATH；PowerShell 侧走 `scripts\adb.ps1`，Python 侧走 `at2i\adb.py`。
- 主机密钥固定在 `artifacts\adbhome\.android\adbkey`，由 `ADB_VENDOR_KEYS` 指过去（变量名没有 `ANDROID_` 前缀那个）。平板若已信任别的工具，用 `scripts\adopt-browser-key.py` / `scripts\adopt-adb-key.ps1` 把密钥领养进项目目录。`adb.exe` 写不进 `%USERPROFILE%\.android`，会退化成临时密钥，平板点完「允许」也会在服务重启后失效；换密钥等于让用户重新授权。
- 不要频繁重启 adb 服务：「允许 USB 调试」默认只对本次连接有效。看门狗重启间隔不短于 20 分钟（`scripts\autorun.ps1` 的 `RestartMinutes`），所有 adb 调用都要带超时。
- APK 只做「壳」（界面、地址、提示词、相册保存），出图在 Termux 里跑。工具链固定在 `tools\apk`（Temurin JDK 17 + build-tools 34 + platform 35），**不用 Gradle**：`aapt2 compile/link` → `javac` → `d8` → `zipalign` → `apksigner`。
- 签名密钥固定在 `artifacts\keystore\debug.keystore`：重生密钥会让已装 app 变 `INSTALL_FAILED_UPDATE_INCOMPATIBLE`。
- `javac` 要 `-encoding UTF-8`，且不能写 lambda（`-bootclasspath android.jar` 里没有 LambdaMetafactory），用匿名内部类。
- `input text` 喂不进 WebView 的 `textarea`：app 用原生 EditText，再 `evaluateJavascript` 喂给页面（页面暴露 `window.at2iRun(text)`）。
- 打包 APK 前先删旧 SO 条目并校验字节数：zip 是 Update 模式，上一次的 `lib/arm64-v8a/libat2isd.so` 会留在包里，装上去的是旧运行时。
- `LD_LIBRARY_PATH` 里不能放 `/vendor/lib64`：厂商 libc++.so 会抢走系统的，导致 `CANNOT LINK EXECUTABLE`。

## 设备侧怎么被驱动

- Termux 0.118.3 不接受外部命令注入：`RunCommandService` 报 `Requires permission com.termux.permission.RUN_COMMAND`，广播会被静默丢弃，`RunActivity` 在这个版本不存在。
- 驱动方式是 `run-as com.termux`（GitHub debug 版才有）：`run-as com.termux sh -c` 起 nohup，再用 out 目录的 started 标记确认真的起来了。
- `run-as` 会把主机环境变量注入设备 shell（HOME 变成 `C:\Users\...`），所以设备脚本不能依赖 HOME/PREFIX：开头自己探测 `/data/data/com.termux/files/home` 与 `files/usr/bin`，探测不到就退到 `HOME/.local/at2i`。
- HyperOS 安装门禁：`settings put global adb_install_need_confirm 0` 与 `settings put secure install_via_usb 1` 两个都设上，否则 `INSTALL_FAILED_USER_RESTRICTED`。
- 二进制不能走 adb shell 的 stdin（1.7 GB 只落地几十 KB，纯截断）：走 `adb push` 到 `/data/local/tmp`，`chmod 644`，再 `run-as` cp 进私有目录并删暂存。只有小文本脚本才用 `cat` 走 stdin。

## 内存包络

- 模型加载必须带 `--mmap`：权重进可回收 page cache。不带时 MOSS 加载期 MemAvailable 每秒崩 5 GB 并被 lmkd 秒杀。node 与所有基准脚本一律带（lint 守着）。
- app 域（run-as）不能 exec `/data/local/tmp` 的二进制（W^X + SELinux），写也被拒。实验只能在 shell 域跑，app 侧运行时只能走 `nativeLibraryDir`。
- shell 域的进程是 lmkd 的头号收割对象：同配置 app 能活、shell 先死。基准被杀不等于配置不可行。
- bf16 大权重（10 GB 级）的重活会把内核跑 panic（已 6 次，`system_is_deadlocked_on_memory`）：运行前必须 1 步冒烟 + 护栏（纪律见 `artifacts/tmp/guard.sh`）。
- `--lora-apply-mode immediately` + `--mmap` 是钉内存炸弹：`writable_mmap` 触发 `device_mmbuffers`，把权重钉成不可回收的驱动内存 → UMA 死锁 → panic。分片实验一律不带 lora-immediate。
- panic 会把在写的文件撕成 NUL 字节：nohup 日志变全 0 说明设备刚崩过，先查 `uptime` 再查脚本逻辑。
- Vulkan 报的 `free` 显存是谎言（报 15440 MiB，物理只有 11.6 GB）：`--max-vram` 钳住预算，否则 auto-fit 过度承诺 → panic。

## 网络与 USB

- PC 只有有线网（`100.77.194.220/13`，CGNAT/overlay 段），WLAN 断开；平板在它自己的 WiFi 上，两者默认不同网段。「局域网内触发」要从平板那一侧验证。
- 无线调试配对只在平板能访问到 PC 的 `100.x` 地址时成立，否则 USB 是唯一可靠链路，授权只能由人在平板上点。
- 这台机器上的进程打不开 USB 设备句柄（`Error [5]: 拒绝访问`），所以没有 transport，授权弹窗永远不出现。用户的玩机工具能连上，它自带的 adb 服务在 `127.0.0.1:5037`。
- 所以脚本以 adb **客户端**身份工作，连别人起的 5037；不要在 5037 上抢着起自己的服务。`scripts\wait-and-spike.ps1` 就干这个。
- 平板插在 Genesys 通用 hub 上（`Port_#0002.Hub_#0002`）；排查握手问题时改插主板直连口。MTP/ADB 都在枚举（`WINUSB`），线没问题。

## GPU 结论（不是过程）

- 只有 q4_0 权重能在这块 Adreno 830 上过 conv：GGUF 里 conv 权重天生是 f16，f16 权重建不出 matvec 管线，纯 f32 权重会让驱动丢设备。
- shell 里不限用 `unpack8`：Adreno 830 驱动会把它编错，量化反量化全部漂移。`mul_mm_funcs.glsl` 一律手写移位（`mm_unpack8`），`tests/test_vulkan_shaders.py` 守着。
- 量化权重 × f32 激活的 matmul 默认走 f16 累加，在这块 GPU 上是坏的；`GGML_VK_NO_F16ACC=1` 精度好 16~20 倍，app 的 GPU 路径已带上。
- `--conv-direct on` 在 512 px 会 device lost，GPU 基准用 `--conv-direct off`。
- MOSS 的 GPU 路径与 CPU 一样快但不更快（量化内核 64~67 GFLOPS < CPU 94~102），所以节点强制 MOSS 走 CPU；用户选 Vulkan 也不会崩。
- 这台设备没有 cooperative matrix 扩展，大矩阵只靠标量内核——GPU 赢不了 8 核 CPU 是架构天花板，不是调优问题。
- GPU 出的图有三层保护（UNet 输出范围 / 缩放前后标准差之比 < 0.6 / 颜色数 < 2000），任一触发就换 CPU 重跑，回退时去掉 `--type`、`--conv-direct`、`--flash-attn`、`--lora-apply-mode`。
- NPU 路线本机做不了（需要 Linux x86_64 主机 + QAIRT SDK + 重新导出模型），可行性已被同款 SoC 的现成案例证明，但工作量比 Vulkan 大一个量级。

## 像素判据

- 同 seed 同 prompt 的两次输出用容差比，不比字节：MAE ≤ 2/255 或 PSNR ≥ 35 dB 算通过。
- 换 prompt 的两张图必须明显不同；全黑/全灰/单色一律不算出图成功。
- 低精度路线的质量下限是 Q4_K：Q2_K 在 CPU 与 GPU 上都出平蓝纹理，时间数据有效但产物不可用。

## 跑起来

- 静态检查：`python scripts/check.py`；测试：`python -m pytest -q tests`（274 例，离线，不碰设备）。hooks/pre-commit 两条都跑。
- 判定规则在 `src/host/at2i/verdict.py`（`--bench report/bench.json`），汇总用 `scripts/bench-report.py`。
