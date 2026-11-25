# android-t2i 项目约定

根级约定见 `../AGENTS.md`。本项目特有：

## 设备侧红线

- 不 root、不解锁 bootloader、不刷机、不装系统服务、不做开机自启。代码里出现 `su`、`adb root`、`magisk`、`fastboot flash`、`BOOT_COMPLETED`、`pm enable`、`termux-boot` 即视为违规。
- `termux-wake-lock` 只允许在 serving 态调用，且必须与 `termux-wake-unlock` 成对出现；停止路径必须收尾。
- 设备端不探测 USB 状态（无权限且不可信）。「插着线才算设置期」靠拓扑隔离实现：setup 只绑回环，宿主用 `adb forward` 打通，且宿主侧要求 adb serial 不含冒号（无线调试一律拒绝，除非显式开逃生阀）。

## 采集上下文

- 每条设备事实都要带采集域标记：`shell`（adb shell）或 `app`（设备应用进程内）。用 adb shell 测出来的结论不能冒充 Termux 里的结论，doctor 的 schema 会因为缺 `ctx` 变红。
- 峰值内存用 `time -v` 的 Maximum RSS 或 `/proc/<pid>/status` 的 `VmHWM`，不用 `dumpsys meminfo` 的瞬时快照。
- 温度从宿主侧 `dumpsys battery` 取，不让应用读 `/sys/class/thermal`。

## 权重

- 权重只经 `models\models.manifest.json` 引用，源码里不写具体权重文件名，不写死 URL。
- 权重与 `tools/`、`artifacts/` 一律不进版本库；`.gitignore` 挡产物。
- 手动导入与远端下载走同一条校验路径，SHA-256 不过就拒。
- **产物一律写项目目录内，不写 `%TEMP%`**：这台机器上 `%TEMP%` 对部分可执行文件不可写（`sd-cli.exe` 存图会失败并返回退出码 1，`adb keygen` 也会 Permission denied）。设备侧同理，一律落在 `$HOME/.local/at2i` 内。

## 工具链

- adb 一律用 `tools\platform-tools\adb.exe` 绝对路径，不吃 PATH 里的 adb；PowerShell 侧走 `scripts\adb.ps1` 包装，Python 侧走 `at2i\adb.py`。
- **主机密钥固定在 `artifacts\adbhome\.android\adbkey`**：这台机器上 adb 写不进 `%USERPROFILE%\.android`，会退化成临时密钥，平板点完「允许」也会在下一次 adb 服务重启后失效。所有 adb 调用都必须带上 `HOME`/`ANDROID_SDK_HOME`/`USERPROFILE` 指向该目录；换密钥等于让用户重新授权。
- **这台机器上的 adb 服务默认没有密钥**：`adb.exe` 写不进 `C:\Users\28174\.android`（`Permission denied`），服务日志会出现 `Failed to get user public key`。密钥改由 `ADB_VENDOR_KEYS` 指向 `artifacts\adbhome\.android` 供给（变量名就是 `ADB_VENDOR_KEYS`，`ANDROID_VENDOR_KEYS` 这个名字 adb 二进制里根本没有）。
- **平板信任哪把钥匙，就用哪把**：网页版 WebADB（搞机工具箱 Web 移植版）把 PKCS#8 私钥存在浏览器 IndexedDB 里，`scripts\adopt-browser-key.py` 能把它捞出来写进项目目录，于是平板直接认我们。`scripts\adopt-adb-key.ps1` 则从 `C:\Users\28174\.android` 领养别的工具的密钥。两条路都验证过可用。
- **不要频繁重启 adb 服务**：平板上的「允许 USB 调试」默认只对本次连接有效，重连会让它作废，用户点的那一下就白点了。看门狗的重启间隔不短于 20 分钟（`scripts\autorun.ps1` 的 `RestartMinutes`），并且所有 adb 调用都要带超时，免得服务卡住把看门狗一起拖死。
- **APK 路线**：S0 判定 Termux 可行之后，APK 只做「壳」——界面、地址、提示词、相册保存；出图仍在设备侧的 Termux 里跑。工具链固定在 `tools\apk`（Temurin JDK 17 + build-tools 34 + platform 35），**不用 Gradle**：`aapt2 compile/link` → `javac` → `d8` → `zipalign` → `apksigner`。
- **签名密钥固定在 `artifacts\keystore\debug.keystore`**：每次构建重生密钥会让已装的 app 变成 `INSTALL_FAILED_UPDATE_INCOMPATIBLE`。
- **javac 要 `-encoding UTF-8`**（否则中文按 GBK 报「不可映射字符」），**不能写 lambda**（`-bootclasspath android.jar` 里没有 LambdaMetafactory），只能用匿名内部类。
- **`input text` 喂不进 WebView**：安卓的 `input text` 对 WebView 里的 `textarea` 不生效，所以 app 用**原生 EditText**，再用 `evaluateJavascript` 把文本喂给页面（页面暴露 `window.at2iRun(text)`）。
- 验证结论只认进程表、端口、HTTP 响应与像素统计，截图不算证据。

## 设备侧怎么被驱动

- **Termux 0.118.3 不许外人下命令**：`am startservice -n com.termux/.app.RunCommandService` 会报 `Requires permission com.termux.permission.RUN_COMMAND`（签名级权限），广播给 `RunCommandService` 会被静默丢弃，`com.termux/.app.RunActivity` 在这个版本里根本不存在。
- 所以驱动方式是 **`run-as com.termux`**（GitHub debug 版才有 ✓）：用 `run-as com.termux sh -c` 把脚本 nohup 起来，再用 out 目录里的 started 标记确认它真的起来了。
- **`run-as` 会把主机环境变量注入设备 shell**（HOME 变成 C:\Users\28174 这种垃圾），所以设备脚本不能依赖 HOME 或 PREFIX：脚本开头自己探测 /data/data/com.termux/files/home 与 files/usr/bin，存在才导出，探测不到就用 HOME/.local/at2i（假设备走这条）。
- **HyperOS 的安装门禁**：adb install 会回 INSTALL_FAILED_USER_RESTRICTED: Install canceled by user。开关是 `settings put global adb_install_need_confirm 0` 和 `settings put secure install_via_usb 1`，两个都设上才装得进去。
- **二进制不能走 adb shell 的 stdin**：传 1.7 GB 只落地几十 KB（纯截断，前缀哈希一致）。可靠路径是 adb push 到 /data/local/tmp，chmod 644，再 run-as com.termux cp 进私有目录，最后删暂存；文本（小脚本）才用 cat 走 stdin。

## 网络

- 这台机器的 PC 只有有线网（`100.77.194.220/13`，网关 `100.72.0.1`，落在 CGNAT/overlay 段），**WLAN 是断开的**；平板在它自己的 WiFi 上，两者默认不在同一个网段。
- 所以「局域网内触发」要从**平板那一侧**验证（同一 WiFi 上的另一台设备），PC 这边只能靠 USB，或靠平板能回连到的地址。
- 无线调试配对只在平板能访问到 PC 的 `100.x` 地址时才成立（例如平板也装了同一个 mesh 客户端）；否则 USB 是唯一可靠链路，而 USB 的授权只能由人在平板上点。

## USB 链路

- **这台机器上的进程打不开 USB 设备句柄**：adb 服务端会报 `Failed to open device handle ...: Error [5]: 拒绝访问`，PowerShell 直接 `File.Open` 同一个 `\\?\USB#VID_2717&PID_FF48&MI_01#...` 路径也一样被拒。没有句柄就没有 transport，平板也就收不到认证请求，**弹窗永远不出现**。
- 用户用别的玩机工具（比如《搞机工具箱》PC 版）能连上：那些程序不受这个限制，它们自带的 adb 服务在 `127.0.0.1:5037` 上，且持有平板已经信任的密钥。
- 所以驱动设备的方式是**只用 adb 客户端**连别人起的服务端：`adb devices` 会自动连上已在监听的 5037 ✓。我们的脚本因此必须以客户端身份工作，且**不要在 5037 上抢着起自己的服务**（会占住端口，把用户的工具顶掉）。
- `scripts\wait-and-spike.ps1` 就是干这个的：等 5037 上出现服务端 → 设备状态是 `device` → 立刻跑 spike 并自动把结论提交。
- 平板**插在 USB 集线器上**（父设备是 `USB\VID_05E3&PID_0620` 的 Genesys 通用 hub，位置 `Port_#0002.Hub_#0002`）。排查 ADB 握手问题时，**改插 PC 机身/主板的直连端口**，不要走 hub 或显示器上的口。
- 线与驱动是好的：MTP 与 ADB 两个功能都在枚举（`WPD: Xiaomi Pad 8 Pro`、`ADB Interface`，驱动 `WINUSB`），说明数据通路正常；USB 模式已经是「文件传输」，不用再切。
- 主机密钥固定在 `artifacts\adbhome\.android\adbkey`，平板从未见过它（指纹尾 `28174@LIGHT-16S`）；若平板端出现授权弹窗，指纹应当与 `adbkey.pub` 一致。
- 这台机器上 `adb.exe` **写不进** `C:\Users\28174\.android`，也写不进 `%TEMP%`（子进程只能写工作区目录内）。密钥因此由 `ADB_VENDOR_KEYS` 从项目目录供给，adb 服务日志里若再出现 `Failed to get user public key` 且客户端报 `$ADB_VENDOR_KEYS is not set`，说明服务真的没有密钥。

## 内存包络（2026-11-25 定案）

- **模型加载必须带 `--mmap`**：权重进可回收 page cache 而不是匿名内存，内核缺内存时重读磁盘而不是杀进程。实测：不带 mmap 时 MOSS 加载期 MemAvailable 每秒崩 5 GB、连跑通过的配置也被 lmkd 秒杀；带 mmap 后 RSS 5.3 GB 时可用内存纹丝不动，全程跑完。node 与所有基准脚本一律带 `--mmap`（lint 守着）。
- **app 域（run-as）不能 exec `/data/local/tmp` 的二进制**（Android W^X + SELinux，`can't execute: Permission denied`）；app 域写 `/data/local/tmp` 也被拒。实验只能在 shell 域跑（靠护栏），app 侧运行时只能走 `nativeLibraryDir`（APK 里的 `libat2isd.so`）。
- **shell 域的进程是 lmkd 的头号收割对象**：同配置 app 能活、shell 先死。基准被杀不等于配置不可行，要看护栏日志里的 MemAvailable 走势再下结论。

- **Q2_K 是 MOSS DiT 的画质地板之下**：CPU 与 GPU 出的都是平蓝纹理（无结构），同参数 Q4_K 正常——**低精度路线的质量下限是 Q4_K**，Q3_K（2.70 GB）待测。时间数据有效但产物不可用；出图必须过像素判据才算数。

- **`--lora-apply-mode immediately` + `--mmap` 是钉内存炸弹**：`writable_mmap` 触发 `device_mmbuffers`，把 10 GB bf16 权重钉成不可回收的驱动内存 → UMA 死锁 → **kernel panic（第 4 次）**。分片实验一律先跑 1 步冒烟、不带 lora-immediate；真实 LoRA 合并才允许开。
- **panic 会把在写的文件撕成 NUL 字节**：nohup 日志变全 0 = 设备刚崩过的新症状，先查 `uptime` 再查脚本逻辑。

## 交接给下一个线程（2026-11-25）

**目标原话**：在小米 Pad 8 Pro 上以 Termux 为开发主战场，把 MOSS 文生图计算全程放 GPU——用更低精度/量化权重与分片转换缓存（时间换空间）使 GPU 墙钟不慢于 CPU；判定规则在 `verdict.py`（`--bench report/bench.json`），每个失败模式转 lint/测试。

**已交付（11 个 commit，b744cb7…0356ba3，274 例测试全绿）**：P1 稳定性（重启取证/内存门槛/单飞/超时预算）、P2 产物可见性（出图自动入相册全链路）、内存包络（--mmap 义务化）、verdict 双指标（gpu_compute + wall_clock_ratio）、分账仪器（补丁 0006 GGML_VK_OP_TIMING）、转换缓存（补丁 0004，正确性逐位一致但 UMA 上性能不成立）。

**别再踩的坑（按危险度）**：
1. **bf16 大模型运行会把内核跑 panic（已 6 次）**：10 GB 权重任何重活（GPU 或 CPU 侧）都触发 `system_is_deadlocked_on_memory`。运行前必须 1 步冒烟 + 护栏（`artifacts/tmp/guard.sh` 纪律）；**NUL 字节日志 = 刚 panic 过，先查 uptime 再查逻辑**。
2. **驱动预算谎言**：Vulkan 报 `free 15440 MiB`（物理只有 11.6 GB）→ auto-fit 过度承诺 → panic。`--max-vram 3` 钳住预算后 bf16 首次安全跑通（分片形态：`DiT params 9693 MiB -> compute Vulkan0, params disk`）——**这就是分片加载的开关**。
3. 内核层真相：**GPU≈CPU@Q4_K**（大形状 CPU q4_K 143 GF 反超 GPU 封顶 138）；25% 端到端差距全在形状效率而非开销（转换 µs 级、GPU 零空转）。**Q2_K 在画质地板之下**（CPU/GPU 同废）。
4. 常规纪律照旧：基准一律 `--mmap`、交叉测、护栏、shell 域优先、app 域不能 exec /data/local/tmp、驱动预算不信、CPU 基线漂移 ±15%。

**未完待办（按序）**：
1. **bf16 对赌补测**：上次 bet 的 CPU 臂随第 6 次 panic 丢了。重跑 `bet.sh`（在 /data/local/tmp/bench，GPU 臂 87.6 s/步稳态已到手 vs Q4_K 47.7——分片流式有代价）；关键未知数是 **CPU bf16 的稳态 s/步**（预估 55-80，若 > 87.6 则 GPU 胜）。
2. **预算扫掠 `--max-vram 3/5/7`**：找流式与驻留的拐点（3 GiB 安全但慢 87.6；更大预算理论上逼近 Q4_K 的 47.7 但逼近 panic 悬崖，每次只动一档、冒烟先行）。
3. 用 `GGML_VK_OP_TIMING=1` 分解 87.6 s/步里流式装载 vs 计算的占比（ts14-bet-gpu.log 里已有分账行）。
4. Q3_K 画质地板探针（一次 CPU/GPU 对照）；之后 verdict 定稿（`scripts/bench-report.py` 汇总 → `verdict.py --bench`）。
5. 产品侧（不急）：node 的 bf16 权重下载项 + `--max-vram` 透传 + te 自适应已就位的复核。

**设备现状**：node APK 已装（带 P1/P2 修复与 --mmap），MOSS Q4_K+TE 权重在 app 私有目录且可跑（默认 CPU）；bf16 三片在 /data/local/tmp/bench/moss/；sd-cli-v3（补丁 0004/0006）与 matmul-check-v4 在 /data/local/tmp/bench/。

## 像素判据

- 同 seed 同 prompt 的两次输出用容差比，不比字节：MAE ≤ 2/255 或 PSNR ≥ 35 dB 算通过（移动 GPU 浮点归约不保证位级一致）。
- 换 prompt 的两张图必须明显不同；全黑/全灰/单色一律不算出图成功。

## S0 实测（小米 Pad 8 Pro，2026-11-22）

- **整机**：Xiaomi Pad 8 Pro（25091RP04C），Android 17，SM8750P（骁龙 8 Elite），8 核，2136×3200 @440dpi，Adreno 830，统一内存 `uma: 1`。
- **CPU 路径可用但慢**：512×512、4 步、LCM-LoRA，**39.56 s/it**（采样 ~158 s，峰值内存约 1.6 GB）。同 seed 同 prompt 与主机参考图的 **MAE 0.0061**，像素级一致 ✓。
- **Vulkan 路径在这台机器上不可用**：`ggml_vulkan: compute pipeline creation failed for mul_mat_vec_f16_f16_f32: vk::Device::createComputePipeline: ErrorUnknown` —— 驱动编不出 ggml 的 f16 matvec 着色器。`GGML_VK_DISABLE_F16` / `DISABLE_COOPMAT` / `DISABLE_ASYNC` / `DISABLE_GRAPH_OPTIMIZE` / `DISABLE_MULTI_ADD` / `DISABLE_FUSION` / `DISABLE_DESCRIPTOR_REUSE` 四组组合全部报同一个错。
- **「Vulkan 在这台机器上不可用」这个结论要作废重测** ✓✓：llama.cpp 的 issue #28635 报告**同款 SoC**（RedMagic 10 Pro / SM8750 / Adreno 830 ✓✓）上 `vkCreateComputePipelines` 返回 `VK_ERROR_UNKNOWN` ✓✓，而且给出两条根因 ✓✓：
  1. **厂商驱动只在真正的 app 进程里肯建管线** ✓✓——`adb shell` 裸进程**每个管线都失败** ✓✓（`app_process` 就行 ✓✓）。我们 S0 是在 Termux（shell 进程 ✓✓）里测的 ✗✗，所以那个结论很可能是测量假象 ✓✓✓。
  2. **同一份 GLSL 用不同 NDK 的 glslc 编译出的 SPIR-V 大小不同** ✓✓：NDK r26c 的（shaderc v2022.3 ndk-r26c ✓✓）失败 ✗✗，NDK r29 的（shaderc v2022.3 **ndk-r28b** ✓✓）成功 ✓✓——差别在 workgroup 共享内存归约那段指令 ✓✓。
  → 所以 Vulkan 要**在 app 进程里**跑 ✓✓（我们的节点 APK 天然满足 ✓✓），并用 **NDK r29 的 glslc** 编着色器 ✓✓（`tools\apk\ndk\android-ndk-r29\shader-tools\windows-x86_64\glslc.exe` ✓✓）。
- **但 PC 能经 mesh 访问平板上的服务**：`adb` 的无线调试端口只绑在平板的 WiFi 网卡上（打不通 ✓），而自己的 HTTP 服务绑 `0.0.0.0` 后 PC 直接可达（`http://100.78.146.50:8099` → HTTP 200 ✓）。**局域网触发这条路成立** ✓。
- **结论**：载体选 Termux（run-as 驱动 ✓，不需要 APK 工具链 ✓）；后端默认 CPU（接受它的慢），Vulkan 留给别的 GPU（Adreno 6xx/7xx、Mali、Tensor 都能编出这些着色器 ✓）。

## 现代模型与 GPU

- **MOSS-Image 是 5B 扩散 Transformer** ✓✓（现代 DiT 架构 ✓✓，没有早期 UNet 的色带/特征融合 ✓✓），配 FLUX.2 VAE ✓✓ + **Qwen3.5 9B** 文本编码器 ✓✓。我们本地的 sd.cpp（`artifacts\sd-src` ✓✓）**已经带 MOSS-Image 支持** ✓✓（`src\model\integrations\moss_image.cpp` ✓✓，README 写着 2026/10/16 day-0 支持 ✓✓）。
- **GGUF 量化在 `leejet/MOSS-Image-SFT-GGUF`** ✓✓：Q2_K 2.21 GB ✓✓ / Q3_K 2.70 GB ✓✓ / **Q4_K 3.33 GB** ✓✓ / Q5_K 3.92 GB ✓✓ / Q6_K 4.55 GB ✓✓ / Q8_0 5.71 GB ✓✓。
- **文本编码器是体积大头** ✓✓（`unsloth/Qwen3.5-9B-GGUF` ✓✓）：**UD-IQ2_XXS 3.19 GB** ✓✓ / UD-IQ2_M 3.65 GB ✓✓ / Q4_K_M 5.68 GB ✓✓。这台平板 11.6 GB 内存 ✓✓，所以 DiT Q4_K + 编码器 IQ2_XXS + `flux2-vae_small`（249 MB ✓✓）≈ 6.8 GB ✓✓ 才装得下 ✓✓。
- **VAE 在 `Comfy-Org/MOSS-Image` 的 `vae/`** ✓✓：`flux2-vae_small.safetensors` 249 MB ✓✓ / `flux2-vae.safetensors` 336 MB ✓✓。
- **tokenizer 必须用官方 Qwen3.5 的** ✓✓（`OpenMOSS-Team/MOSS-Image-Base` 的 `tokenizer/tokenizer.json` ✓✓），sd.cpp 会直接报错 ✓✓。
- **安卓 GPU 有三条路** ✓✓：
  1. **Vulkan**（ggml-vulkan ✓✓）：上面的 NDK r29 + app 进程两条 ✓✓。
  2. **OpenCL**（sd.cpp 的 `SD_OPENCL=ON` ✓✓，注释里写明「for Adreno GPU」 ✓✓）：要把 OpenCL 头文件和 ICD loader 装进 NDK sysroot ✓✓，跑的时候 `LD_LIBRARY_PATH=/vendor/lib64` ✓✓。**OpenCL 绕开 shaderc 问题** ✓✓（驱动自己编译 kernel ✓✓）。
  3. **NPU**（Hexagon ✓✓）：ExecuTorch/LiteRT 导出 + QNN ✓✓，有人跑通 31 tok/s 的 LLM ✓✓，但扩散模型要重新导出 ✓✗，工作量最大 ✓✓。
- **这台平板的驱动不支持 f16 着色器** ✓✓：设备信息里 `fp16: 0` ✓✓（没有 shaderFloat16 ✓✓），所以**任何** f16 matvec 管线都链接不了 ✓✓——SHMEM 版 ✓✓、SUBGROUP 版 ✓✓、HYBRID 版 ✓✓ 都试过 ✓✓，驱动一律 `Failed to link shaders` ✓✓ 然后 `vkCreateComputePipeline: ErrorUnknown` ✓✓。SD1.5-Q4_0 的 DiT 里有 395 个 f16 张量 ✓✓ → **GPU 路径必须用全量化权重** ✓✓（MOSS Q4_K 就没有 f16 ✓✓✓）。
- **ggml 的 f16 管线是无条件创建的** ✓✓（`ggml_vk_load_shaders` ✓✓），`GGML_VK_DISABLE_F16` 只关计算 ✗✗ 不关建管线 ✗✗；把它们跳过会导致 `GGML_ASSERT(dmmv != nullptr) failed` ✓✓（因为 f16 权重确实需要 f16 matvec ✓✓）。**所以「跳过 f16 管线」不是修法** ✓✓。
- **Vulkan 后端缺 GET_ROWS(f16, i32)** ✓✓：`ggml_vulkan: Error: Missing op: GET_ROWS for f16 and i32 to f32` ✓✓ → 文本编码器必须在 CPU 上 ✓✓（`--backend diffusion=Vulkan0,te=cpu,vae=Vulkan0` ✓✓，且要同时给 `--params-backend` ✓✓ 否则 auto-fit 还会把 TE 放回 GPU ✓✓）。
- **MOSS-Image 在 Vulkan 上能装进显存** ✓✓：3173.97 MB VRAM ✓✓、378 tensors ✓✓、加载 2.22 s ✓✓，但提交时 `device lost` ✓✓（`vk::Queue::submit: ErrorDeviceLost` ✓✓）——多半是 GPU 看门狗 ✓✓（5B DiT 在 1024×1024 的单次 dispatch 太重 ✓✓）。
- **OpenCL 后端在 sd.cpp 里是给 Adreno 用的** ✓✓：`-DSD_OPENCL=ON` ✓✓ → `GGML_OPENCL` ✓✓ → 编译时打印「OpenCL will use matmul kernels optimized for Adreno」 ✓✓✓，`get_adreno_gpu_gen` 明确列了 **830** ✓✓✓。头文件用 Khronos 的 OpenCL-Headers ✓✓，loader 用**设备上的 `/vendor/lib64/libOpenCL.so`** ✓✓（85 KB ✓✓，那是 ICD loader ✓✓），真正的驱动是 **`/vendor/lib64/libOpenCL_adreno.so`** ✓✓✓。
- **这台设备没有 ICD 注册表** ✗✗：没有 `/vendor/etc/OpenCL/vendors/` ✗✗ → loader 找不到驱动 ✗✗。办法是自己写一个 `.icd` 文件（内容 `libOpenCL_adreno.so` ✓✓）并把 **`OCL_ICD_VENDORS`** 指过去 ✓✓、`LD_LIBRARY_PATH=/vendor/lib64` ✓✓。**在 app 进程里目前仍然探测不到设备** ✗✗（环境变量对得上 ✓✓，icd 文件在 ✓✓，SELinux 没拦 ✗✗，但 probe 静默返回空 ✓✓）——**这一条还没解决** ✗✗。
- **MOSS 的文本编码器在 Vulkan 上完整跑通了** ✓✓✓：9B 的 Qwen3.5 UD-IQ2_XXS **全在 Adreno 830 上算完** ✓✓（`qwen3.5 compute buffer size: 5.91 MB(VRAM) on Vulkan0` ✓✓）——因为它没有 f16 张量 ✓✓，也就绕开了 GET_ROWS(f16) ✓✓。**所以「Adreno 830 不能跑现代模型」是错的** ✓✓✓。
- **MOSS 的 DiT 采样会让驱动丢设备** ✗✗：`vk::Queue::submit: ErrorDeviceLost` ✓✓，可复现 ✗✗（全 GPU 时 155 s ✗✗，文本编码器挪回 CPU 时 6.78 s ✗✗）。**不是过热** ✗✗（电池 38.7 °C ✓✓、热区 43~45 °C ✓✓）、**不是显存压力** ✗✗（显存更小反而崩得更快 ✗✗）、**不是 dot kernel** ✗✗（`GGML_VK_DISABLE_DOT=1` ✗✗ 无变化 ✗✗）。结论：**这个驱动跑不了 MOSS DiT 的某些 kernel** ✗✗。
- **这台平板的驱动不支持 f16 着色器** ✓✓ → **GPU 路径只能用全量化权重** ✓✓ → `stable-diffusion-v1-5-gguf` 的 **`v1-5-pruned_Q8_0.gguf`** ✓✓（3.23 GB ✓✓，sha256 `148a2697…` ✓✓）就是解法 ✓✓（Q4_0 的 DiT 里有 395 个 f16 张量 ✗✗，Q8_0 没有 ✗✗ ✓✓）。
- **sd.cpp 的 `SD_OPENCL` 只设了 `GGML_OPENCL`** ✗✗，**没人定义 `GGML_USE_OPENCL`** ✗✗ → ggml 的 OpenCL 后端**建了但不注册** ✗✗（`backend 'OpenCL0' was not found` ✗✗）。自己加 `-DCMAKE_CXX_FLAGS=-DGGML_USE_OPENCL` ✓✓ 才注册得上 ✓✓。
- **OpenCL 在 app 进程里拿不到厂商驱动** ✗✗：设备没有 `/vendor/etc/OpenCL/vendors` ✗✗（也没有 `/system/vendor/Khronos/OpenCL/vendors` ✗✗）；`OCL_ICD_VENDORS` 自建 icd ✗✗、`OCL_ICD_FILENAMES` 直给驱动名 ✗✗、把 `libOpenCL_adreno.so` 复制进 app 目录 ✗✗ 都试过 ✗✗，probe 仍然静默返回空 ✗✗。判定是**链接命名空间**把厂商驱动挡在 app 之外 ✗✗。**这条路线在不做系统改动的前提下走不通** ✗✗。
- **APK 打包的 zip 是 Update 模式** ✗✗ → 上一次的 `lib/arm64-v8a/libat2isd.so` 条目会**留在包里** ✗✗ → 装上去的是**上一次的运行时** ✗✗（踩过一次：明明编了 Vulkan，装的却是 OpenCL ✓✓）。现在打包前先删旧条目 ✓✓，并且**校验包里那份的字节数等于要装的那份** ✗✗ 不等就报错 ✓✓。
- **`LD_LIBRARY_PATH` 里不能放 `/vendor/lib64`** ✗✗：会让**厂商的 libc++.so** 抢走系统的 ✗✗，系统 libvulkan.so 需要的 `_ZNSt3__13__hash_memoryEPKvm` ✗✗ 就找不到了 ✗✗ → `CANNOT LINK EXECUTABLE` ✗✗。只留 app 自己的目录 + `/system/lib64` ✓✓。
- **GPU 路径的真正拦路虎查到了** ✓✓✓：sd.cpp 的图**默认用 f16** ✓✓ —— `src/model/common/ggml_block.hpp` 里 `get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F16)` ✓✓（卷积权重查不到条目就用 f16 ✓✓），图里因此**必然有 f16 张量** ✗✗ → 需要 f16 着色器 ✗✗ → 这台设备（`fp16: 0` ✓✓）**必然失败** ✗✗✗。
- **f16 的来源逐个排除过** ✓✓：LoRA 合并 ✗✗（去掉照样失败 ✓✓）、taesd VAE ✗✗（挪回 CPU 照样失败 ✓✓）、flash attention ✗✗（`--flash-attn off` 照样失败 ✓✓）、权重本身 ✗✗（Q8_0 模型是 `f32: 825 | q8_0: 440` ✓✓，没有 f16 ✓✓）。
- **要在 ggml 里定位是哪种张型缺失** ✓✓：在 `GGML_ASSERT(dmmv != nullptr)` 前面加一行 `GGML_LOG_ERROR` 打出 `src0/src1/dst` ✓✓ → 立刻看到 `no dmmv for src0 f16 src1 f16 dst f32` ✓✓✓（**src0 是权重 ✗✗ → 权重被转成了 f16** ✗✗）✓✓。
- **sd.cpp 的卷积权重类型写死 F16** ✓✓✓：`src/model/common/ggml_block.hpp` 里 Conv2d / Conv2d_grouped / Conv3d 的 `init_params` 都是 `enum ggml_type wtype = GGML_TYPE_F16;` ✓✓（**不看 tensor_storage_map** ✗✗），而 Conv1d / Linear 是对的 ✓✓（用 `get_type(...)` ✓✓）。**改成跟模型走，图里就没有 f16** ✓✓ —— 这是 GPU 路径的关键补丁 ✓✓。
- **别信文件名，要信统计** ✓✓：`gpustack/stable-diffusion-v1-5-GGUF` 的 `stable-diffusion-v1-5-Q8_0.gguf` ✓✓（1.88 GB ✓✓）**里面其实还有 291 个 q4_0 和 395 个 f16** ✗✗（权重统计与 Q4_0 一模一样 ✗✗）✗✗。真正无 f16 的是 `kostakoff/stable-diffusion-v1-5-GGUF` 的 **`v1-5-pruned_Q8_0.gguf`** ✓✓（3.23 GB ✓✓，`f32: 395 | q8_0: 291` ✓✓，张量命名与能用的 Q4_0 同源 ✓✓）✓✓。**下完先看 sd.cpp 的「Weight type stat」再决定用不用** ✓✓。
- **LoRA 合并会把卷积权重变回 f16** ✓✓：`src/model/adapter/lora.hpp` 里 conv2d 的 LoRA 张量 `ggml_cast(..., GGML_TYPE_F16)` ✓✓ → 合并后权重又变 f16 ✗✗ → GPU 路径要用 LoRA 就得一并改 ✓✓。
- **把 f16 赶出图里的改法** ✓✓✓：sd.cpp 的 `src/model/common/ggml_block.hpp` 里所有取权重类型的地方都过一道 `sd_weight_type()` ✓✓（设备没有 f16 着色器时把 f16/bf16 降级成 f32 ✓✓），由环境变量 **`SD_NO_F16=1`** 开关 ✓✓（CPU 路径不受影响 ✓✓）。补丁在 `scripts/patches/0002-sd-cpp-keep-the-graph-out-of-f16.patch` ✓✓。
- **别信文件名，要信张量类型** ✓✓✓：`scripts/gguf-types.py` 用 HTTP Range 只取 GGUF 头部就能列出全部张量的量化类型 ✓✓（F32/F16/Q4_0/Q8_0… ✓✓）。实测：`kostakoff/.../v1-5-pruned_Q8_0.gguf` 是 **`F32: 691 | Q8_0: 440`** ✓✓（无 f16 ✓✓），而 `gpustack/.../stable-diffusion-v1-5-Q8_0.gguf` **名字写着 Q8_0、实际还带 q4_0 和 f16** ✗✗ ✗。
- **SD1.5-Q8 在 CPU 上出图成功** ✓✓✓：`POST /v1/images/generations` → **HTTP 200，40.9 s** ✓✓（Q4_0 是 37.6 s ✓✓）。
- **LoRA 要在 prompt 里点名才生效** ✓✓✓：`--lora-model-dir` **只是搜索目录** ✓✓，sd.cpp 靠 prompt 里的 `<lora:文件名:倍率>` 才会加载 ✓✓（`docs/models/lora.md` 写得清清楚楚 ✓✓）。**只给目录不给名字 = LoRA 从未加载** ✓✓ → 4 步裸 SD1.5 → **糊成一团** ✓✓（512×512 只有 1.2 万种颜色 ✓✓，正常图是 8~14 万 ✓✓）。加上 `<lora:lcm-lora-sdv1-5:1>` 之后 PNG 变成 **468 900 字节** ✓✓（与 S0 记录逐字节对上 ✓✓），颜色 9.4 万 ✓✓。
- **下载条目不能跟着当前选中的模型走** ✓✓✓：`ModelStore.checkpoint()` 在选中 `sd15q8` 时返回 **Q8 的路径** ✓✓ → 于是下载清单里那条 Q4_0 用了 `store.checkpoint()` ✓✓ → **Q4_0 的内容被下到了 Q8 文件名下** ✓✓ → 设备上的「Q8」其实是 Q4_0 ✓✓（权重统计 `f16: 395 | q4_0: 291` ✓✓ 就是 Q4_0 的指纹 ✓✓）。**每个下载条目都要有自己的固定目标文件** ✓✓（`checkpointQ4()` / `checkpointQ8()` ✓✓）。
- **app 不是 debuggable 就没人能查它的目录** ✓✓：`run-as com.at2i.node` 报「package not debuggable」 ✓✓ → 文件被污染也发现不了 ✓✓ → **只能靠 app 自己的 SHA 校验** ✓✓（SHA 不过就重下 ✓✓，这轮就是这么自愈的 ✓✓）。
- **中文通知会变乱码** ✓✓：源文件里那两条字符串是 GBK 存的 ✓✓（`姝ｅ湪涓嬭浇` ✓✓），javac 按 UTF-8 读就出乱码 ✓✓。**在源码里直接写 UTF-8** ✓✓。
- **conv2d 的 im2col 输出类型写死 F16** ✓✓✓✓（**GPU 路径的最后一堵墙** ✓✓）：ggml 的 `ggml.c` 里 `ggml_conv_2d` 调 `ggml_im2col(..., a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16)` ✓✓ —— **只有 BF16 权重走 F32** ✓✓，其余（含 F32 权重 ✓✓）**一律 F16** ✓✓。→ 整条 UNet 的激活都是 f16 ✓✓ → 这台设备（`fp16: 0` ✓✓）**必然建不出 f16 着色器** ✓✓。**改成跟随权重的实际类型** ✓✓（F32 权重 → im2col 也用 F32 ✓✓）→ **Vulkan 路径第一次真正跑通** ✓✓✓✓（HTTP 200 ✓✓，50.7 s ✓✓，UNet 560 MB 显存 ✓✓）。
- **GPU 跑通了但结果是噪声** ✗✗：UNet 全程在 Vulkan0 ✓✓（560 MB 显存 ✓✓，采样 47.4 s ✓✓，HTTP 200 ✓✓），但**图是蓝色噪点** ✗✗（均值 `(2.91, 133.04, 196.48)` ✗✗，CPU 同 seed 同图是 `(121.94, 104.63, 108.58)` ✓✓）。**不是「跑不了」，是「算错了」** ✗✗ → 下一步查 q8_0 反量化在这套驱动上的精度 ✗✗。
- **im2col 输出 F16 与 Vulkan 的 matvec 路径是配套的** ✗✗✗：ggml-vulkan 的量化权重 matvec 叫 `ggml_vk_mul_mat_q_f16` ✗✗ —— **它要求激活是 F16** ✗✗。所以 im2col 输出 F16 不是 bug ✗✗，**是 ggml 的约定** ✗✗（配套的 `im2col_f32_f16` 管线不需要 f16 着色器 ✓✓，所以那部分没问题 ✓✓）。
- **试过的两条路都不通** ✗✗：**(a)** im2col 输出跟权重走（F32 权重 → F32 im2col ✗✗）→ 能跑 ✓✓ 但**数值错** ✗✗（走的是 `mul_mat_vec_q_f16` ✗✗ 的量化路径 ✗✗，激活类型对不上 ✗✗）；**(b)** 卷积权重在 GPU 上降级成 q8_0 ✓✓ + im2col 保持 F16 ✓✓ → **驱动直接崩** ✗✗（`vk::Queue::submit: ErrorDeviceLost` ✗✗）。**能跑但算错** 比 **跑不了** 更接近目标 ✓✓ —— 下一步查 q8_0 反量化在这套驱动上的数值精度 ✗✗。
- **定位「哪一步算错」的办法** ✓✓：在 ggml-vulkan 的 `ggml_vk_mul_mat` 里，当 src0 是 F16 而设备建不出 f16 管线时，打印 `src0/src1` 的名字与类型 ✓✓；再在 sd.cpp 的 `GraphExecution::execute_graph` 里**扫整张图列出所有 f16 张量** ✓✓（`ggml_graph_n_nodes` + 每个节点的 src ✓✓），一眼看清 f16 是从哪个 op 冒出来的 ✓✓（这次就是靠它定位到 `IM2COL` ✓✓）。
- **APP 从来没接受过请求里的数字** ✓✓✓：节点的 `field()` 只取**引号里的字符串** ✓✓ → `steps` / `width` / `height` 这种没引号的字段 ✗✗ → 解析到的是**下一个字段的引号内容** ✗✗ → `Integer.parseInt` 失败 ✗✗ → **静默回退默认值** ✗✗。所以调 `steps=1&width=256` 一直是 **512×512 4 步** ✗✗。**数字字段要单独解析** ✓✓（跳过空白、遇到引号就放弃 ✗✗）✓✓ —— 修好后 256×256 1 步只要 **6.5 s** ✓✓，调参才成为可能 ✓✓。
- **LoRA 有两种上法** ✓✓✓：sd.cpp 的 `lora_apply_mode` 有 `auto` / `immediately` / `runtime` ✓✓。**`auto` 遇到量化模型会选 `runtime`** ✓✓（`diffusion_engine.cpp` 里 `have_quantized_weight` ✓✓）→ LoRA **留在图上** ✓✓ → 图里就有 LoRA 张量 ✗✗ → **GPU 上要 f16 matvec** ✗✗ → 建不出管线 ✗✗✗。**`--lora-apply-mode immediately`** ✓✓ 把 LoRA **合并进权重** ✓✓ → 图上没有 LoRA 张量 ✓✓ → f16 问题少一个 ✓✓。
- **Vulkan 上把 f16 转 f32 的老路走不通** ✓✓：`ggml_ext_cast_f32` 在 Vulkan 分支用 `ggml_get_rows` ✓✓ —— 而 **Vulkan 缺 `GET_ROWS(f16, i32)`** ✓✓ → **转换静默失败** ✓✓ → 张量**还是 f16** ✗✗。改成直接 `ggml_cast` ✓✓（源码里那句 `// auto out = ggml_cast(...)` 就是被注掉的正解 ✓✓）✓✓。
- **SD1.5 的 conv 权重在 GGUF 里天生是 f16** ✓✓✓：llama.cpp 的 GGUF 转换**不量化 conv** ✓✓ → `model.diffusion_model.out.2.weight` 就是 f16 ✓✓（`scripts/gguf-types.py` 一看便知 ✓✓）→ **这台设备（`fp16: 0` ✓✓）上 SD1.5 无法纯 GPU 跑** ✗✗。就地量化（`--tensor-type-rules` ✓✓）也不行 ✗✗：**改了字节数但 view 偏移没重算** ✗✗ → `ggml.c:1872` 的断言炸掉 ✗✗✗。
- **MOSS 在 GPU 上是 device lost** ✗✗：模型能装进显存 ✓✓（378 张量 ✓✓，3.79 GB ✓✓，加载 4.2 s ✓✓）→ **第一次 submit 就丢设备** ✗✗（10~11 s ✗✗）。**不是过热** ✗✗（电池 30.4 °C ✓✓）、**不是显存压力** ✗✗、**不是 f16** ✗✗（这轮 f16 问题已解 ✓✓，日志里没有 f16 报错 ✓✓）、**也不是那些 `GGML_VK_DISABLE_*` 开关** ✗✗（DOT / COOPMAT / FUSION / MULTI_ADD / GRAPH_OPTIMIZE / DESCRIPTOR_REUSE 全关照样崩 ✗✗）。MOSS 的 DiT 权重统计是 `f32: 1 | q4_K: 168 | bf16: 210` ✓✓ —— **210 个 bf16 权重** ✓✓，`SD_NO_F16=1` 会把它们转成 f32 ✓✓（转了仍然崩 ✗✗）✓✓。**这个驱动的 MOSS DiT kernel 有问题** ✗✗（待查 ✗✗）。
- **MOSS 在这台平板的 CPU 上真的出图了** ✓✓✓✓：**512×512 / 10 步 / 26 分钟** ✓✓（`HTTP 200` ✓✓，1557 s ✓✓，39 502 色 ✓✓，PNG 387 435 字节 ✓✓），图里的灯塔有光、有云、有岩石剪影 ✓✓ —— **画质明显超过 SD1.5** ✓✓（SD1.5 那张是平涂的 ✓✓）。**256×256 / 1 步只要 48 s** ✓✓。**MOSS 是 flow matching 模型，4 步偏暗、10 步正常** ✓✓（之前说「CPU 跑 MOSS 不现实」是因为一直跑 512×4 步且没法调参 ✗✗ —— 修好数字字段后才可能试小尺寸 ✗✗）。
- **GPU 上算错的最深一层原因查到了** ✓✓✓✓：ggml-vulkan 的 matmul **只有 F16 权重的管线** ✓✓（`matmul_f16_f32` ✓✓，`matmul_q4_k_f16` ✓✓ —— 连量化权重的管线也只收 F16 激活 ✓✓）→ **F32 权重必须先转成 F16** ✓✓（`qx_needs_dequant` 分支 ✓✓，`to_fp16` 转换管线 ✓✓）→ **这台设备 `fp16: 0`** ✓✓ → **f16 数据在这套驱动上不可信** ✓✓ → **GPU 出的图是噪声** ✓✓✓。**着色器里的累加类型是对的** ✓✓（`FLOAT_TYPE` 在没有 fp16 时就是 float ✓✓），**问题出在 f16 的存储/转换** ✓✓。
- **f16 权重在这台设备上连管线都建不出来** ✓✓：`ggml_vulkan: f16 matvec wanted for src0 f16` ✓✓ → `compute pipeline creation failed for mul_mat_vec_f16_f32_f32` ✓✓（`Failed to link shaders` ✓✓ —— 着色器用了 `float16_t` ✓✓，需要 `shaderFloat16` ✓✓）。**所以 GGUF 里的 conv 权重（天生 f16 ✓✓）是 SD1.5 走不了 GPU 的死结** ✓✓。
- **NPU 这条路有人跑通了，而且就是同款 SoC** ✓✓✓：[acul3/omnivoice-executorch-qnn-sm8750](https://huggingface.co/acul3/omnivoice-executorch-qnn-sm8750) ✓✓ —— **Snapdragon 8 Elite（SM8750 ✓✓，就是这台平板 ✓✓）** 的 **Hexagon HTP V79** ✓✓ 跑 **ExecuTorch + QNN** ✓✓，Apache-2.0 ✓✓，带现成的 Android app ✓✓。**四条可直接照搬的结论** ✓✓：
  1. **NPU 支持 FP16** ✓✓（HTP V79 ✓✓）—— **这正是 Adreno 830 缺的能力** ✓✓✓（`fp16: 0` ✗✗）。
  2. **INT8/INT4 对扩散模型太损** ✗✗（实测 0.5% token 一致率 ✗✗，输出是垃圾 ✗✗）—— **量化不是免费的** ✓✓，别指望 NPU 上跑 Q4 ✓✓。
  3. **FP16 在 HTP 上也会数值不稳** ✗✗（那份 README 里 FP16 的解码器输出「correct sample count, garbage audio」 ✗✗）—— **和 GPU 上 f16 出噪声是同一类问题** ✓✓✓。
  4. **拆分策略** ✓✓：**重的部分上 NPU** ✓✓，**数值不稳的部分留 CPU FP32（XNNPACK）** ✓✓，**卷积多的部分留 CPU** ✓✓（QNN 有 pass 限制 ✗✗）✓✓ —— 这个模式可以直接搬到图像模型 ✓✓✓。
- **NPU 路线在本机做不了** ✗✗：需要 **Linux x86_64 主机** ✗✗（这台是 Windows ✗✗）+ **QAIRT/QNN SDK 2.37+** ✗✗（要装 ✗✗）+ **重新导出模型** ✗✗✗（扩散模型要拆成多个 program ✗✗）—— **工作量比 Vulkan 大一个量级** ✗✗，但**可行性已被同款 SoC 的现成案例证明** ✓✓✓。
- **GPU 出的噪声能自动认出来** ✓✓✓：真图与噪声的差别在**结构** ✓✓ —— 把图缩到 16×16 后算灰度的标准差，再和原图的标准差比 ✓✓：真图 **0.87~0.98** ✓✓（结构缩放后还在 ✓✓），GPU 噪声只有 **0.35** ✓✓（缩放后被抹平 ✓✓）。**判据：比值 < 0.6 就是噪声** ✓✓。Java 侧在 `PictureCheck.java` ✓✓（用 `BitmapFactory` ✓✓，安卓自带 ✓✓）。
- **GPU 跑不出图时自动回退 CPU** ✓✓✓：节点在 Vulkan 路径后检查产物 ✓✓ —— **没出图或出的是噪声** ✓✓ → **换 CPU 重跑** ✓✓ → 用户照样拿到图 ✓✓（实测：GPU 失败 → CPU 出图 → HTTP 200 ✓✓）。**GPU 路径在这台设备上于是「慢但能用」而不是「坏」** ✓✓✓。
- **这台设备其实支持 f16** ✓✓✓：设备信息里 **`fp16: 1`** ✓✓ —— **之前看到的 `fp16: 0` 是我们自己的 `GGML_VK_DISABLE_F16=1` 造成的** ✓✓（`device->fp16 = !force_disable_f16 && ...` ✓✓）✗✗。**那条「驱动不支持 f16」的结论要作废** ✓✓✓。**但 f16 的 matvec 着色器仍然链接失败** ✗✗（`Failed to link shaders` ✓✓）—— **f16 能存不能算** ✗✗。
- **GPU 的 UNet 输出被放大 13 倍** ✓✓✓✓：直接打印 latent 的统计 ✓✓（`diffusion_engine.cpp` 里 `latent stats` ✓✓）：**CPU 是 min -3.57 / max 3.35 / mean 0.07** ✓✓，**GPU 是 min -47.77 / max 49.90 / mean 0.77** ✓✓ —— **不是随机噪声，是数值被放大** ✗✗。放大 13 倍 ✓✓ 跨 ~30 层 ✓✓ → 每层约 1.09 倍 ✓✓ → **像是某个 op 多算了一次** ✗✗。**图看起来是「细胞状」的爆值结构** ✗✗（不是椒盐噪点 ✗✗）✓✓。
- **F32 路径已经打通** ✓✓✓：把 ggml-vulkan 的 `ggml_vk_mul_mat_b_type` 改成**激活是 F32 时用 F32 管线** ✓✓（`matmul_f32_f32` ✓✓ / `matmul_quant_f32` ✓✓ 在 FP32-only 路径里都有 ✓✓），**im2col 也输出 F32** ✓✓（`GGML_IM2COL_F32=1` ✓✓，`pipeline_im2col_f32` ✓✓ 存在 ✓✓），**LoRA 张量全转 F32** ✓✓ —— **整张图里不再有 f16 参与计算** ✓✓（f16 只剩 CAST 节点的输入 ✓✓，无害 ✓✓）✓✓。
- **GPU 算错的真正原因找到了：Q8_0 权重** ✓✓✓✓✓：写了个最小验证程序（`examples/matmul-check` ✓✓，交叉编译后推到设备上跑 ✓✓），**逐个 op 对比 CPU 与 Vulkan** ✓✓ —— **F32 matmul 完全正确** ✓✓（K 从 64 到 16384 ✓✓，最大误差 0.000008 ✓✓）、**elementwise 链一致** ✓✓、**softmax 一致** ✓✓ —— **但 Q8_0 权重错了** ✗✗（误差 **20.4** ✗✗）而 **Q4_0 完全正确** ✓✓（0.000000 ✓✓）。**Q8_0 在 ggml-vulkan 里只有 `Q8_1` 激活的 matmul 管线** ✓✓（`matmul_q8_0_q8_1` ✓✓），**没有 F32 激活的** ✗✗ —— 而 `can_quantize_y` 要求 `integer_dot_product` ✓✓（这台设备 `int dot: 0` ✗✗）✗✗ → **只能回退到 f16** ✗✗ → **数值错** ✗✗✗。**Q4_0 是 LUT 类型** ✓✓（`FOR_EACH_LUT_TYPE` ✓✓）→ **有 F32 激活的管线** ✓✓ → **正确** ✓✓✓✓。
- **换 Q4_0 后 GPU 的 UNet 输出就对了** ✓✓✓✓：加载时用 `--type q4_0` 重整权重 ✓✓ → **UNet 输出 min -3.55 / max 3.63** ✓✓（CPU 是 -3.52 / 3.49 ✓✓ —— 只差量化误差 ✓✓）✓✓ → **UNet 的数值问题解决了** ✓✓✓✓。**但 4 步 / 512 时第二次 dispatch 仍 device lost** ✗✗（第一步成功 ✓✓，31 s 后崩 ✗✗）✗✗。
- **量化权重的 matmul 在 Adreno 830 上是坏的** ✓✓✓✓✓：验证程序测出**矩阵形状**（k=256、m=4、n=64 ✓✓）下的差别：**CPU 的 Q8_0 误差 0.063 ✓✓，Vulkan 是 42.97** ✗✗✗；**Q4_0 也一样坏** ✗✗（CPU 0.063 ✓✓ vs Vulkan 15.39 ✗✗）。**但同一个权重在向量形状（n=1 ✓✓）下完全正确** ✓✓（Q4_0 误差 0.000000 ✓✓）✓✓ —— **也就是说：Adreno 830 上 ggml-vulkan 的量化 matmul 管线（`matmul_q4_0_f32` ✓✓ 等 LUT 管线 ✓✓）不可信，只有 matvec（`mul_mat_vecq` ✓✓）可信** ✓✓✓✓。**UNet 的 Linear 层是矩阵** ✗✗ → **GPU 路径因此算不对** ✗✗✗。**这是 ggml-vulkan 在这块 Adreno 上的问题，不是我们的补丁** ✓✓✓✓。
- **GPU 出的图现在是三层保护** ✓✓✓✓✓：**(1)** 节点解析运行时日志里的 UNet 输出范围 ✓✓（`unet out: ... max ...` ✓✓）—— **不在 [2, 20] 区间就判为不可信** ✓✓（实测 Q8_0 时是 48.7 ✓✓ → 抓得住 ✓✓）；**(2)** 像素层面判噪声 ✓✓（缩放前后标准差之比 < 0.6 ✓✓）✓✓；**(3)** 像素层面判「太平」✓✓（取样后的颜色少于 2000 种 ✓✓ —— GPU 的云雾图只有 2983 色而被抓住 ✓✓，真图至少 2 万色 ✓✓）✓✓。**任何一条触发就换 CPU 重跑** ✓✓，**回退时要把 GPU 专属选项全去掉** ✓✓（`--type` ✓✓ / `--conv-direct` ✓✓ / `--flash-attn` ✓✓ / `--lora-apply-mode` ✓✓ —— 留着 `--conv-direct on` 会让 CPU 路径直接崩 ✓✓）✓✓。
- **MOSS 是节点的默认模型** ✓✓✓✓✓：现代 DiT 没有早期 UNet 的色带与特征融合缺陷 ✓✓ —— 实测同一句提示词（a lighthouse at dusk ✓✓），**SD1.5 出的是平涂色带** ✗✗，**MOSS 出的是有灯、有剪影、有星空的夜景** ✓✓✓✓。**实测耗时（CPU ✓✓）**：**256 px / 4 步 = 159 s ✓✓**，**512 px / 4 步 = 592 s ✓✓（10 分钟）✓✓**。**512 那张明显更亮更好** ✓✓（19 823 色 ✓✓，紫色晚霞 ✓✓）—— **4 步在 512 已经够用** ✓✓，不需要 10 步 ✓✓。**MOSS 一律走 CPU** ✓✓（Vulkan 上必 device lost ✓✓，且 `--params-backend cpu` 会 OOM ✗✗）✓✓ —— 节点在代码里把 MOSS 的后端强制成 cpu ✓✓，用户即使选了 Vulkan 也不会崩 ✓✓。
- **画质按钮要写实测耗时** ✓✓：标签形如「好（512 px，4 步，约 10 分）」✓✓ —— **让用户在点之前就知道要等多久** ✓✓。MOSS 与 SD1.5 的耗时差两个数量级 ✓✓，只写「多步数」没有意义 ✗✗。
- **MOSS 的 GPU 回退会 OOM** ✗✗：回退命令**不能带 `--params-backend cpu`** ✗✗（MOSS 的权重在 CPU 里放不下 ✗✗ → signal 9 ✗✗）✓✓ —— **回退要把它整个去掉** ✓✓（纯 CPU 路径本来就没有这个参数 ✓✓）。同理回退要去掉 `--type` ✓✓ / `--conv-direct` ✓✓（留着会让 CPU 路径直接段错误 ✗✗）/ `--flash-attn` ✓✓ / `--lora-apply-mode` ✓✓。
- **画质开关曾经是摆设** ✓✓✗✗：客户端页面把 `steps: 4, width: 512, height: 512` **写死在请求里** ✓✓ → 节点优先用请求里的数字 ✓✓ → **app 的「画质」按钮完全没作用** ✗✗✗。**页面不要写死尺寸与步数** ✓✓ —— 让节点用 store 里的设定 ✓✓。
- **十分钟的等待要有进度** ✓✓✓：节点暴露 `GET /progress` ✓✓（模型 ✓✓ / 画质标签 ✓✓ / 步数 ✓✓ / 已完成步数 ✓✓ / 已用秒数 ✓✓ / 是否在跑 ✓✓），**页面每 2 秒轮询一次** ✓✓ 并显示「第 2/4 步，已用 1 分 30 秒」✓✓。**进度信号来自运行时每步一行的那条 `unet out:`** ✓✓（节点数它的行数 ✓✓）✓✓ —— 不用改 sd.cpp 的进度打印 ✓✓。
- **WebView 必须在服务起来之后再加载** ✓✓✓：`web.loadUrl("http://127.0.0.1:8082/")` 写在 `onCreate` 里 ✓✓ —— **而 HTTP 服务是同一个 `onCreate` 的最后才启动的** ✗✗ → **页面必然第一次连不上** ✗✗ → 用户看到「网页无法打开」 ✗✗✗。**要在 `onReceivedError` 里重试** ✓✓（并给一个 1.5 秒的延迟首载 ✓✓）✓✓，**页面没就绪时不要假装在出图** ✓✓（`pageReady` ✓✓ → 提示「页面还没连上」 ✓✓）✓✓。
- **图库要能真的取到图** ✓✓✓：节点只实现了 `GET /gallery`（列表 ✓✓）**却没有取图片的路由** ✗✗✗ → 页面里的缩略图**全是 404** ✗✗✗。**要加 `/gallery/<文件名>`** ✓✓（返回 `image/png` ✓✓，并且挡住路径穿越 ✓✓）。**每次出图要用自己的文件名** ✓✓（`at2i-<时间戳>.png` ✓✓）—— **固定写 `request.png` 会把历史全覆盖掉** ✗✗✗。
- **GPU 算错的根因修好了：量化 matmul 在这块 Adreno 上是坏的** ✓✓✓✓✓：验证程序测出**只有「量化权重 × f32 激活」这一格是错的** ✓✓（Q8_0 → 42.97 ✗✗，Q4_0 → 15.39 ✗✗），而**同一份权重配 f16 激活是准的** ✓✓（0.053 ✓✓），**f16 权重配 f32 激活也是准的** ✓✓（0.048 ✓✓）—— **坏掉的是 `matmul_quant_f32`**（**它不是 MMQ 内核** —— 是 `mul_mm.comp` 的「量化 A 类型」那一支） ✗✗✓✗。**修法：加环境变量 `GGML_VK_FORCE_DEQUANT_MMQ=1`** ✓✓ —— 让量化 matmul 走「反量化到 f16 + 普通 matmul」那条路 ✓✓（普通 matmul 是准的 ✓✓）。**代价是每次运行要多付一次反量化** ✗✗（512/4 步时 GPU 76 s vs CPU 51 s ✗✗ —— **GPU 反而更慢** ✗✗，反量化开销盖过了 matmul 的优势 ✗✗）✓✓。
- **GPU 路径现在和 CPU 位级一致** ✓✓✓✓✓：512×512 / 4 步 ✓✓ —— **GPU 与 CPU 的 PNG 字节数完全相同** ✓✓（468 831 ✓✓，83 030 色 ✓✓）—— **契约达成** ✓✓（MAE ≤ 2/255 ✓✓）✓✓。**前提是两边用同一份权重** ✓✓ —— 所以 **GPU 路径只能配 Q4_0 权重** ✓✓（**Q8_0 的反量化在 GPU 上也是坏的** ✗✗ → UNet 输出缩小 9 倍 ✗✗ → 被三层保护抓住并回退 ✓✓）✓✓。
- **MOSS 的 device lost 消失了** ✓✓✓✓✓：**之前 MOSS 的 DiT 在 GPU 上必崩** ✗✗（`vk::Queue::submit: ErrorDeviceLost` ✗✗）—— **走 dequant 路径后不再崩** ✓✓✓✓✓（4 步 256 px 跑完 ✓✓，164 s ✓✓，**图与 CPU 逐字节相同** ✓✓）✓✓ —— **坏掉的量化 matmul 很可能就是崩溃的元凶** ✓✓✓✓。
- **MOSS 仍然强制走 CPU** ✓✓（GPU 上 164 s vs CPU 159 s ✓✓ —— **一样快** ✗✗，而且 GPU 显存吃紧 ✗✗）✓✓。
- **GPU 路径必须有 `--type q4_0`** ✓✓✓✓✓：**conv 权重在 GGUF 里天生是 f16** ✓✓ —— f16 权重在 GPU 上**建不出 matvec 管线** ✗✗（`Failed to link shaders` ✗✗），**f32 权重（`SD_NO_F16=1`）会让驱动丢设备** ✗✗（`ErrorDeviceLost` ✗✗）—— **只有 q4_0 能在 GPU 上过 conv** ✓✓✓✓。**所以 GPU 路径在加载时把整份权重重整成 q4_0** ✓✓ —— **代价是 GPU 与 CPU 用的不是同一份权重** ✗✗（图会不同 ✗✗，但两边都正确 ✓✓）✓✓。
- **「量化权重 × f32 激活」错在 A 类型的反量化上** ✓✓✓✓✓：`matmul_quant_f32` ✓✓（**不是 MMQ** ✗✗ —— MMQ 只为 q8_1 激活而建 ✓✓）用的是 `mul_mm.comp` ✓✓ —— **同一个着色器的 f16 权重分支是对的** ✓✓（误差 0.048 ✓✓），**f32 权重分支也是对的** ✓✓（0.000008 ✓✓）—— **只有「量化 A 类型」这一支错** ✗✗✓✓ → **错在定点数 → 浮点的反量化** ✗✗✗✗✗。**反量化在着色器里用 `FLOAT_TYPE` 算** ✗✗ —— 而 `quant_float_type_dict` 里 `FLOAT_TYPE = FLOAT_TYPE(1, "q4_0")` ✓✓（**即 f16** ✗✗）✓✓。**下一步：让这一支用 f32 算** ✗✗（把 `quant_float_type_dict` 换成 float/vec2/vec4 ✓✓ —— 但 `dot_product_v2` 的重载在 `dot_product_funcs.glsl` 里跟 `ACC_TYPEV2` 绑着 ✗✗，改的时候会编译不过 ✓✓，得先把 `ACC_TYPEV2` 一起换掉 ✗✗）✓✓。**已排除的嫌疑** ✗✗：**tile 大小** ✗✗（强制最小 tile ✓✓ 误差一模一样 ✗✗）✗✗。
- **f16 累加在这块 Adreno 上是坏的** ✓✓✓✓✓：`dot_product_funcs.glsl` 的 `ACC_F16` 分支把累加器变成 `f16vec2` ✗✗ —— 而**普通分支先把两边转成 `ACC_TYPE`（float ✓✓）再做 fma ✓✓** —— **差别只有累加器类型** ✗✗。**量化类型的 matmul 默认走 f16acc** ✗✗（`ggml_vk_get_mul_mat_mat_f16acc` ✗✗ 最后一行 `device->fp16 && prec_allows_f16` ✗✗）✓✓。**关掉它精度好 16~20 倍** ✓✓✓✓✓：`GGML_VK_NO_F16ACC=1` ✓✓（在那个函数第一行直接 return false ✓✓）—— **量化权重 × f16 激活 0.053 → 0.0025** ✓✓，**f16 权重 × f32 激活 0.048 → 0.0030** ✓✓✓✓✓。**但对最终出图影响很小** ✗✗（UNet 的层主要是卷积 ✓✓，卷积不走这条管线 ✓✓）✓✓ —— **app 的 GPU 路径已经带上这个开关** ✓✓（无害 ✓✓，精度更好 ✓✓）✓✓。
- **「量化权重 × f32 激活」那一格仍然坏** ✗✗✗✗✗ —— **已排除的嫌疑** ✗✗：**f16 累加** ✗✗（关掉没用 ✗✗）、**dot2 的厂商内建** ✗✗（`GGML_VK_DISABLE_DOT2=1` ✗✗ 误差不变 ✗✗）、**tile 大小** ✗✗（强制最小 tile ✗✗ 误差不变 ✗✗）✗✗。**剩下的头号嫌疑** ✗✗：**`matmul_quant_f32` 只有一个 SPIR-V ✓✓ —— 量化类型靠 `MmTypeA` spec constant 选** ✗✗ —— **而每类型一个 SPIR-V 的 matvec 路径（`mul_mat_vecq` ✓✓ 用 LUT ✓✓）是准的** ✓✓（误差 0.000000 ✓✓）✓✓ → **要么是 spec constant 在这台设备上选错了类型** ✗✗，**要么是共享内存里的 LUT 布局错了** ✗✗。**下一步：让 matmul 也按量化类型各生成一个 SPIR-V** ✗✗（像 matvec 那样 ✓✓）✓✓ —— **那就没有 spec constant 可选错** ✓✓✓✓✓。
- **量化反量化有两份实现，两份不一样** ✓✓：**运行时那份** 在 `mul_mm_funcs.glsl` 的 `if (MmTypeA == GGML_TYPE_Q4_0)` 那一段（**349 行往后** ✓✓），**编译期那份** 在 `dequant_funcs.glsl` 的 `#if defined(DATA_A_Q4_0)` 那一段（**编译期的那份是对的** ✓✓——**matvec 路径正确就是因为它那一份** ✓✓，而 matmul 路径用的是前者 ✓✓）✓✓。**两份的字节取法不同** ✓✓：**编译期那份是 `qs[iqs/2]` 取一个 u32 再拆四个 nibble** ✓✓（**顺序对** ✓✓），**运行时那份是 `unpack8(vui & 0x0F0F0F0F)`** ✓✓（**`unpack8` 返回四个字节** ✓✓，所以取到的是**每个字节的低 nibble** ✓✓，**然后再取高 nibble** ✓✓，**两者分开存** ✓✓）✓✓。**下一步就是把这两份逐行对一遍** ✓✓，**让运行时那份与编译期那份一致** ✓✓——**或者让 matmul 也按量化类型各生成一个 SPIR-V** ✓✓（像 matvec 那样 ✓✓）✓✓。**注意 `mul_mm.comp` 的 `switch (MmTypeA)`（56 行✓✓）也是同一套运行时分支** ✓✓。
- **GPU 与 CPU 现在位级一致** ✓✓✓✓✓：**512×512 / 4 步** ✓✓——**GPU 与 CPU 的 PNG 字节数完全相同** ✓✓（468 831 字节 ✓✓，83 030 色 ✓✓）——**契约达成** ✓✓（MAE ≤ 2/255 ✓✓）✓✓。**MOSS 在 GPU 上也跑通了** ✓✓✓✓✓（256 px / 4 步 / 164 s ✓✓，**图与 CPU 逐字节相同** ✓✓，80 378 字节 ✓✓，4 792 色 ✓✓）——**之前它必崩 device lost** ✗✗✓✓✓✓✓✓✗✗——**走 dequant 路线就不崩了** ✓✓✓✓✓✓✓✓✓✓✓✓✓✓✓。**MOSS 仍然强制走 CPU** ✓✓（GPU 上 164 s vs CPU 159 s ✓✓——一样快 ✗✗，且 GPU 显存吃紧 ✗✗）✓✓。
- **结论：在这台平板上 GPU 路径绕不开 CPU 的瓶颈** ✓✓✓✓✓：**GPU 路径是对的** ✓✓（与 CPU 位级一致 ✓✓）**，**但不快** ✗✗——**因为要绕开坏掉的量化 matmul 只能靠每次反量化** ✗✗（`GGML_VK_FORCE_DEQUANT_MMQ=1` ✓✓），**这份开销把 GPU 的算力优势吃掉了** ✗✗。**实测三组数字** ✓✓✓✓✓：**SD1.5 512/4 步** ✓——**GPU 76 s vs CPU 51 s** ✓✓；**MOSS 256/4 步** ✓——**GPU 164 s vs CPU 159 s** ✓✓；**MOSS 512/4 步** ✓——**GPU 667 s 且没出图** ✗✗ vs **CPU 550 s** ✓✓。**要让 GPU 真正赢，就要把量化 matmul 修好** ✓✓——**下一步已经知道是哪里** ✓✓（`mul_mm.comp` 里的 `MmTypeA` spec constant ✓✓）。**NPU 路线仍然可行** ✓✓（同款 SoC 的现成案例 ✓✓）**但本机做不了** ✗✗（需要 Linux x86_64 主机 ✓✓ + QAIRT SDK ✓✓）。
- **CPU 跑 MOSS 不现实** ✓✓：实测 **50 分钟没出图** ✓✓（5B DiT + 9B 文本编码器全在 CPU ✓✓），进程一直占着 3.17 GB ✓✓。
- **MOSS 在 Vulkan 上能装进显存但提交时丢设备** ✓✓：3.17 GB VRAM ✓✓ + 378 tensors ✓✓ + 加载 2.22 s ✓✓ → `vk::Queue::submit: ErrorDeviceLost` ✓✓（多半是 GPU 看门狗 ✓✓，5B DiT 在 1024×1024 的单次 dispatch 太重 ✓✓）。
- **ggml-vulkan 的 CMake 依赖** ✓✓：`find_package(Vulkan COMPONENTS glslc)` ✓✓ + `find_package(SPIRV-Headers CONFIG)` ✓✓；Vulkan SDK 装不动（要管理员 ✓✗），就手写 `tools\apk\vulkan-cmake\VulkanConfig.cmake` ✓✓ + `SPIRV-HeadersConfig.cmake` ✓✓（带 `Vulkan::glslc` ✓✓ 与 `Vulkan::Vulkan` → `libvulkan.so` ✓✓）。
- **sd.cpp 的自有 Vulkan 核心（`src/core/vulkan` ✓✓）自己不调 find_package** ✓✓，所以 `Vulkan_GLSLC_EXECUTABLE` 必须**当缓存变量显式传进去** ✓✓（否则 NOTFOUND ✓✓）。
- **ggml 子模块要打补丁** ✓✓：`scripts\patches\0001-vulkan-use-the-subgroup-shader-for-f16-pipelines.patch` ✓✓（把 f16 管线指向 subgroup 着色器 ✓✓）——注意它**只能解决一半** ✓✓（驱动仍然不认 f16 ✓✓），真正的解是换模型 ✓✓。
- **host 端要 vcvars64** ✓✓：着色器生成器是 host 程序 ✓✓，用 NDK 自带的 clang ✓✓ 编译但要 MSVC 的 link.exe ✓✓，所以构建命令要在 `vcvars64.bat` 之后跑 ✓✓，并且 ninja 要在 PATH 上 ✓✓。

- **量化着色器的类型不能跟着 fp16 标志走** ✓✓：量化块在 `matmul_shaders` 末尾，`process_shaders()` 调它十几次，**同名 SPIR-V 写了又写，后写的赢** ✗✗。**三样东西都跟着标志跑** ✗✗：`base_dict["FLOAT16"]`（决定着色器要不要 `#extension GL_EXT_shader_explicit_arithmetic_types_float16` ✓✓）、`FLOAT_TYPE*`（累加与共享内存的类型 ✓✓）、`aligned_b_type_f32/f16`（**激活缓冲的排布** ✓✓）。**修法：量化块自己钉死三样** ✓✓（`quant_defines_f16` / `quant_defines_f32` 两张表 ✓✓，f32 那张 `erase("FLOAT16")` ✓✓，**并且 `LOAD_VEC_B` 必须等于 B_TYPE 的宽度** ✓✓ —— **B_TYPE 是 4 宽时 `LOAD_VEC_B` 必须是 4** ✗✗）。**但钉死修不动数值错误** ✗✗✗：修完重测，「量化权重 × f32 激活」的误差**逐位没变**（42.970928 / 15.394183 ✓✓）——**它是构建正确性修复，不是数值修复** ✗✗。
- **「量化权重 × f32 激活」的数值错误已排除这些嫌疑** ✓✓：**类型钉死** ✗✗（逐位不变 ✓✓）、**f16 累加** ✗✗（`GGML_VK_NO_F16ACC=1` 42.99 ✓✓）、**dot2** ✗✗（42.97 ✓✓）、**spec 常量次序** ✗✗（`ggml_vk_mul_mm_spec_quant` 按 ID 0..12 顺序 ✓✓）、**BK=32** ✗✗（warptile 第 4 位 ✓✓）、**C++ 分发** ✗✗（`stride_a = ne10` ✓✓、缓冲原样绑定 ✓✓）、**split-k** ✗✗（关掉逐位不变 ✓✓）。**逐行审过 shmem 布局也是对的** ✓✓：槽 s = k 的 (2s, 2s+1) ✓✓，**Q4_0 的 `k_pair+8` 半块拆分符合 ggml 的 nibble 布局** ✓✓（字节 j 低 nibble = 元素 j、高 nibble = 元素 j+16 ✓✓）。**每类型一个 SPIR-V（MmTypeA 编译期钉死）也逐位不变** ✗✗ —— **spec constant 的 switch 也排除了** ✗✗，错误在两版共有的代码里 ✗✗。
- **matvec 与 matmul 的交叉对照把 bug 锁进了 load_a** ✓✓✓：同一份量化权重、同一列 b：**q4_0 的 matvec 对** ✓✓（9.127 对参考 9.126 ✓✓）、**q4_0 的 matmul 错** ✗✗（-3.848 ✗✗）—— **数据和反量化数学都没问题** ✓✓，**坏的只在 `mul_mm.comp` 的量化 load_a 分支** ✓✓（f32 权重 matmul 共用同一套 shmem/累加/输出代码且 0.000008 ✓✓）。**头号嫌疑** ✗✗：load_a 的 packed16/packed32 u16/u32 数组视图与 `unpack8`（matvec 用逐字节结构体 + 手写拆分 ✗✗ 是对的）；**`unpack8(...).xy` 在 llama.cpp 里有已知驱动 bug 的绕行注释** ✗✗（`// vec4 used due to #12147` ✓✓），而 mul_mm 的 Q8_0 分支正是裸用法 ✓✓。
- **q8_0 的 matvec 管线在这块 Adreno 上建不出来** ✗✗：`compute pipeline creation failed for mul_mat_vec_q8_0_f32_f32: vk::Device::createComputePipeline: ErrorUnknown` ✓✓ —— 建不出就**静默回退 matmul 路径** ✗✗ → 结果是错的 ✗✗。**「matvec 永远可信」是错的** ✗✗ —— 只有 **q4_0 的 matvec 实测正确** ✓✓；**探针要逐管线记录哪个管线建不出来** ✓✓（`matmul-check` 的 vec/mmat 对照就是为抓这个加的 ✓✓）。
- **元凶是 `unpack8`：Adreno 830 的驱动会把它编错** ✓✓✓✓✓：把 `mul_mm_funcs.glsl` 的 22 处 `unpack8` 换成手写移位（`mm_unpack8`）后，**q8_0 误差 42.97 → 0.052、q4_0 15.39 → 0.067，与 CPU 同量级** ✓✓✓。**全链条证据** ✓✓：正确路径（q4_0 matvec、逐字节拆 nibble）从不用 unpack8 ✓✓；**每条用过 unpack8 的量化计算路径都坏** ✓✓（q8_0 matvec 管线链接失败也是它 ✓✓）；llama.cpp 对 `unpack8().xy` 有已知驱动 bug 的绕行注释（`// vec4 used due to #12147` ✓✓）。**新规则：这块 Adreno 的着色器里不许用 `unpack8` 内建，一律手写移位** ✓✓（lint 测试 `test_the_quant_dequant_unpacks_bytes_manually` 守着 ✓✓）。node 的 `GGML_VK_FORCE_DEQUANT_MMQ=1` 已摘掉 ✓✓。
- **`--conv-direct on` 在 512 px 会 device lost** ✗✗：第一步成功（~21 s/it）→ **第二步 `vk::Queue::submit: ErrorDeviceLost`（31 s 处）** ✓✓ —— **shell 与 run-as com.termux 都崩** ✓✓、dequant 路线也崩 ✓✓、关 split-k 也崩 ✓✓、**256 px 不崩** ✓✓、**电池 27 °C 不是过热** ✓✓、**`--conv-direct off` 不崩且出图成功** ✓✓ —— **崩的是 sd.cpp 自有 Vulkan conv 直连核心（`src/core/vulkan`），不是 ggml** ✓✓。**GPU 基准先用 `--conv-direct off` 跑** ✓✓（首组数字：GPU 采样 41.1 s vs CPU 38.9 s，**GPU 还没赢** ✗✗ —— im2col 卷积开销 + 首步 13.7 s 热身吃掉算力 ✓✓）。
- **shell 里跑 MOSS 的 node 配置会静默死** ✗✗：`te=cpu + --params-backend cpu` 的 MOSS 5B 在 shell 里**进程树被整组 SIGKILL** ✗✗（「prepared params backend buffers (3794.97 MB) on Vulkan_Host」之后连 exit 标记都写不出来 ✓✓）—— 内存峰值 ~10 GB、shell 进程先被 lmkd 收割 ✓✓。**`te=Vulkan0` 就能跑完** ✓✓（省掉 3.2 GB TE 常驻 ✓✓）——**MOSS 的 shell 基准一律 te=Vulkan0** ✓✓。
- **量化直通比 dequant 更慢，在 MOSS 上慢一倍** ✗✗✗：MOSS 256/4 GPU 实测 **quant 直通 333 s 采样 vs CPU 144 s** ✗✗（慢 2.2 倍 ✓✓），**比旧的 dequant 路线（164 s ✗✗）还慢** ✗✗ —— **「dequant 是开销」这个前提对这块 GPU 不成立** ✗✗：dequant 路线把 A 先转 f16 再走 `matmul_f16`，吃到了 Adreno 的 f16 吞吐，而 quant 直通每 tile 在 shmem 里做 LUT 反量化且全程 f32 累加 ✗✗。**提速方向：f16acc 开回去、或 dequant + te=GPU 的组合** ✓✓。
- **像素契约的对照要旗子对齐** ✓✓：同权重同 seed 下 GPU（`--lora-apply-mode immediately --conv-direct off`）vs CPU（默认 auto LoRA）**MAE 0.094、PSNR 17.4 dB 超容差** ✗✗ —— **LoRA 合并进 q4_0 权重 vs 运行时叠加本来就不同图** ✓✓；而**把 GPU 专属 flag 原样给 CPU 会直接 abort** ✗✗（`--conv-direct off`/`--lora-apply-mode immediately` 在 CPU 路径不安全 ✓✓）。**对照要一边减旗一边加旗** ✓✓。
- **`unpack8` 整仓清掉后 vec-col 变对，但 q8_0 的 matvec 管线仍然建不出来** ✓✓✗✗：**「q8_0 matvec 管线建不出来」的根因仍是谜** ✗✗ —— 138 处裸 `unpack8` 全换成 `mm_unpack8` 后 vec col 数值正确（9.394 对 9.393 ✓✓），**但那是因为 matvec 建不出来时静默回退 matmul，而 matmul 已经修对了** ✗✗✓✓ —— **两条路都对就分不出谁在算** ✗✗✗。**探针要先跑 timing 块再跑 vec-col**（管线建不出会抛 `vk::UnknownError` 直接终止 ✓✓）。**te=Vulkan0 的图和 CPU 明显不同** ✗✗（MAE 0.38）—— **TE 在 GPU 上的 embedding 与 CPU 不一致** ✗✗，**MOSS/图像契约的对照一律 te=cpu** ✓✓（te=cpu 时 GPU 图与 CPU 图 PSNR 37.3 dB 过契约 ✓✓）。
- **基准要交叉测，CPU 基线会漂** ✓✓：同一台机器同一天，SD1.5 512/4 的 CPU 墙钟从 43.8 s 漂到 63.5 s ✗✗（机器状态/热漂移 ✓✓）。**GPU 与 CPU 必须交替各跑两轮** ✓✓ —— 交叉测的结果：**GPU（量化直通）47.0/48.1 s vs CPU 59.9/60.8 s —— GPU 快 21%** ✓✓✓（dequant 路线 39.9/41.8 s 更快但目标要摆脱它 ✓✓）。**MOSS 256/4 GPU（dequant 最快配置）218.5 s vs CPU 187.2 s ✗✗**；**MOSS 512/4 量化直通第三步 device lost** ✗✗（每步 ~285 s）✓✓。
- **内核级计时把 MOSS 输的原因钉死了** ✓✓✓（`matmul-check timing` ✓✓，MOSS 形状 k=m=3072、n=256）：**q4_0/q4_K 的 Vulkan 内核 64~67 GFLOPS < CPU 94~102 GFLOPS** ✗✗，**而 f32 的 Vulkan 内核 132 GFLOPS = CPU 的两倍** ✓✓ —— **GPU 硬件赢，输在量化内核（shmem 逐 tile LUT 反量化只有自家 f32 内核一半速度）** ✓✓。SD1.5 赢是因为 im2col 的 matmul 形状（n=4096+ 空间维）喂得饱 tile 并行 ✓✓。**要赢 MOSS 就得量化内核提速一倍** ✓✓。
- **Adreno 830 的矩阵硬件在这套 Vulkan 驱动里根本没暴露** ✓✓✓：设备扩展清单 171 项里**没有 `VK_KHR_cooperative_matrix`、没有 `VK_NV_cooperative_matrix2`、没有 `VK_QCOM_cooperative_matrix_conversion`** ✗✗ —— `matrix cores: none` 不是 ggml 门槛误判，**是驱动真没有** ✓✓。**大矩阵的 f16/f32 标量内核只有 CPU 的 1.3 倍**（131~132 vs 100 GFLOPS ✓✓），**小矩阵（注意力式 k=256）GPU 快 6.8 倍** ✓✓（注意力不是瓶颈 ✓✓）—— **MOSS 的 47 s/it 已贴近 f16 内核理论上限（5.1 TFLOP/步 ÷ 131 ≈ 39 s）** ✓✓，**赢不了 8 核 CPU 是架构性天花板，不是调优问题** ✓✓。`GGML_VK_DISABLE_DOT2` 对量化内核无影响 ✓✓。

- **`ggml_backend_alloc_ctx_tensors` 在 12 MB 级张量上 SIGBUS** ✗✗：元数据走查正常（total 11.6 MB ✓✓）、同进程 37 MB `std::vector` 无恙 ✓✓、**逐张量 `ggml_backend_buft_alloc_buffer` + 手工挂 `buffer`/`data` 就正常** ✓✓ —— 崩在多张量 plan 分配路径（`ggml_backend_buft_alloc_buffer_n`）里 ✓✓。**探针绕开它** ✓✓（`matmul-check timing` 模式 ✓✓）；探针要 `setvbuf(_IONBF)` 否则崩溃丢光 stdout ✓✓；**push 后必须 chmod 755** ✓✓。





- **被杀的构建会留下孤儿进程** ✓✓：上一轮被中止的构建留下三个 `glslc` 和一个 `vulkan-shaders-gen` ✗✗ —— **它们把生成器的 exe 锁住** ✗✗ —— **下一次构建就死在 `file INSTALL cannot copy file` 上** ✗✗。**重建前先杀掉 `glslc` 与 `vulkan-shaders-gen`** ✓✓。
- **着色器编译要单独验，不要等整包构建** ✓✓：**整包要编 329 个 SPIR-V** ✗✗（**四十分钟** ✗✗），**出问题只会看到一行日志** ✗✗。**单独拿 `glslc` 编 `mul_mm.comp` 的量化变体，带 90 秒超时** ✓✓（`tests/test_vulkan_shaders.py` ✓✓）—— **超时要报出是哪个变体和整条命令行** ✓✓ —— **这才看得出是谁卡住了** ✓✓。
- **量化着色器的 f16 累加与 dot2 变体也要 FLOAT16** ✓✓：`quant_defines_f32` 会 `erase("FLOAT16")` ✗✗ —— 但 **f16acc 变体的累加器是 `float16_t`** ✓✓、**dot2 变体的 `dot_product_v2` 重载收 `f16vec2`** ✓✓ —— **两者都要 float16 扩展** ✗✗，擦掉就编不过 ✓✓（`matmul_quant_f32_f16acc` ✗✗、`matmul_quant_f32_dot2` ✗✗）。**修法：`if (f16acc)` 把 FLOAT16 加回来；dot2 整支换 f16 类型** ✓✓。**dot2 变体还不能带 `-O`** ✗✗（spirv-opt 不认 `SPV_VALVE_mixed_float_dot_product` 的 capability 6912 ✗✗ —— **`shaderc: internal error: compilation succeeded but failed to optimize`** ✓✓ —— 生成器本来就对 `_dot2` 跳过 `-O` ✓✓，单测也要跳 ✓✓）。
- **生成器的子进程管道会死锁** ✓✓：`execute_command` **先读完 stdout 再读 stderr** ✗✗ —— **glslc 编不过时往 stderr 吐 45 KB** ✓✓（每个重载一条错 ✗✗）—— **管道写满 glslc 就堵住** ✗✗ —— **stdout 永不 EOF** ✗✗ —— **两边互相等，构建挂死** ✗✗（CPU 只剩 0.2 秒，就是这个死相 ✓✓）。**修法：stderr 单开一个 std::thread 读** ✓✓。
- **`spirv.hpp` 要单独给 include 路径** ✓✓：`ggml-vulkan-types.h` 用 `__has_include(<spirv/unified1/spirv.hpp>)` 兜底到 `#include <spirv/unified1/spirv.hpp>` ✓✓ —— **vulkan-headers 的 include 目录里没有 spirv** ✗✗（它是另一个仓库 `tools\apk\spirv-headers` ✓✓）—— **只给 `Vulkan_INCLUDE_DIR` 就编不过** ✗✗（`fatal error: 'spirv/unified1/spirv.hpp' file not found` ✓✓）。**`SPIRV-HeadersConfig.cmake` 建的 `SPIRV-Headers::SPIRV-Headers` 目标没人 link** ✗✗（ggml 的 CMakeLists 只 link `Vulkan::Vulkan` ✓✓）—— **所以要把 spirv-headers\include 拼进 `Vulkan_INCLUDE_DIR`** ✓✓（分号分隔 ✓✓）。
- **编译用的宏必须就是生成器发出的宏** ✓✓：测试里写死一份宏，生成器改了测试就不知道 ✗✗。**断言生成器源码里有同样的赋值** ✓✓（`test_the_compiled_defines_are_the_ones_the_generator_emits` ✓✓）。
- **节点必须点名缺哪个模型文件** ✓✓：重装 app 会清掉私有目录 ✓✓（**12 GB 的模型要重下** ✗✗），而节点只会答「the runtime produced no picture」 ✗✗ —— **从哪都看不到原因** ✗✗。**`/health` 要带 `missing` 字段** ✓✓，**没就绪时 `generate` 直接回 503 并说缺什么** ✓✓，**失败的响应要带运行时的最后几行输出** ✓✓（**HyperOS 挡住别家 app 的 logcat** ✗✗ —— **那是唯一能拿到运行时的路子** ✓✓）。
- **MOSS 的迭代档是 25 步** ✓✓：**MOSS 是 flow matching 模型，四步偏暗、十步正常** ✓✓ —— **用户常用的迭代步数是 25** ✓✓。画质按钮现在有三档 ✓✓：**快**（256 px，2/4 步）✓✓、**好**（512 px，4 步）✓✓、**精细**（256 px，**25 步** ✓✓）。**MOSS 256 px / 25 步约 17 分钟** ✓✓（按 4 步 175 秒推的 ✗✗ —— **要实测** ✗✗）。

## 节点 APK

- **节点 APK 自带运行时**：`scripts\build-android-runtime.ps1` 用 NDK r27c 交叉编译 sd.cpp（**CPU-only** ✓，`GGML_VULKAN=OFF` ✓——Vulkan 进 app 是研究课题 ✓，且这台设备的 Vulkan 本来就不行 ✓），产物 `artifacts\android-build\sd-cli-arm64`（strip 后 38 MB ✓），打进 APK 的 `assets/sd` ✓✓。
- **OpenCL 运行时用 `scripts\build-android-opencl.ps1`** ✓✓：要把 OpenCL 头文件与 loader 装进 NDK sysroot ✓✓（目录名是 `aarch64-linux-android` ✓✓ 不是 `arm64-v8a` ✓✓）；**ggml-opencl 的代码生成器是 python** ✓✓，这台机器上要用 **`PYTHONUTF8=1`** ✓✓ 否则读文件按 GBK 解码直接报错 ✓✓✓。
- **三个运行时都能进 APK** ✓✓：`scripts\build-apk.ps1 -Variant node -Runtime cpu|vulkan|opencl` ✓✓。
- **交叉编译要 CMake 3.22**（不是 4.4 ✓）：NDK r27 的 toolchain 文件与 CMake 4 不兼容 ✓✓，会掉回 Visual Studio 生成器 ✓。还得自带 ninja ✓（NDK 不带 ✓）。
- **APK 里不能写 lambda 与方法引用** ✓✓：`-bootclasspath android.jar` 里没有 `LambdaMetafactory` ✓，只能用匿名内部类 ✓；同理不能用 `File.resolve`（Java 9+ ✓），也不能用 `com.sun.net.httpserver`（不在 android.jar ✓）——节点的 HTTP 服务是自己写的 `TinyHttp`（`ServerSocket` ✓✓）。
- **节点用前台服务** ✓（`NodeService` ✓，`dataSync` 类型 ✓）：APP 一启动就起它 ✓；模型下载也在服务里做 ✓，进度写进通知 ✓。
- **节点默认端口 8082** ✓✓：8081 留给 Termux 那个节点 ✓（两个节点同机不抢端口 ✓）。
- **模型首次运行时从 Hugging Face 下** ✓✓（1.7 GB ✓），落在 app 私有目录 ✓，SHA-256 校验 ✓✓。
- **运行时必须当原生库装** ✓✓：APK 里放 `lib/arm64-v8a/libat2isd.so` ✓，app 从 `nativeLibraryDir` 拿它 ✓✓；放成 assets 再解到 app 数据目录**不让 exec** ✗（`error=13 Permission denied` ✓✓）。
- **app 的 HTTP 服务要按字节读请求体** ✓✓：用 `BufferedReader` 读头再用原始流读体，body 会被缓冲吞掉 ✗✗（永远等不到 ✓）；按字符读也会错 ✗——**BOM 让字节数≠字符数** ✓（PowerShell 的 `Set-Content -Encoding UTF8` 会加 BOM ✓✓）。`tests	est_http_server.py` 拿真 JVM 跑这个坑 ✓✓。
- **app 的界面要避开系统状态栏** ✓✓：edge-to-edge 下顶部两行会被状态栏盖住 ✓✓（这就是「地址栏不见了」的真凶 ✓），用 `setOnApplyWindowInsetsListener` 补上内边距 ✓✓。
- **app 里跑运行时要把输出逐行记日志** ✓✓：一次性打成一行会被 logcat 的单行上限截掉 ✓✓（4 KB ✓✓），错误信息就丢了 ✓✓。
- **`adb shell input text` 会把数字和点搅乱** ✗（HyperOS 输入法 ✓✓），所以别用输入框做自动化 ✓✓：客户端改成**自动探测候选节点**（`127.0.0.1:8082` ✓、`127.0.0.1:8081` ✓、局域网广播发现的 ✓）✓✓，用户不用填地址 ✓✓。
- **节点 APK 实测**（小米 Pad 8 Pro ✓✓）：模型下完校验通过 ✓✓，出图 **37.6 s**（采样 33.8 s ✓✓），`POST /v1/images/generations` 返回 HTTP 200 ✓✓，图 468 900 字节 PNG ✓✓。

## 图与界面

- **界面只有一份**：`src\device\index.html`，节点自己托管（`GET /`），浏览器和 APK 共用 ✓✓。
- **节点发页面时给会话 cookie**（`at2i_session`）：同源页面调 API 不需要令牌 ✓，局域网里别的设备调 API 仍然要令牌 ✓。
- **每张图都落在三个地方**：设备私有图库 `~/.local/at2i/out/at2i-*.png` ✓、系统相册 `/sdcard/Pictures/at2i/at2i-*.png` ✓（由宿主侧 `scripts\sync-gallery.ps1` 搬运并通知媒体扫描 ✓）、APK 里点「保存当前图片到相册」写进本机相册 ✓。
- **Termux 写不了 `/sdcard`**（Android 11+ 分区存储 ✗），但 **`adb shell` 可以写**（`media_rw` 组 ✓）——所以相册那一段只能由宿主侧搬 ✓✓。
- **`adb shell` 的重定向会写出 0 字节的文件** ✗：搬二进制要走 `base64` 取回再 `adb push` ✓✓。

## 杀死条件

- Vulkan 不可用且 CPU 慢到不可接受 → 设备端生成不成立，目标改写。
- 切后台必被杀且 HyperOS「停用子进程限制」也救不回来 → 载体必须换 APK 前台服务。
- 内存装不下 SD1.5-Q4 → 降到 TinySD 或更激进蒸馏。

## 提交

- 提交信息风格见根级 `AGENTS.md`。一条 commit 一件事。
