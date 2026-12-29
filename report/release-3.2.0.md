# android-t2i 3.2.0

`com.at2i.node` · versionCode 18 · versionName 3.2.0 · minSdk 28 · targetSdk 35

本版在 Hexagon NPU / Vulkan 双引擎之上，为 MediaTek NNAPI NPU 加入 W8 Fast DiT 路径，并补齐 LoRA 合并、后台缓存构建与零画质退化优化。

## 本版重点

### NPU Fast DiT（W8）

- 在具备 MediaTek NNAPI NPU 且存在原始 DiT 权重时自动启用；后台把 MOSS-Image DiT 与当前 LoRA 合并为 `dit_w8.bin`，模型或 LoRA 改变后自动失效并重建。
- NNAPI 侧执行 int8 linear 与 attention；激活按 token 逐行量化，修复整块共用 scale 导致的 FHD 模糊，384×672、640×1280 与 1088×1920 均与参考输出对齐。
- attention 使用 4 个 NPU worker + 6 个 CPU softmax worker、持久线程池与 10-slot 流水线；NPU worker 固定高频核，softmax 按 4 低频 + 2 高频分配，离开 attention 后恢复原亲和。
- 8 步加速 LoRA 路径启用 5-of-8 缓存（实际执行步 1、2、3、5、7），输出与上一版 5-of-8 基线逐字节一致。4-of-8、attention 复用、K/V 池化等可见退化方案均未进入本版。
- 每个 pass 复用工作缓冲，FFN up/gate 的四个 4096 列切片固定给对应图像 worker，纯 CPU 阶段使用 8 线程；FHD Prompt #2 由此再降 29.2 s。

### 默认行为与工具

- 未手动配置 LoRA 且已安装 `moss_accel_default` 时，自动启用该加速 LoRA；未启用加速 LoRA 时默认采样模式为 `full`。显式传入 `accel` / `steps` / `use_loras` 仍以请求为准。
- `scripts/dev-phone.py` 新增 `--no-lora` 与 `--async-poll`，便于复现无 LoRA 与异步轮询路径。
- 构建补齐 `libat2i_fast_dit.so`、LoRA 合并模板与 W8 编译链；`CPU_ALLOWED = false` 保持不变，NPU/Vulkan 失败直接报错，不回退 CPU。

## API 性能

设备：`25060RK16C` · SoC `MT6991` · NNAPI Fast DiT（`nnapi_fast_dit`，`w4a8_g128`）· MOSS-Image · `steps=8`、`cfg=1.0`、`seed=42`、`moss_accel_default`。通过 `/v1/images/generations` 异步提交，输出 `pixel_healthy=true`。

| 配置 | 输出 | 5-of-8 基线 | 本版 | 变化 | 输出一致性 |
| --- | --- | ---: | ---: | ---: | --- |
| 1088×1920 Prompt #2 | PNG | 440.8 s | **411.6 s** | −6.6% | 与基线逐字节一致 |

FHD 分项：TE 24.5 s、DiT 353.1 s、VAE 32.8 s；5 个实际 pass 为 63.4 / 66.0 / 68.8 / 68.4 / 70.4 s。基线为 71.2 / 74.3 / 74.0 / 73.8 / 72.6 s；平均 linear 28.1 → 23.8 s，elem 4.0 → 3.3 s。FHD 输出 SHA-256 为 `c5f67c953961d740bf9cbf13d30b2cb579690cf5c16347e763ff1cbb7059a44d`。性能数据来自同源码的 debug 构建；非 debug release APK 已安装并核对版本，未重复 FHD 长测。

## 校验

```powershell
python scripts\check.py
python -m pytest -q tests
```

`291 passed, 9 skipped`。APK 为非 debug 构建，versionCode 18 / versionName 3.2.0，签名校验通过；release APK 已安装到测试设备并核对版本。

SHA-256 见同目录 `SHA256SUMS.txt`。安装：

```powershell
powershell -File scripts\install-apk.ps1 -Apk artifacts\release\at2i-3.2.0.apk
```

## 已知限制

- FHD Prompt #2 仍为 411.6 s，未达到 300 s 目标；其余两条测试 prompt 与样张各自画幅尚未做本版完整 8 步验收，640×1280 本版亦未复测。
- Fast DiT 依赖 MediaTek NNAPI NPU 与原始 DiT 权重；不满足条件时走原有 Vulkan/Hexagon 路径。5-of-8 缓存仅用于 8 步且启用加速 LoRA 的请求。
- 即时生成仍受设备温度影响；免 Root 无法读取完整 NPU/GPU 负载与 SoC 结温。Vulkan 与既有 Hexagon 路径本版未重新做全量性能基线。
- 本版未引入 Linux 构建环境，也未启用 LiteRT/Neuron SDK 的 AOT 路线。
