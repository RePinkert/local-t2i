# android-t2i 3.1.0

`com.at2i.node` · versionCode 17 · versionName 3.1.0 · minSdk 28 · targetSdk 35

本版把 Hexagon NPU 与 Vulkan GPU 收进同一个 APK，并让界面选择成为出图请求的权威来源。设备自动选择可用引擎，失败直接报错，不静默回退 CPU。

## 本版重点

### 双引擎与高分辨率

- 自动模式按设备能力选择 Hexagon NPU 或 Vulkan GPU；没有可用 Hexagon HTP 的设备走 Vulkan。
- Vulkan 引擎提供 512、768、1024、FHD 与 2K 档位，DiT 分片按档位切换，VAE 走独立 GPU 管线。
- 支持官方 MOSS-Image 底座与自定义底座导入，量化内核可选 INT4 与 W4A8。
- 多 LoRA 可叠加，逐 LoRA 保存强度与触发词；生成时由节点注入触发词。

### 选择权威与档位修复

- 出图请求携带 `width`、`height`、`steps`、`tier`、`aspect`、`accel` 与 `lora`，界面选择不再依赖节点默认值。
- `/settings` 的 Vulkan 转发门槛纳入 `tier`；未知档位返回 400，不再静默归一化成 512。
- `/progress` 按有效引擎返回档位；界面按 `data-engine` 限定档位芯片，像素预算与节点一致。
- 设置回包使用 choice epoch 防止旧回包覆盖新选择；成图尺寸与所选尺寸不符会直接报告。
- 运行期间锁定比例、档位、步数与画质选项，切换档位不会清掉已有成图。

### 稳定性

- 修复 Vulkan trace 序列化与遥测采样线程的并发修改，长任务不会在收尾阶段因 `ConcurrentModificationException` 失败。
- `CPU_ALLOWED = false` 继续生效；NPU/Vulkan 失败直接返回错误。
- 主线 v4 静态检查已同步，并让 `report/` 生成产物遵守文档豁免规则。

## API 性能

设备：`25060RK16C` · SoC `MT6991` · Vulkan · `w4a8_g128` · 官方底座 `moss_image_sft_int8_convrot`。通过 `/v1/images/generations` 异步提交、`/progress` 轮询，输出 `pixel_healthy=true`。

| 配置 | 模式 | 总耗时 | TE | DiT | VAE | 峰值内存 | 最高温 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512² / 4 步 / guided / seed 43 | resident，TE 缓存命中 | 90.8 s | 0 | 86.8 s | 4.0 s | 7.82 GB | 42.7 ℃ |
| 512² / 12 步 / guided / seed 42 | stream，冷 TE | 274.8 s | 17.6 s | 250.7 s | 5.0 s | 2.06 GB | 38.2 ℃ |
| 512² / 12 步 / guided / seed 42 | resident，TE 缓存命中 | 260.4 s | 0 | 255.6 s | 4.8 s | 8.02 GB | 47.1 ℃ |
| 1024² / 8 步 / guided / seed 42 | stream | 1866.2 s | 20.1 s | 1825.1 s | 19.5 s | 3.0 GB | 47.4 ℃ |

512² / 4 步与上一轮同配置 91.6 s 基本一致。1024² 的上一轮数据为 1621.8 s；本轮是连续测试后的热态单次样本，不能单独据此判定回归。

同一 `prompt`、`seed` 与参数重复生成会得到逐字节一致的 PNG，这是可复现性契约，不是串图。

## 校验

```powershell
python scripts\check.py
python -m pytest -q tests
```

`287 passed, 9 skipped`。APK 为非 debug 构建，签名校验通过。

SHA-256 见同目录 `SHA256SUMS.txt`。安装：

```powershell
powershell -File scripts\install-apk.ps1 -Apk artifacts\release\at2i-3.1.0.apk
```

## 已知限制

- 1024² 以上档位在 Vulkan 上耗时较长，内存不足时会从 resident 切到 stream。
- 本版性能表来自单台 MT6991 设备；Hexagon 路径未在本轮 API 性能测试中复测。
- 免 Root 设备无法读取完整 GPU 负载与温度，面板只能使用可读取的遥测项。
