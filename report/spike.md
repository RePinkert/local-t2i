# MOSS-Image 在平板上的实测记录

只保留 NPU 时期（2026-12-03 起）的记录；GPU / Vulkan 时期的完整实测在 `report/spike-gpu-era.md`，其中仍然有效的硬结论（DSP 的 3.13 GiB 可寻址上限）见该文件末节。

## 2026-12-03 NPU 路线打通：HTP 出图正确，1024² 4 步 155 s、16 步 287 s

**结论先行**：HTP 此前「白图」不是数值精度问题，是 ggml-hexagon 把「这份权重已经重打包成 tile 布局」记在了**会失效的键**上。修好后 1024² 在 NPU 上出图完全正确。

### 三块算力的 matmul 实测（test-backend-ops，m=4096 n=512 k=14336，每次 60.13 GFLOP）

| 后端 | q4_0 | f16 | q4_K | q2_K |
| --- | --- | --- | --- | --- |
| Vulkan0 | 109.98 GF | 138.35 GF | 112.22 GF | 108.91 GF |
| GPUOpenCL | **2.19 TF** | 719 GF | 1.63 TF | 2.06 TF |
| HTP0（NPU） | **10.33 TF** | 7.94 TF | 未测 | 未测 |

**Vulkan 在这块 Adreno 830 上只有 OpenCL 的 1/20、NPU 的 1/94。** 「Vulkan 优先」在该机器上与性能目标是相反的；Vulkan 唯一的价值是它与 OpenCL 之间的可移植性，不是速度。三块算力的排序是 NPU ⋙ GPU(OpenCL) ⋙ GPU(Vulkan) ≈ CPU。

### HTP 正确性：16165 项通过，失败项与 MOSS 无关

`test-backend-ops test -b HTP0`（对照 CPU）只有三类失败：

| 算子 | 现象 | 与 MOSS 的关系 |
| --- | --- | --- |
| POOL_2D | 2 例 inf 失配 + 2 例 avg 误差 100~290 | 不用（VAE 走 CPU） |
| GATED_DELTA_NET | 误差 1e-6~1e-3（容差 1e-7） | 不用（RNN 类） |
| FLASH_ATTN_EXT | 仅 `mask=1`（causal）4 例，误差约 0.1 | **无 mask 的全部通过**，扩散用的正是无 mask |

### 白图的三个真 bug（都在 `ggml-hexagon`）

1. **重新上传的权重不再重打包**。`set_tensor` 只在「满长写入」时重打包；权重被重新流式加载后旧 `TILED` 标记仍在，`ggml_hexagon_tensor_repack` 直接早退，NPU 就把裸字节当 tile 读 → 第 2 步起变质。
2. **标记表以 `ggml_tensor*` 为键**。sd.cpp 会给同一份字节另建 tensor 对象（图里的那份），标记随之丢失 → 同一步内被重打包两次。改成 **(数据地址, 张量名)** 双键，并让 `init_tensor` 清掉该地址的旧记录。
3. **节点计划缓存跨步复用**。`graph_compute` 只要 `graph->uid` 相同就复用 `cached_nodes`，而分段流式加载会让权重缓冲区换地址，计划里的指针和 kernel 选择就全指向旧内存。加了**权重代次（epoch）**：每次权重上传、每次缓冲区释放都自增，命中缓存前比对。

第 1、2 条决定了「不显式 `--max-vram` 时三步以上也正确、显式给小值每步重流式加载就崩」这个现象。

**仍未解决**：显式 `--max-vram`（256² 上 2.4/2.8/3.0 都一样）第 3 步崩成纯白；自动 fit 正常。**当前可用配置是不传 `--max-vram`。**

### 1024² 端到端实测（Q4_0 + 4 步蒸馏 LoRA / 基础模型，seed 42，同 prompt）

| 配置 | 采样 | VAE | 端到端 | 产物 | 备注 |
| --- | --- | --- | --- | --- | --- |
| 4 步 LoRA，cfg1 | 61.12 s | 87.41 s | **155 s** | `htp_lora4_1024.png` | 有效灯塔；OpenCL 同配置 314 s |
| 16 步基础，cfg1 | 190.24 s | 91.87 s | **287 s** | `htp_1024_16step_cfg1.png` | 构图成立但整体发红、颗粒重 |
| 16 步基础，cfg3 | 413.49 s | 98.08 s | **548 s** | `htp_1024_16step_cfg3.png` | 画质合格，超 400 s 37% |
| 256² 4 步 LoRA | 7.4 s | 3.9 s | 16 s | `ab_htp256.png` | 与不分段参考逐像素一致（MAE 0.0000） |

同 seed 同 prompt 重跑 1024² 4 步 LoRA：**MAE 0.0000、PSNR ∞、逐字节一致**，满足项目「同配置可复现」的判据。VAE 时间在 77~98 s 之间随温度/负载浮动。

**单步 11.9 s 的 NPU 时间账**（1024²，FA 开，`GGML_HEXAGON_PROFILE=1` 汇总 11.9 s，与墙钟几乎相等，说明主机侧没有空转）：

| 项 | 时间 | 占比 |
| --- | --- | --- |
| MUL_MAT | 3.92 s | 33% |
| FLASH_ATTN_EXT | 2.61 s | 22% |
| 逐元素（MUL/SCALE/ADD/CONT/TANH/SIGMOID 等） | 5.36 s | **45%** |

逐元素合计已超过矩阵乘，是下一轮最大的杠杆：3072×4096 的激活逐个算子全量读写，1700 次算子就是百 GB 级带宽。

### 16 步 ≤400 s 的算术

- cfg1：16 × 11.9 + 92 = **287 s 达标**，但无引导，画质不合格。
- cfg3：16 × 25.8 + 98 = **548 s 不通过**，超出 400 s 37%；cfg>1 在 sd.cpp 里就是 cond+uncond 两次前向，任何 cfg 值代价都一样。
- 要在 cfg3 下进 400 s，单步得从 **25.8 s 压到 19 s 以下**（单次前向 12.9 s → 9.5 s），即砍掉 26% 的单步时间。

### VAE 是固定成本，四条路都试过了

| 尝试 | 1024² 解码 | 结果 |
| --- | --- | --- |
| CPU（默认线程） | **91.9 s** | 基线 |
| CPU `-t 4` | 122.8 s | 更慢 |
| CPU `-t 8` | 91.8 s | 持平 |
| CPU `--vae-tiling --vae-tile-size 512` | 190.3 s | 更慢 |
| `vae=GPUOpenCL` | 160.3 s | **更慢且 `vae decode compute failed`** |
| `vae=Vulkan0` | — | 3 s 内崩溃 |

结论：1024² 的 VAE 只能留在 CPU，92 s 是该设备的硬成本。

## 2026-12-03 第二轮：功耗档位是关键变量，16 步 548 s → 478 s

### NPU 功耗档位：BURST 会热掉速，SUSTAINED 稳得住

`GGML_HEXAGON_POWER_MODE`（0~7，默认 7=BURST）：

| 档位 | 16 步 cfg3 采样 | 端到端 | 判读 |
| --- | --- | --- | --- |
| 7 BURST（默认） | 413.49 s（25.8 s/步） | 548 s | 前几步 20 s，后面热到 24.7 s/步 |
| **6 SUSTAINED_HIGH_PERFORMANCE** | **378.25 s（23.6 s/步）** | **478 s** | 掉速更小 |

6 分钟以上的连续 NPU 负载会把 BURST 档的稳态速度从 ~20 s/步拖到 ~24.7 s/步；SUSTAINED 档不追瞬时峰值，整段更快 **70 s（13%）**。

### CPU 后端按 armv8.2+fp16+dotprod 重编

原构建的 `GGML_CPU_ARM_ARCH` 是空的，即按 armv8-a 基线编译，没用上这颗 SoC 的 fp16 与 dotprod。改成 `-DGGML_CPU_ARM_ARCH="armv8.2-a+fp16+dotprod"` 后就地重配 `build/` 成功（新目录会因为 Hexagon SDK 的 `PREBUILT_LIB_DIR` 为空而配置失败，必须复用已有构建目录）。

同热态的 A/B（各跑一次、中间冷却 2 min）：

| 二进制 | 文本编码 | VAE 解码 |
| --- | --- | --- |
| 基线 armv8-a | 3698 ms | 79.42 s |
| armv8.2+fp16+dotprod | **3375 ms（−8.7%）** | 80.26 s（持平） |

**VAE 不受益**：把它换成 q8_0 权重只快 3%，换 f16 只快约 5% —— 说明 VAE 的瓶颈不是矩阵乘，而是 im2col 与逐元素访存。

### VAE 上 NPU：能跑，但慢一倍以上

`--backend vae=HTP0 --vae-tiling`（1024² f32 要 5 GB，分块才塞得进 3.13 GiB）：

| 配置 | VAE 解码 |
| --- | --- |
| CPU（基线） | 93.9 s |
| HTP0，tile 512 | 152.8 s |
| HTP0，tile 256 | 244.3 s |

NPU 上没有可用的 conv 路径（日志：`conv2d direct auto: HTP0 -> off (no implicit GEMM path)`），分块又把开销放大。**VAE 继续留在 CPU。**

### 主机侧已经查不出油水了

给 `graph_compute` 加了计时器：

| 项 | 实测 |
| --- | --- |
| 权重 repack | 0.1 ms |
| 融合标记 | 0.3~0.6 ms |
| kparams 求解（3323 节点） | 1.0~1.3 ms |
| enqueue（首步 2390 节点 / 后续） | 48.8 ms / 1.2 ms |

**计划与提交合计不到 3 ms**，不是瓶颈。节点缓存虽然因为 `graph->uid` 每步都变而从不命中，但重规划只要 2 ms，所以之前怀疑的"缓存失效"并不成立。

单步 12 s 的构成因此是：DSP 侧算子 9.98 s + **DSP 侧算子间隙 1.9 s** + 主机 < 0.1 s。

### 其它排除项

- **MOSS 不支持部分 CFG 区间**（只有 minit2i 有 `cfg_interval`），所以「前几步不用 CFG」这条路不存在。
- `--batched-cfg` 默认已开。
- `GGML_HEXAGON_FA_SPLIT=0` 更慢（92.25 s vs 89.34 s）。
- `--cache-mode easycache` 在 1024² 不省（94.48 s vs 89.34 s），阈值不触发。

### 当前最好结果与差距

**1024²、16 步、cfg3、NPU、SUSTAINED 档：477 s**（采样 375.56 s + VAE 94.23 s + 其他 6 s），产物 `artifacts/htp_1024_16step_cfg3_best.png`；同配置多轮实测 469~498 s。

距 400 s 还差 77 s，按算子账只能从这三处出：逐元素（109 s/32 次前向）、DSP 算子间隙（61 s）、FA（83 s）。**这三项都要写 DSP kernel（原生 RoPE kernel、广播 affine 融合、HMX 版 FA），不是调参能到的。**

## 2026-12-03 第三轮：只在前 8 步做 CFG —— 16 步压到 381 s，达标

### 关键发现：`guidance_schedule` 真的会跳过负向分支

sd.cpp 有一个没写进主帮助文本的采样参数：

```
--extra-sample-args "guidance_schedule=<scale>x<步数>+<scale>x<步数>+..."
```

`parse_guidance_schedule()`（`src/runtime/guidance.cpp:127`）把它解析成每步的 CFG 比例。**当某一步的 scale 是 1 时，那一步不会跑 uncond 分支** —— 512²/8 步实测：全引导 44.4 s，`3x4+1x4` 34.8 s，**−22%**。

这就是标准的「CFG 区间」做法（Flux/SD3.5 都在用），只是 MOSS 的 `minit2i` 之外没有暴露成显式参数。

### 哪个区间最好：前一半引导，后一半放手

512²/16 步 cfg3，与全引导的产物比对（MAE / PSNR）+ 采样时间：

| 调度 | 采样 | MAE | PSNR | 判读 |
| --- | --- | --- | --- | --- |
| `3x16`（全引导） | 87.97 s | — | — | 基准 |
| **`3x8+1x8`（前 8 步引导）** | **69.14 s（−21%）** | 7.88 | 27.60 | **构图/色调/质量肉眼一致**，差异只在细纹理 |
| `1x8+3x8`（后 8 步引导） | 69.45 s | 26.55 | 17.15 | 画面崩坏 |
| `1x4+3x8+1x4`（中间引导） | 68.71 s | 23.56 | 17.65 | 画面崩坏 |
| `3x12+1x4` | 80.02 s | 4.25 | 32.86 | 好，但只省 9% |
| `3x10+1x2+3x4` | 85.40 s | 2.91 | 36.34 | 最接近基准，只省 3% |

**引导必须落在高噪声段（前段）**：放在后段或中间会毁图，这是流模型的典型特性。

### 1024² 实测：381 s，且逐字节可复现

```
GGML_HEXAGON_POWER_MODE=6 ./sd-cli9 ... --cfg-scale 3 --steps 16 -W 1024 -H 1024 \
  --tensor-type-rules "^vae\.=f16" \
  --extra-sample-args "guidance_schedule=3x8+1x8"
```

| 项 | 数值 |
| --- | --- |
| 采样 | 282.17 s（26 次前向，8 步有引导 + 8 步 cfg1） |
| VAE | 92.05 s |
| **端到端** | **381 s 通过 低于 400 s** |
| 复现 | 同 seed 重跑 **381 s / 2,731,233 B，MAE 0.0000** |
| 与全引导 16 步的差异 | MAE 7.02 / PSNR 27.83 dB（同一构图与色调，细纹理更硬） |

产物 `artifacts/htp_1024_16step_381s.png`。

## 2026-12-04 第四轮：真正毁画质的是 Q4_0 —— 换回 Q4_K

用户拿了一张同题材的高质量参考图，指出我们的产出"差距非常大"。拆开测了一遍：

### 先排除了三个嫌疑

| 嫌疑 | 做法 | 结果 |
| --- | --- | --- |
| CFG 区间毁了质量 | 同 prompt/seed，16 步全引导（578 s）对比半引导（462 s） | **画质几乎一样**，区间不是元凶 |
| 步数不够 | 同上，16 步已经是模型推荐步数 | — |
| 强度不够 | cfg 5 会崩，未采用 | — |

### 真凶：Q4_0 权重

同 prompt、同 seed、同 16 步 cfg3、同 VAE，只换权重文件，512² 对照：

| 权重 | 采样 | 观感 |
| --- | --- | --- |
| `moss_sft_q4_0.gguf`（旧的旁路量化） | 109.8 s | 方块状色块拼贴，像马赛克，没有撕纸毛边与层叠 |
| `MOSS-Image-SFT-Q4_K.gguf`（**清单里的正牌权重**） | **101.6 s** | 真拼贴：撕纸毛边、纸片层叠、橱窗内桌椅人影、红脸红鞋、纸条长影 |

两图 MAE 53.29、PSNR 11.08 dB——不是同一个东西。

**关键在于：`moss_sft_q4_0.gguf` 根本不在 `models/models.manifest.json` 里**，清单里的 DiT 一直是 `moss-image-sft-q4-k-gguf`。前面几轮为了跑通 NPU 用的是设备上那个旁路 Q4_0，等于在一份非正规权重上调了整天性能。

### Q4_K 在 NPU 上能跑，代价约 35 s

| 配置（1024²、16 步、CFG 区间） | Q4_0 | Q4_K |
| --- | --- | --- |
| 灯塔 prompt | 381 s | **416 s** |
| 海报 prompt（长 prompt，TE 59 s） | 462 s | 513 s |

单次前向 11.7 s → 12.3 s（+5%），因为 Q4_K 每步要读更多权重。

### 一个新坑：Q4_K 挤占 RAM，VAE 可能分配失败

1024² 全引导那次报：

```
RAM graph capacity exceeded. Requested 5236588608 bytes, 4669018112 bytes available
vae segment 1/1 (graph) failed during workspace allocation
```

Q4_K 比 Q4_0 多占约 160 MB，VAE 的 5.24 GB 工作区就挤不下了。**这不是必然发生**——同样配置的单步跑就成功（102.5 s），属于余量太薄的抖动。兜底手段是 `--vae-tiling --vae-tile-size 512`，但 VAE 会从 102.5 s 涨到 199.7 s。

### 结论

- **默认权重改用 `MOSS-Image-SFT-Q4_K.gguf`**，不要再拿 `moss_sft_q4_0.gguf` 出正式图。
- 灯塔 prompt 在 Q4_K + CFG 区间下是 **416 s**，比 400 s 线多 16 s。
- 长 prompt（2000+ 字符）会额外付 **约 59 s 的文本编码**（CPU 上的 Qwen3.5-9B IQ2_XXS），这是目前长提示词进 400 s 的主要障碍。

### 本轮试过但无效的（省得重复）

| 尝试 | 结果 |
| --- | --- |
| `GGML_HEXAGON_OPBATCH=4096/8192` | 更慢（47.2 s vs 44.7 s @512²/8 步），把交接里的「批量放大减少 flush」证伪 |
| `GGML_HEXAGON_FA_SPLIT=0` | 92.25 s vs 89.34 s，更慢 |
| `--cache-mode easycache` 1024² | 94.48 s vs 89.34 s，阈值不触发、只剩开销 |
| VAE `q8_0` 权重 | 只快 3% → 说明 VAE 不卡在矩阵乘 |
| VAE `f16` 权重 | 快约 5%，**且与 f32 逐像素一致**（保留） |
| VAE 上 NPU（tile 512/256） | 152.8 s / 244.3 s，NPU 无可用 conv 路径 |
| CPU 后端 armv8.2+fp16+dotprod | 文本编码 −8.7%，VAE 持平，但**改变同 seed 出图（对旧产物 MAE 3.0）** → 为可复现性回退 |
| 节点缓存失效分析 | 缓存确实从不命中（uid 每步都变），但重规划只要 2 ms，不是瓶颈 |

## 2026-12-04 第五轮：文本编码上 NPU —— 长 prompt 72 s → 15 s

### 做法

同权重（`MOSS-Image-SFT-Q4_K.gguf` + `Qwen3.5-9B-UD-IQ2_XXS.gguf`）、同 seed 42、`sd-cli9`、1 步 cfg3、`--diffusion-fa`、VAE f16。只换 `--backend`：

```
BACKEND=diffusion=HTP0,te=cpu,vae=cpu   /data/local/tmp/bench/run_any.sh TAG 512 512 1 3 --diffusion-fa --tensor-type-rules "^vae\.=f16"
BACKEND=diffusion=HTP0,te=HTP0,vae=cpu  同上
```

长 prompt 为 `prompt_gospel.txt`（2425 字节），短 prompt 为 `prompt16.txt`（38 字节）。cfg3 时 sd.cpp 会算两张条件图（正、负），下表为两张的耗时。日志与产物在 `artifacts/te/`。

### 文本编码耗时（condition graph，毫秒）

| 配置 | prompt | 尺寸 | 正向 | 负向 | 合计 |
| --- | --- | --- | --- | --- | --- |
| te=cpu | 长 | 512² | 56377 | 1402 | 57.8 s |
| te=HTP0 | 长 | 512² | 13072 | 947 | 14.0 s |
| te=cpu | 长 | 512² | 65679 | 1412 | 67.1 s |
| te=HTP0 | 长 | 512² | 15708 | 1045 | 16.8 s |
| te=HTP0 | 长 | 1024² | 13723 | 1023 | 14.7 s |
| te=cpu | 长 | 1024² | 70676 | 1680 | 72.4 s |
| te=cpu | 短 | 512² | 4827 | 1688 | 6.5 s |
| te=HTP0 | 短 | 512² | 3531 | 1151 | 4.7 s |
| te=cpu | 短 | 512² | 5209 | 1672 | 6.9 s |
| te=HTP0 | 短 | 512² | 3268 | 1161 | 4.4 s |

运行顺序：长 512² 为 NPU、CPU、NPU、CPU（表内按 CPU、NPU 并列），随后长 1024² 为 NPU、CPU，短 prompt 为 NPU、CPU、NPU、CPU。长 prompt 降幅 76%~80%（判据是降一半以上，成立）；短 prompt 降幅 28%~36%，绝对值只有约 2 s，不成立也无所谓。

### 三件事

| 问题 | 结论 | 证据 |
| --- | --- | --- |
| 撞 vmem 上限吗 | 没有。6 次长 prompt 与 4 次短 prompt 运行的日志里均无 error、fail、abort、exceed，退出码 0 | 日志 `HTP0 op batching: n-bufs 64 n-tensors 8206 n-ops 2048 vmem 3347095552`；TE 权重 2365.47 MiB 加载 1.60 s（`copy_to_backend` 0.46~0.79 s），随后 DiT 的 378 张量 2.62~2.85 s 装完，与 te=cpu 的 2.84~3.07 s 持平。TE 与 DiT 合计超过 3.13 GiB 窗口，DiT 能装进来说明 TE 已被释放 |
| DiT 阶段被拖慢吗 | 没有，反而略快（热漂移范围内） | 512² 1 步采样：te=cpu 9.51 / 9.74 s，te=HTP0 8.72 / 9.04 s；1024² 1 步（cfg3，两次前向）：te=cpu 29.94 s，te=HTP0 26.85 s |
| 语义一致吗 | 一致 | 同 seed 重复运行逐字节相同（te=cpu 与 te=HTP0 各自 MAE 0.000）。te=cpu 对 te=HTP0：长 512² MAE 1.02 / PSNR 40.38 dB，长 1024² MAE 1.48 / PSNR 38.27 dB，短 512² MAE 1.21 / PSNR 41.98 dB，均满足 MAE ≤ 2/255 与 PSNR ≥ 35 dB |

不逐像素一致的原因是 CPU 与 NPU 的 IQ2_XXS 反量化与累加顺序不同，嵌入有微小数值差，不是语义差。

### 端到端

单步 1024² 长 prompt 整进程：te=cpu 187 s，te=HTP0 124 s（−63 s）。

完整 16 步实测（长 prompt、1024²、cfg3、`guidance_schedule=3x7+1x9`、te=HTP0）：

| 项 | 数值 |
| --- | --- |
| 文本编码 | 15.97 s + 1.08 s |
| 采样 | 306.27 s |
| VAE | 89.82 s |
| **端到端** | **415 s**（产物 `artifacts/te/fullN.png`，3,041,599 B） |

此前同类长 prompt（海报）为 513 s，现降 98 s，仍比 400 s 线多 15 s。采样 306 s 比灯塔 prompt 的 282 s 高约 9%，原因未单独验证，可能是 DiT 序列随 prompt 变长，也可能是热漂移。

### 附带发现：`GGML_HEXAGON_POWER_MODE=6` 实际没生效

本轮日志（`artifacts/te/` 下的 `teC1`、`teN1` 等）里都有：

```
ggml-hex: unknown GGML_HEXAGON_POWER_MODE '6', falling back to 'burst'
[I] ggml: ggml-hex: HTP0 power mode: burst
```

`sd-cli9` 这一版只认名字（`ggml-hexagon-fastrpc.cpp` 的 `g_htp_power_mode_names`），数字被忽略。前面所有「SUSTAINED 档」的结论，在这个二进制上跑的其实都是 BURST。补测（1024²、10 步、cfg1，burst 与 `sustained_high_performance` 交替各两次）：

| 档位 | 采样 | VAE |
| --- | --- | --- |
| burst | 117.16 s | 87.71 s |
| sustained_high_performance | 133.28 s | 84.54 s |
| burst | 128.64 s | 88.87 s |
| sustained_high_performance | 132.76 s | 84.94 s |

10 步（约 2 分钟）里 sustained 没有收益，burst 两次落在 117~129 s，已有的 16 步 390 s 数字不受影响。「BURST 在 6 分钟以上会热掉速」的说法没有在这个二进制上复现，也没有 16 步长跑的证据，需要时用名字重测 16 步 cfg3。

### 结论

- 默认改 `te=HTP0`，写入 `report/handover.md` 的 §3、§4、§7.2。
- 长 prompt 端到端 513 s → 415 s，短 prompt 省约 2 s。
- 耗时预估：NPU 文本编码约 15 s（长）或 4.5 s（短），APK 不必再为长 prompt 单列 59 s 项。
- 剩余缺口在采样（306 s）与 VAE（90 s），文本编码不再是瓶颈。

## 2026-12-04 第六轮：电源档位 16 步交替复测、APK 接 NPU 与 QNN 单层实测

### 一、Hexagon 电源档位 16 步交替复测

定位 `ggml/src/ggml-hexagon/ggml-hexagon.cpp`：`htp_power_mode_from_str()` 只匹配名字表（`burst`、`sustained_high_performance`、`high_performance` 等），传入数字 `6` 会打印 `unknown GGML_HEXAGON_POWER_MODE '6', falling back to 'burst'`。

用正确名字档位在 1024² / 16 步 / cfg3 / `guidance_schedule=3x7+1x9` / `prompt16.txt` 下交替跑两轮（每轮间隔 60 s，从宿主读 `dumpsys battery` 温度，日志在 `artifacts/power/`）：

| 轮次 | 档位 | 电池温度（前→后） | 采样 | VAE | 端到端 |
| --- | --- | --- | --- | --- | --- |
| 1 | `burst` | 27.3 → 37.6 ℃ | 256.63 s | 87.21 s | **351 s** |
| 1 | `sustained_high_performance` | 32.8 → 37.8 ℃ | 269.19 s | 86.59 s | **362 s** |
| 1 | `high_performance` | 33.9 → 38.1 ℃ | 279.12 s | 86.76 s | **372 s** |
| 2 | `burst` | 33.9 → 38.2 ℃ | 277.57 s | 87.65 s | **372 s** |
| 2 | `sustained_high_performance` | 33.9 → 38.1 ℃ | 279.26 s | 85.78 s | **372 s** |
| 2 | `high_performance` | 33.9 → 38.1 ℃ | 284.50 s | 88.08 s | **380 s** |

6 次运行日志均确认档位生效（无 `unknown` 警告），产物均为 2,112,036 B。同温起点（33.9 ℃）下，`burst`（277.57 s）、`sustained_high_performance`（279.26 s）与 `high_performance`（279.12 / 284.50 s）无实质差异，冷态下 `burst` 更快（351 s）。结论：保持默认 `burst`，不再设置 `GGML_HEXAGON_POWER_MODE`；此前「SUSTAINED 省 70 s」的记录属于温度漂移叠加数字参数失效。

### 二、APK 接 NPU 与结构化 LoRA

- 应用进程（`com.at2i.node`，`ctx=app`，SELinux Enforcing）已实测 `/devices` 返回 `HTP0 (phys=0, virt=0, domain=cdsp:3)`，确认 `untrusted_app` 域可通过随包携带的 `libcdsprpc.so` / `libvmmem.so` / `vendor.qti.hardware.dsp-V1-ndk.so` 访问 HTP v79。
- `ModelStore.java`、`NodeServer.java`、`LoraCheck.java`、`NpuPlan.java` 与 `src/device/index.html` 已整体对齐 NPU：默认 `htp`，命令行固定 `--mmap`、`--backend diffusion=HTP0,te=HTP0,vae=cpu`、`--flash-attn off,diffusion=on`、`--tensor-type-rules ^vae\.=f16`、`guidance_schedule=3x7+1x9`，移除 Vulkan 分片与 `--max-vram`，拒绝 `cpu` / `hybrid` / `Vulkan0*` 请求（400），保留 `CPU_ALLOWED = false`。
- LoRA 结构化接入：`LoraCheck` 用真实底座头（`MOSS-Image-SFT-Q4_K.gguf`）与真实 4 步 LoRA（`moss_sft_4step_rank_64_lora.safetensors`）校验通过（252 模块，rank 64），对异源或维度错配 LoRA 直接返回 400；UI 显示 `+3.35 s/步` 代价；运行失败时去掉 LoRA 在 NPU 上重试一次并在返回与界面明确提示本次未用 LoRA。
- 已签出 `artifacts/at2i.apk`（54.4 MB，内含 stripped `sd-cli9` 与 SHA-256 一致的 `libggml-htp-v79.so`）。实机 `adb install` 遇 HyperOS `INSTALL_FAILED_USER_RESTRICTED`，需在解锁平板屏幕上手动点确认安装。

### 三、QNN 单层 DiT 有界实验（关闭）

使用 QAIRT SDK `2.42.0.251225`，按 MOSS-Image 真实形状（4D NHWC `[1, 64, 64, 3072]`，24 头 × 128，FFN 8192，RMSNorm + AdaLN 调制 + Q/K/V + QK-Norm + RoPE + 多头注意力 + SwiGLU）构建单层 ONNX（`artifacts/qnn/build_moss_block_onnx.py`），编译为纯 HTP v79 FP16 context binary（`moss_block_fp16_v79.bin`，230 MB，75 个 HTP 算子，0 个回退 CPU，`O=3`，8 MB VTCM）。

在设备上用 `qnn-net-run --perf_profile burst --num_inferences 5` 实测（日志 `artifacts/qnn/stage/qnn-profiling-data_0.log` 与 `det_profile.txt`）：

| 项 | QNN HTP v79（FP16） | ggml-hexagon（Q4_K + FA） |
| --- | --- | --- |
| 单层平均耗时（5 次） | **1,540.7 ms**（1,518.1 ~ 1,552.5 ms） | **293 ms**（12.3 s / 42 层） |
| 相对速度 | **0.19×（慢 5.26 倍）** | 1.00×（基准） |
| 单层 DDR 读写（编译器报告） | 读 7.81 GB / 写 1.51 GB（spill 1.43 GB / fill 4.22 GB） | — |

按 detailed 周期剖面（总计 1,118,196,151 cycles，6 HVX 线程）拆解：

| 类别 | QNN 占比与折算耗时 | ggml-hexagon 单层 | 原因 |
| --- | --- | --- | --- |
| 注意力（Q@K^T + Softmax + Attn@V） | 35.8%（~551 ms，其中 `Softmax_0` 占 427.8 ms） | ~62 ms | QNN 无 Flash Attention，805 MB `[24,4096,4096]` 注意力矩阵全量落 DDR |
| 6 个线性层（FP16 MatMul） | 40.1%（~618 ms，单矩阵约 1.8 TF） | ~93 ms（Q4_K，10.33 TF） | FP16 权重体积 4 倍且未走 Q4 定制 HMX kernel |
| 逐元素与布局变换 | 24.1%（~372 ms，含 `Mul_20` 85.6 ms 与 NCHW/NHWC 转置） | ~129 ms | 25~67 MB 激活远超 8 MB VTCM，编译器仍大量 spill/fill |

判据为单层需 ≥ 1.6 倍于 293 ms（≤ 183 ms），实测慢 5.26 倍（即便剔除未融合的 Softmax 仍有 1,113 ms）。**结论：关闭 QNN DiT 支线**；在当前 FP16 激活 + 4096 序列的 DiT 形态下，ggml-hexagon 已经大幅领先 QNN FP16，DiT 后续优化应留在 ggml-hexagon 逐元素融合（`htp-fusion.cpp`）。

## 2026-12-05 第七轮：QNN HTP v79 小切片 VAE Decoder 实测大胜（87 s → 1.7~4.9 s）

### 一、Vulkan 分块 VAE 对照（证实不可行）

用 `sd-cli10` 实测 `vae=Vulkan0 --vae-tiling --vae-tile-size 256`（1024² / 1 步 / cfg1，设备日志 `pp_vk_vae256.log`）：
- 采样 14.08 s 完成后，VAE 进入首块即失败：`ggml_vulkan: compute pipeline creation failed for mul_mat_vec_f16_f16_f32: vk::Device::createComputePipeline: ErrorUnknown`。
- 结论：Vulkan VAE 失败不是单 buffer 显存上限问题，而是 Adreno 830 驱动 compute pipeline 编译失败，分块无法绕过。

### 二、QNN HTP v79 分块 `flux2-vae_small` Decoder 实测（真实权重，0 CPU 回退）

基于真实权重 `flux2-vae_small.safetensors`（`ch=96`，`ch_mult=[1,2,4,4]`，`z_channels=32`，276 节点）导出固定切片 ONNX（`artifacts/qnn/vae/export_flux2_vae_onnx.py`），用 QAIRT `2.42.0.251225` 编译为纯 HTP v79 context binary（8 MB VTCM，`O=3`，6 HVX 线程，0 算子回退 CPU），在平板 `b0b9a45b` 上用 `qnn-net-run --perf_profile burst --num_inferences 5` 实测（日志 `artifacts/qnn/vae/stage/out/*_prof.log`），并与 ONNX Runtime CPU FP32 输出逐像素比对（NHWC 输入）：

| 模型配置 | 切片输入 → 输出 | Context 体积 | 加载耗时 | 单块均值（5 次） | 1024² 折算（无重叠 / 带重叠） | u8 MAE | PSNR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `vae_dec_256_fp16` | `32×32 → 256²` | 80 MB | 34.7 ms | **197.4 ms** | **3.16 s** (16 块) / **4.94 s** (25 块) | **0.029 / 255** | **75.73 dB** |
| `vae_dec_256_w8a16` | `32×32 → 256²` | 29 MB | 29.2 ms | **105.2 ms** | **1.68 s** (16 块) / **2.63 s** (25 块) | 2.166 / 255 | **38.40 dB** |
| `vae_dec_512_fp16` | `64×64 → 512²` | 86 MB | 92.6 ms | **1,012.9 ms** | **4.05 s** (4 块) / **9.12 s** (9 块) | **0.029 / 255** | **75.83 dB** |
| `vae_dec_512_w8a16` | `64×64 → 512²` | 34 MB | 72.8 ms | **430.3 ms** | **1.72 s** (4 块) / **3.87 s** (9 块) | 4.533 / 255 | 32.23 dB |

说明：W8A16 仅用了 4 张随机 NCHW 噪声校准，`256_w8a16` 已达 38.40 dB（超 35 dB 线）；而 **FP16 无需任何量化校准，PSNR 75.7~75.8 dB（近乎逐像素无损）**，且 `256_fp16` 单块 DDR 读仅 413 MB / 写 225 MB（VTCM 命中率远高于 512²）。

### 结论与对 400 s 硬线的影响

- **与 CPU VAE（87 s）对比**：QNN HTP v79 小切片 VAE 提速 **18× ~ 50×**（87 s → **1.7~4.9 s**），直接砍掉 **~82–85 s**！
- **与 `ggml-hexagon` VAE（152.8 s）对比**：提速 **30× ~ 90×**，根因是 QNN HTP 具备原生 Conv2D + GroupNorm/SiLU 融合与 8 MB VTCM 自动 tiling，而 `ggml-hexagon` 缺少 Conv2D implicit GEMM kernel。
- **端到端预期**：接入 QNN 小切片 VAE 后，1024²/16 步短 prompt 351~372 s → **~268~290 s**，2.4 KB 长 prompt 415 s → **~332 s**（彻底压进 400 s 硬线），4 步 LoRA 155 s → **~72 s**。
- **推荐落地形态**：优先采用 **`vae_dec_256_fp16`**（80 MB，零校准，PSNR 75.73 dB）或 **`vae_dec_512_fp16`**（86 MB），作为 `sd-cli` 后的独立 QNN VAE 解码器或在 APK 进程内通过 `libQnnHtp.so` 直接承接 latent 输出。

### 三、端到端实机集成验证（`sd-cli9-lat` + `qnn-vae-dec`，1024² 实图）

在 `sd.cpp`（`src/dgl/models/vae.cpp`）增加 `AT2I_DUMP_LATENT` / `AT2I_SKIP_VAE` 环境变量，并交叉编译 101 KB 的独立 C++ 解码器 `qnn-vae-dec`（直接 `dlopen("libQnnHtp.so")`，完成 FLUX.2 `p=2` unpatchify、HTP v79 FP16 分块解码、2D 线性羽化拼接、原始 RGB 稀疏质检与 PNG 落盘）。在平板 `b0b9a45b` 上实测：

1. **256² 不分块 1-tile 数学等价性校验**（同 latent，`vae_dec_256_fp16` vs CPU VAE）：
   - CPU VAE：3.51 s；QNN `qnn-vae-dec`：**0.287 s**（其中 HTP 执行 **52.9 ms**）。
   - 逐像素比对：**`MAE = 0.0199 / 255`，`PSNR = 65.13 dB`，最大像素差 `1.0 / 255`**，三通道均值与标准差精确一致，证实 ONNX + QNN 数学完全等价。
2. **1024² 真实灯塔图分块解码实测**（4 步 LoRA / seed 42 / `prompt16.txt`，同 latent `64×64×128`）：

| 方案 | 块数 / 重叠 | 加载 | HTP 执行 | 后处理 + RGB 质检 | PNG 编码 | **总耗时** | 对不分块 CPU VAE（68.31 s） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPU VAE 基线（不分块） | 1 | — | — | — | — | **68.31 s**（暖态 87 s） | 基准（端到端 135 s） |
| **`qnn-vae-dec` 256 FP16** | 25 块 / ov=8 | 205 ms | **1,361 ms** | 60 ms | 215 ms | **1.87 s** | 提速 **36×~46×**，无拼缝，同 seed 复跑 MAE 0.0000 |
| **`qnn-vae-dec` 512 FP16** | 9 块 / ov=8 | 264 ms | **2,239 ms** | 58 ms | 208 ms | **2.81 s** | 提速 **24×~31×**，更贴近全局色调，无拼缝 |
| `qnn-vae-dec` 256 W8A16 | 25 块 / ov=8 | 167 ms | 740 ms | 60 ms | 211 ms | 1.21 s | 未做真图校准，色彩偏移明显（不推荐） |

3. **完整端到端实测（4 步 LoRA 1024²，`AT2I_SKIP_VAE=1` + `qnn-vae-dec 256 FP16`）**：
   - `sd-cli9-lat`（文本编码 + 4 步 DiT + 吐 latent）：**66 s**
   - `qnn-vae-dec`（加载 + 25 块 HTP 解码 + 羽化 + 原始 RGB 稀疏质检 + PNG）：**1.81 s**
   - **端到端总耗时：135 s → 68 s（直接砍半，且与独立重跑 MAE = 0.0000 逐像素复现）**。
4. **反面验证（不分块 1024² 编译）**：尝试编译 `128×128 → 1024²` 不分块 QNN context binary 时，因 `mid_attn`（`16384×16384`）与大激活在 `O=3` 优化下占用 92.9% 宿主内存超时，证实 **256²/512² 固定切片是唯一可落地的工程形态**。

---

## 十二、FHD（1216×1664，2.02 MP）CPU 回退根因定位与纯 NPU 跑通（2026-12-05）

### 1. 现象与根因

在平板 `b0b9a45b` 上执行 `1216×1664`（3:4，2.02 MP，1,915 字符长 prompt）时：

- 带 LoRA 失败：`RAM graph capacity exceeded. Requested 151968016 bytes, 0 bytes available`（`model_manager.cpp:1427`）。
- 不带 LoRA（即使单路 `cfg=1.0`）也发生严重 CPU 回退：`top` 持续 636%~671% CPU，`cfg=3.0` 单步耗时 **308.34 s/it**。

通过 `GGML_HEXAGON_VERBOSE=1` 抓取消耗日志定位唯一根因：

- `ggml-hexagon.cpp` 默认将动态计算缓冲区上限设为 **`opt_mbuf_dyn = 512 MiB`（`536,870,912 B`）**，通过 `ggml_backend_hexagon_buffer_type_get_max_size()` 上报给 `ggml_backend_sched`。
- 在 `1216×1664` 下，latent patch 数为 `76×104 = 7,904`，拼接 390 文本 token 后 `seq_len = 8,294`；MOSS 42 层 DiT 中每层 `proj.ffn_up_gate`（`3072 → 16384`，f32）的输出张量大小为 `16384 × 8294 × 4 = 543,555,584 B`（**518.37 MiB**），**仅超出 512 MiB 上限 6.37 MiB**。
- `ggml_backend_sched` 因此强制将全部 42 层 `ffn_up_gate` `MUL_MAT`（权重 `28.3 MB/层` + 激活 `101.9 MB/层`）拉回 CPU 计算，同时触发 LoRA 场景的 CPU RAM graph 容量耗尽。

### 2. 修复与实机验证（`GGML_HEXAGON_MBUF=1G,1G`）

`ggml-hexagon` 已内置运行时环境变量 `GGML_HEXAGON_MBUF`（格式 `dyn,static[,total]`）。在 `NodeServer.java` 中默认注入 `GGML_HEXAGON_MBUF=1G,1G` 后，无需重编底层库，全部 42 层 `ffn_up_gate` 与全部 FHD 纵横比（最大张量 518~560 MiB）均稳定驻留 `HTP0`。同 1,915 字符用户长 prompt 在平板 `b0b9a45b` 实测：

| 实验配置（`1216×1664`，用户长 prompt） | 文本编码 | DiT 单步 | 采样总耗时 | QNN VAE（54 块 ov=8） | **端到端总耗时** | 内存 / 温升 |
| --- | --- | --- | --- | --- | --- | --- |
| 修复前（默认 512 MiB，`cfg=3.0` 无 LoRA） | 12.2 s | **308.34 s/it**（CPU 636%） | >16 min（取消） | — | 不可用 | 严重 CPU 回退 |
| `GGML_HEXAGON_MBUF=1G,1G`（1 步 `cfg=1.0` 无 LoRA） | 12.03 s | **29.45 s/it** | 29.46 s | — | 43 s（跳过 VAE） | 0 CPU 回退 |
| `GGML_HEXAGON_MBUF=1G,1G`（1 步 `cfg=3.0` 无 LoRA） | 13.79 s | **57.16 s/it** | 57.16 s | **3.72 s** | 77 s | 提速 **5.4×**，0 CPU 回退 |
| **`GGML_HEXAGON_MBUF=1G,1G`（4 步 LoRA `cfg=1.0`，端到端）** | **13.04 s** | **34.75 s/it**（第 1 步 38.77 s） | **143.03 s** | **4.29 s**（`bad_fp=0`，`std_ratio=0.995`） | **163 s（2m 43s）** | `VmHWM=2.96 GiB`，`MemAvailable min=1.31 GiB`，电量 `91%→90%`，温度 `35.9°C→38.4°C` |

同期工程加固：移除必定 OOM 的 2K（`qhd`）档位；在 `NodeServer.java` 增加 diffusion 阶段 CPU 回退看门狗（若子进程持续 20 s 占用 `>=350%` CPU，立即中止并上报 `cpu_fallback`）。

### 3. FHD + LoRA 仍然失败的第二个根因：宿主 RAM 预留（headroom）

mbuf 修好后，APK 内实测 FHD + 4 步 LoRA 仍报错：

```
[E] RAM graph capacity exceeded. Requested 151968016 bytes, 144674816 bytes available, 0 bytes resident --- model_manager.cpp:1427
```

这不是通道问题，而是 `model_manager.cpp::fits_host_capacity()` 里硬编码的 **1 GiB 宿主内存预留**：`available = MemAvailable - 1 GiB`。反推当时 `MemAvailable = 1162 MiB`，预留后剩 `137.98 MiB`，而 LoRA 运行期合并图需要 `144.93 MiB`——**又只差 6.95 MiB**。由于权重全部走 `--mmap`（`host_weight_bytes() = 0`），`evict_host_weight_block` 无法腾出任何空间，只能失败。

修复：把预留量改为环境变量可配（默认仍 1024，保持原行为）：

```c
static size_t host_ram_headroom_bytes() {
    static const size_t cached = [] {
        size_t mb = 1024;
        if (const char * raw = std::getenv("SD_RAM_HEADROOM_MB")) {
            const long parsed = std::strtol(raw, nullptr, 10);
            if (parsed >= 128 && parsed <= 8192) mb = static_cast<size_t>(parsed);
        }
        return mb * 1024ULL * 1024ULL;
    }();
    return cached;
}
```

APK 侧注入 `SD_RAM_HEADROOM_MB=640`（仍留 640 MiB 安全余量，实测 FHD 全程 `MemAvailable` 最低 1.31 GiB）。

### 4. 第三个问题：去 LoRA 重试会产出废图

4 步 LoRA 是蒸馏 LoRA，采样配置（4 步 + `cfg 1.0`）与它强绑定。原逻辑在 LoRA 失败后**沿用同样的 4 步配置去掉 LoRA 重试**，基础模型在 4 步下必然产出抽象废图（已由用户实测确认）。

修复：`steps <= 8` 时 LoRA 为必需项，失败直接返回 `503`（`lora_required: true`）并附运行时诊断，不再静默降级出废图；`steps > 8` 时才允许去 LoRA 重试。

### 5. 修复后实机验收（APK 内、用户原 prompt、FHD）

`python artifacts/fhd_exp/apk_fhd_gen.py` 经 APK 的 `POST /v1/images/generations` 触发，settings 为 `tier=fhd / 1216×1664 / steps=4 / accel=turbo / lora=moss_sft_4step_rank_64_lora`：

| 字段 | 实测值 |
| --- | --- |
| 端到端耗时 | **149.4 s** |
| `lora` | `moss_sft_4step_rank_64_lora` |
| `lora_dropped` | **`false`**（LoRA 成功生效） |
| `peak_rss_mb` | 2794 |
| 产物 | `1216×1664` PNG，3,653,715 B |

产物 sha256 与宿主侧同参数 shell 复跑完全一致（`8ea452e5…`），证明 APK 路径与裸 `sd-cli` 路径逐像素等价、且 LoRA 在 FHD 上确定性生效。

### 6. 环境变量可配性反证

`SD_RAM_HEADROOM_MB=8192` 时同一命令立即失败并给出 `Requested 76310960 bytes, 0 bytes available`，证明该环境变量确实被读取生效；`1024` 与 `640` 两档均成功。

## 2026-12-29 运行时保画质迭代（80 分钟）

- 约束：不改权重、量化、采样、数值路径与 prompt，不引入参考图条件；只做 runtime。FHD `1088×1920` Prompt #2 为速度基准，输出 PNG 字节一致为画质硬门。80 分钟到点即停，未开启新的长测分支。
- 测试前置：每次 FHD 前先 `force-stop`、熄屏降温；候选 E 启动前电池 37.2°C，denoise 平均 39.9°C（最高 43.4°C）。基线 `dsh_s_slots10_final_fhd_p2` 的 denoise 平均 40.3°C（最高 42.3°C）。

| 实验 | 关键改动 | FHD total_ms | 相对基线 | 输出 SHA-256 与基线 | 结论 |
|---|---|---:|---:|---|---|
| `dsh_s_slots10_final_fhd_p2` | 提交 `35db25a`，5-of-8 + 10 slot + 亲和 | 440,755 | 0 | 相同 | 对照 |
| `dsh_x_batch_fhd_p2` | `m_img=2048`（640 时为 832）+ 缓冲复用 | 475,766 | +35,011 | 相同 | 撤回：linear 快约 6 s/pass，attention 从约 36 s/pass 涨到 53 s/pass |
| `dsh_z_overlap_fhd_p2` | 缓冲复用 + QK 预处理与 K/V 投影重叠 | 449,218 | +8,463 | 相同 | 撤回：前两 pass 约省 1.6–1.7 s，后三 pass linear 争用与温升反超 |
| `dsh_aa_e_fhd_p2` | 缓冲复用 + UP 四切片固定 worker + 纯 CPU 阶段 8 线程 | **411,594** | **−29,161（−6.6%）** | 相同 | 保留，提交 `27b8a46` |

- 候选 E 五个实际 pass：63,379 / 66,035 / 68,842 / 68,424 / 70,388 ms；基线：71,168 / 74,303 / 74,018 / 73,783 / 72,615 ms。均值为 pass 67,413 ms、linear 23,797 ms、attn 40,259 ms、elem 3,254 ms；基线对应 73,177 / 28,089 / 40,993 / 3,992 ms。attention 的 prepQK 1,539 ms、prepV 369 ms、core 38,350 ms 与基线 1,883 / 572 / 38,537 ms 同量级，主要收益来自 linear 与 CPU 阶段。
- 机制：把 `PassWorkspace` 提到 `FastDitCtx` 后，5 个 pass 共用同一组约 600 MB 的工作缓冲，避免每步重新 fault/清零；FFN `up_gate` 的 4 个 4096 列切片各固定给 1 个图像 NPU worker，去掉外层 4 次 barrier，并把每层图像权重拷贝从 16 份降到 4 份；文本 worker 仍顺序处理 4 个切片；两次 RMSNorm、QK 预处理、V 分块、SiTU 改用 8 线程，行/头独立，维持逐字节一致。
- 640 旁证：`dsh_w_batch_640_p2`（`m_img=832`+缓冲复用）与 `dsh_y_overlap_640_p2`（重叠方案）输出 SHA-256 均与 640 基线 `dsh_l_slots10_640_p2` 相同；但这两轮在温度/充电状态不同的条件下运行，耗时不能与 FHD 同口径比较，只用于确认分块/重叠不改变像素。
- 范围限制：本轮只完整复跑 FHD Prompt #2；Prompt #1/#3 与 1:1、约 16:9、2:3 样张画幅未复跑，三 prompt 硬门尚未全部验收。最大零退化收益 29.2 s 后仍距 300 秒 111.6 s；在不改模型/精度/采样路径的前提下，剩余杠杆是 linear 阶段 CPU 量化/反量化与 NPU FC 的流水化（4 个空闲线程 + 双缓冲）、QKV/UP 合并作业队列与 K/V 预处理进一步隐藏。

## 2026-12-31 Qualcomm SM8475（OnePlus CPH2417 / Android 15）兼容性与 Vulkan 实测

- 设备：OnePlus CPH2417，SoC `SM8475`（骁龙 8+ Gen 1），Adreno 730，总内存 15,218 MB，Android 15（SDK 35），vendor 基础版本 12；HDMI/设备无 root。
- 硬件 HTP 版本：`/odm/lib64/QNN_lib/libQnnHtpV69Stub.so`、`/odm/lib64/libSnpeHtpV69Stub.so`（v69）；`/vendor/lib64` 无 QNN HTP 库。
- 测试 APK：发布版 `artifacts/release/at2i-3.3.0.apk`（versionCode 19）做安装/接口/失败复现；同源码 `-Debug` 版用于 `/dev` 路由、`run-as` 与 trace 采集。

### HTP / Hexagon NPU 路径

| 项 | 实测结果 | 证据 |
| --- | --- | --- |
| 自动引擎选择 | `/health` 报 `engine_mode=auto`、`effective_engine=htp`、`npu_available=true`；`npu.arch=v73` 来自随包 `libggml-htp-v73.so`（`source=bundled_htp`），不是设备实际 HTP 版本 | `artifacts/qualcomm-sm8475/health_release.json`、`telemetry_release.json` |
| 发布版 `/devices` | 失败：`libcdsprpc.so` 找不到 `vendor.qti.hardware.dsp-V1-ndk.so`；APK 含该文件，但发布版安装后的 `lib/arm64` 未解压它（debug 版可解压）；`/devices` 在 debug 版返回 `HTP0` | `devices.json`、`devices_debug.json`、`release_native_libs.txt` |
| HTP 出图（debug） | 256×256、1 步、无 LoRA：0.4 s 失败；`HTP0 failed to open session : uri file:///libggml-htp-v79.so?... error 0x72`；`hex_env=GGML_HEXAGON_ARCH=v73` 同样 `error 0x72` | `htp_256_test_response.json`、`htp_v73_256_test_response.json` |
| 发布版自动 HTP 出图 | 256×256、1 步：0.4 s 失败；先 `libcdsprpc.so` 加载失败，随后 `backend 'HTP0' was not found` | `htp_release_auto_256_response.json` |

| 根因 | 说明 |
| --- | --- |
| 架构不匹配 | 设备只有 HTP v69；APK 仅内置 `libggml-htp-v73.so` 与 `libggml-htp-v79.so`，v73/v79 骨架在 v69 上无法打开 HTP 会话 |
| 探测误判 | `SystemTelemetry.hasUsableNpu()` 看到随包 `libggml-htp-v*.so` 就判为可用，未要求设备 HTP 版本与随包骨架匹配；`NodeServer.run()/devices()` 还把 `GGML_HEXAGON_ARCH` 硬编码为 `v79` |
| 打包解压 | 发布版在 Android 15 上未解压 `lib/arm64-v8a/vendor.qti.hardware.dsp-V1-ndk.so`（非 `lib*.so` 前缀），导致随包 `libcdsprpc.so` 在缺少该系统库的设备上 dlopen 失败 |

### Vulkan GPU 路径

手动 `POST /settings {"engine_mode":"vulkan"}` 后，通过 `POST /models/download` 在设备上安装官方 safetensors 源模型并本地预编译（`moss_image_sft_int8_convrot` 5.41 GB + `qwen3.5_9b_int8_convrot` 9.75 GB + VAE 249 MB + tokenizer 20 MB；WiFi 下载约 13 分钟，编译后 `compiled_bytes=7.49 GB`，`/models` 报 `ready=true`、`vk_ready=true`）。

配置均为 `512×512`、`1:1`、`int4_wo_g128`、`steps=4`、`accel=turbo`、`cfg=1.0`、`seed=42`、prompt `a red fox on snow, cinematic`：

| 运行 | LoRA | TE | 总耗时 | 分项 | 输出与画质 |
| --- | --- | --- | ---: | --- | --- |
| debug 首次（无 LoRA） | `use_loras=false` | 新鲜 17.2 s | 195.9 s | DiT 169.4 s、VAE 7.1 s；步骤 48.2 / 39.6 / 39.7 / 40.9 s | `pixel_healthy=true`，但 4 步无 4 步 LoRA 呈网点/彩色噪点，画质不可用；`sha256=de91faf0…` |
| debug 第二次（启用内置 4 步 LoRA） | 4 步 rank-1，首次编译 LoRA 旁路 8.1 s | 缓存命中 0 | 280.7 s（含 LoRA 编译） | DiT 266.9 s、VAE 5.7 s；步骤 63.8 / 65.1 / 69.1 / 68.9 s；`vm_hwm=1,277,628 kB`、最小可用内存 5.58 GB | 正常雪地红狐；`sha256=c29f4b84…`，431,944 B |
| 发布版（启用内置 4 步 LoRA，进程冷启） | 同上，LoRA 已编译 | 新鲜约 22 s | 约 297 s | 输出与 debug 完全相同 | 正常雪地红狐；`sha256=c29f4b84…`，431,944 B |

- 结论：SM8475 的 Adreno 730 可以跑通 Vulkan 路径并出图正确，但 512×512 4 步冷启约 297 s（其中 DiT 约 267 s），明显慢于 MT6991 NPU 的 50.6 s；这是老款芯片上的可用性结果，不是性能回归。
- 4 步 turbo 必须同时启用内置 4 步 LoRA；关掉 LoRA 虽仍返回 `pixel_healthy=true`，图像会退化成不可用的噪点图。
- 次要界面问题：`/progress` 的 `backend_label` 在 `effective_engine=vulkan` 时仍显示 `Hexagon NPU (HTP0)`，而 `/settings` 显示 `Vulkan GPU (ExecuTorch)`。

### 建议修复（尚未改代码）

1. `SystemTelemetry` 应从设备文件（如 `/odm/lib64/QNN_lib/libQnnHtpV*Stub.so`、`/odm/lib64/libSnpeHtpV*Stub.so`、`/vendor/lib/rfsa/adsp/libQnnHtpV*Skel.so` 等）探测实际 HTP 版本，只有随包存在匹配的 `libggml-htp-v{arch}.so` 时 `hasUsableNpu()` 才为 true；SM8475（v69）应自动选 Vulkan。
2. `NodeServer` 的 `GGML_HEXAGON_ARCH` 应使用探测到的 arch（而非固定 `v79`）；否则 v73 设备同样会失败。
3. 发布版若需保留 Hexagon 路径，需保证 `vendor.qti.hardware.dsp-V1-ndk.so` 被解压/可加载（如作为资产在运行时释放到 `LD_LIBRARY_PATH` 目录），否则 Android 15 发布包在缺少系统库的设备上会先于 HTP 失败。
4. `/progress` 的 `backend_label` 应按 `effective_engine` 取值，与 `/settings` 一致。
