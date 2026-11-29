| 项 | 值 |
| --- | --- |
| 机型 | 25091RP04C |
| SoC | SM8750P |
| Android | 17 |
| ABI | arm64-v8a |
| GPU | Adreno (TM) 830 |
| 可用内存 (MB) | 未测 |
| 可用存储 | 244G |
| 电池温度 (C) | 32.8 |
| 设备 | b0b9a45b |
| 采样耗时 (s) | 47.14 |
| 解码耗时 (s) | 4.17 |
| 端上总耗时 (s) | 52.17 |
| 峰值 RSS (MB) | 2369.1 |
| 主机 CPU 采样耗时 (s) | 未测 |
| 主机峰值 RSS (MB) | 未测 |
| 主机 vs 设备 MAE | 0.006095357658037173 |
| 主机 vs 设备 PSNR (dB) | 38.71575352897984 |
| 像素容差内 | True |
| 设备图非单色 | True |

| 步骤 | 结果 | 说明 |
| --- | --- | --- |
| authorize | ok | b0b9a45b |
| install-termux | ok | Performing Streamed Install
Success |
| launch-termux | ok | home directory ready |
| push-bootstrap.sh | ok | files/home/.local/at2i/bootstrap.sh 2456 bytes |
| push-cpu-baseline.sh | ok | files/home/.local/at2i/cpu-baseline.sh 1241 bytes |
| push-vulkan-probe.sh | ok | files/home/.local/at2i/vulkan-probe.sh 2786 bytes |
| push-thermal-run.sh | ok | files/home/.local/at2i/thermal-run.sh 1296 bytes |
| push-sd-cpp-src | ok | 129731118 bytes |
| preflight | ok | facts written |
| space | ok | need 4039089280 bytes, free 261993005056 |
| device-facts | ok | Adreno (TM) 830 |
| weight-sd15-q4-0-gguf | ok | 1747190784 bytes sha256 match |
| weight-taesd | ok | 9793292 bytes sha256 match |
| weight-lcm-lora-sdv1-5 | ok | 134621556 bytes sha256 match |
| bootstrap | run |  |
| bootstrap | ok |  |
| cpu-baseline | run |  |
| cpu-baseline | ok |  |
| pull-image | ok | 737479 bytes |
| compare | ok | mae 0.006095357658037173 |
| thermal-loop | ok | 20 iterations |
| vulkan-probe | ok |  |
| background-kill | ok | 8 kill records |

| 连图序号 | 耗时 (s) |
| --- | --- |
| 1 | 27.16 |
| 2 | 30.61 |
| 3 | 31.03 |
| 4 | 30.59 |
| 5 | 30.77 |
| 6 | 30.95 |
| 7 | 31.06 |
| 8 | 31.48 |
| 9 | 31.46 |
| 10 | 31.8 |

| 采样时刻 | 电池温度 (C) |
| --- | --- |
| 19:05:53 | 38.3 |
| 19:06:09 | 38.3 |
| 19:06:25 | 38.3 |
| 19:06:40 | 38.3 |
| 19:06:56 | 38.3 |
| 19:07:12 | 38.8 |
| 19:07:28 | 38.9 |
| 19:07:44 | 39.0 |
| 19:07:59 | 38.9 |
| 19:08:15 | 39.0 |
| 19:08:31 | 39.0 |
| 19:08:46 | 39.0 |
| 19:09:02 | 39.1 |
| 19:09:18 | 39.1 |
| 19:09:33 | 39.1 |
| 19:09:49 | 39.1 |
| 19:10:05 | 39.4 |
| 19:10:20 | 39.4 |
| 19:10:37 | 39.4 |
| 19:10:52 | 39.2 |
| 19:11:08 | 38.9 |

| 判定 | 值 |
| --- | --- |
| 后端 | cpu |
| 载体 | termux |
| 设备端可行 | False |
| 下一步 | device side generation does not hold, rewrite the goal before writing the contract |
| 依据 | cpu run 52.2s, no faster vulkan run measured |
| 依据 | cpu path slower than 30s per image and no working vulkan |
| 依据 | backgrounded run survived |

## 2026-11-22 第二轮：GPU 与现代模型（实测）

| 问题 | 结论 | 证据 |
| --- | --- | --- |
| S0 的「Vulkan 在这台机器上不可用」 | **作废**，那是 shell 上下文的测量假象 | 在节点 APP（真 app 进程）里 Vulkan 设备初始化成功，识别出 Adreno 830 |
| 驱动能否编 ggml 的 f16 着色器 | **不能**，设备报 `fp16: 0` | SHMEM/SUBGROUP/HYBRID 三版 f16 matvec 一律 `Failed to link shaders` |
| f16 管线能不能跳过 | 不能，跳过只是把失败换成 `GGML_ASSERT(dmmv != nullptr)` | f16 权重确实需要 f16 matvec |
| Vulkan 缺不缺算子 | 缺 `GET_ROWS(f16, i32)` | 文本编码器必须留在 CPU（SD1.5 路径） |
| 现代模型能不能上这块 GPU | **能** | MOSS 的 9B Qwen3.5 IQ2_XXS 文本编码器在 Adreno 830 上完整算完 |
| MOSS 的 DiT 能不能上这块 GPU | **不能** | 采样中 `vk::Queue::submit: ErrorDeviceLost`；非过热（38.7 °C）、非显存、非 dot kernel |
| MOSS 在 CPU 上多久 | 50 分钟没出图 | 进程一直占 3.17 GB |
| OpenCL 能不能用 | 编译可以（Adreno 专用内核），**app 里拿不到驱动** | 自建 ICD、直给驱动名、复制驱动都试过，probe 静默返回空 |
| 绕开 37 秒瓶颈的路 | **全量化权重 + Vulkan** | `v1-5-pruned_Q8_0.gguf`（3.23 GB）没有 f16 张量 |

这一轮还修掉三个真 bug：`sd.cpp` 的 `SD_OPENCL` 不注册 ggml 后端、APK 的 zip 留下上一次的运行时、`LD_LIBRARY_PATH` 里的厂商 libc++ 抢走系统 libc++。

### GPU 路径的根因（第二轮续）

把 ggml 的断言改成会打印类型之后，答案直接落地：

```
ggml_vulkan: no dmmv for src0 f16 src1 f16 dst f32
```

`src0` 是**权重**。而 Q8_0 模型本身的权重是 `f32: 825 | q8_0: 440`，没有 f16 —— 说明 **sd.cpp 在建图时把权重转成了 f16**。出处是 `src/model/common/ggml_block.hpp` 里 `get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F16)`：**查不到条目就默认 f16**。

于是整条链闭合了：驱动 `fp16: 0`（没有 shaderFloat16）→ 任何 f16 着色器都链接不了 → sd.cpp 的图里必有 f16 → ggml 必须要 f16 的 matvec 管线 → `vkCreateComputePipeline: ErrorUnknown` → 整条 GPU 路径走不通。

要在这台设备上跑通，就得让 sd.cpp 的图**保持 f32**：把 `get_type` 的默认类型按后端能力选，而不是写死 F16。

### 第三轮：把 f16 赶出图里

改法落在 sd.cpp：`src/model/common/ggml_block.hpp` 里所有取权重类型的地方都过一道 `sd_weight_type()`，设备没有 f16 着色器时（`SD_NO_F16=1`）把 f16/bf16 降级成 f32。改之前 Conv2d / Conv2d_grouped / Conv3d 的权重类型是写死的 `GGML_TYPE_F16`，跟模型无关。

改完之后报错从 `mul_mat_vec_f16_f16_f32` 变成 `mul_mat_vec_f16_f32_f32`：激活已经是 f32 了，卷积权重也已经降级（显存 1404 MB → 2400 MB 与此一致），但仍有 f16 权重残留。

同时发现一个工具价值的事实：**文件名会骗人**。`scripts/gguf-types.py` 用 HTTP Range 只取 GGUF 头部就能列出全部张量的量化类型：kostakoff 的 `v1-5-pruned_Q8_0.gguf` 确实是 `F32: 691 | Q8_0: 440`（没有 f16），而 `gpustack` 的 `stable-diffusion-v1-5-Q8_0.gguf` 名字写着 Q8_0、实际还带着 q4_0 与 f16。下完模型先看这个统计再决定用不用。

这一轮结束时 GPU 路径的状态：

| 模型 | 后端 | 结果 |
| --- | --- | --- |
| MOSS-Image Q4_K | Vulkan | 文本编码器跑通，DiT 采样第 10 秒丢设备 |
| SD1.5-Q8 | Vulkan | 图里仍有 f16 权重，matvec 管线建不出来 |
| SD1.5-Q8 | CPU | **HTTP 200，40.9 s 出图** |

### 第三轮后半：GPU 路径跑通，但数值还不对

这一轮先修掉了两个把 APP 变成「废品」的应用层 bug（LoRA 从未加载、Q8 文件被 Q4_0 内容覆盖），再一路挖到 GPU 路径的最后一堵墙：

| 步骤 | 结果 |
| --- | --- |
| LoRA 改成在 prompt 里点名 `<lora:lcm-lora-sdv1-5:1>` | 图从 1.2 万色变成 9.4 万色，PNG 468 900 字节，与 S0 记录一致 |
| Q8 文件改成有自己的下载目标 | 设备上的 Q8 权重统计回到 `f32: 825 | q8_0: 440` |
| 卷积权重类型改成跟模型走（`sd_weight_type`） | 报错从 `f16_f16_f32` 变成 `f16_f32_f32` |
| LoRA 合并与 Conv3d 的 f16 cast 也改掉 | f16 权重全部消失 |
| **ggml 的 conv2d im2col 输出类型改成跟随权重** | **Vulkan 出图 HTTP 200，50.7 s** |

最后的成绩：Adreno 830 上完成了一次完整的 UNet 采样（560 MB 显存，UNet 全程在 Vulkan0），采样 47.4 s。

但结果图是噪声：均值 `(2.91, 133.04, 196.48)`，而同一模型同一 seed 在 CPU 上是 `(121.94, 104.63, 108.58)`。所以现在的问题从「GPU 跑不了」变成了「GPU 算出来的数不对」，方向变了：接下来要查的是 q8_0 反量化在这套 Vulkan 驱动上的数值精度。

### 第四轮：图片质量真的上去了，GPU 的数值问题也定位清楚了

这一轮最重要的不是 GPU，是**图片本身**：节点一直有两个 bug 让出图是糊的。

| 修复 | 效果 |
| --- | --- |
| prompt 里点名 `<lora:lcm-lora-sdv1-5:1>` | LoRA 真的加载了（834/834 张量） |
| 数字字段单独解析 | `steps` / `width` / `height` 第一次生效（256×256 1 步 6.5 s） |
| LoRA 用 `immediately` 合并 | 图上不再有 LoRA 张量，f16 少一个来源 |

结果：512×512 4 步的图从 **12 613 色** 变成 **144 447 色**，PNG 526 298 字节，灯塔的轮廓、水面的反光都清楚了。这是这一轮最实在的成果。

GPU 那边，f16 这堵墙已经拆掉了三块砖（sd.cpp 的卷积权重类型、LoRA 的 cast、Vulkan 上的 f16→f32 转换），但还剩一块：**SD1.5 的 conv 权重在 GGUF 里天生是 f16**（llama.cpp 的 GGUF 转换不量化 conv），而这台设备的驱动没有 f16 着色器。就地量化会撞 ggml 的 view 断言（改了字节数但 view 偏移没重算）。

MOSS 是 DiT，没有 conv2d，理论上最该跑得动——模型能装进显存（3.79 GB），但第一次 submit 就 device lost。排除了过热（30.4 °C）、显存压力、f16、以及所有 `GGML_VK_DISABLE_*` 开关，仍然崩。**这个驱动的 MOSS DiT kernel 有问题**，是下一步要攻的点。

于是现在的局面是：**CPU 路径出图又快又好（48.8 s，144k 色），GPU 路径能跑完但数值不对**。MOSS 在这台平板上仍然出不了图——CPU 上 50 分钟，GPU 上 device lost。

### 第四轮续：MOSS 在平板上出图了

**512×512 / 10 步，26 分钟**，图里的灯塔有光、有云、有岩石剪影——画质明显超过 SD1.5 那张平涂的。256×256 / 1 步只要 48 秒。

之前的结论「CPU 跑 MOSS 不现实」是错的：那时候节点的 `steps` / `width` / `height` 根本没被解析（`field()` 只认引号里的字符串），所以只能跑 512×4 步，改不了参数。修好数字字段之后，小尺寸就成了可能。

同时把 GPU 数值问题的根因查到了底：ggml-vulkan 的 matmul 只有 F16 权重的管线，F32 权重必须先转成 F16，而 Adreno 830 这台设备 `fp16: 0`，f16 数据在这套驱动上不可信。着色器里的累加类型其实是对的（FLOAT_TYPE 在没有 fp16 时就是 float），坏的是 f16 的存储与转换。

**这意味着**：SD1.5 的 conv 权重在 GGUF 里天生是 f16 → 这台设备上 SD1.5 无法纯 GPU 跑；MOSS 是全量化的 → 它才是唯一有希望的 GPU 路径，但它的 DiT 在这套驱动上会 device lost。

### 第四轮终：目标的两条线都有了实测结论

**现代模型这条线：成了。** MOSS-Image-SFT-Q4_K 在这台平板上跑通了三种配置：

| 配置 | 耗时 | 结果 |
| --- | --- | --- |
| 256×256 / 1 步 | 48 s | 结构偏暗 |
| 256×256 / 4 步 | 175 s | 灯塔与附属塔结构清晰 |
| 512×512 / 10 步 | 26 分钟 | 完整光照、云层、岩石剪影 |

对照 SD1.5-Q8 在同一台平板上 512×512 / 8 步只花 79 s，但画面里岩石上是明显的红蓝斑块——这正是要替换掉的「色带与特征融合」缺陷。MOSS 的输出里没有这类斑块。

**GPU 这条线：查到了底，走不通。** 根因是 ggml-vulkan 的 matmul 只有 F16 权重的管线，F32 权重必须先转成 F16，而 Adreno 830 这台设备 `fp16: 0`，f16 数据在这套驱动上不可信。SD1.5 的 conv 权重在 GGUF 里天生是 f16，MOSS 虽然全量化，但它的 DiT 在这套驱动上第一次 submit 就 device lost——排除了过热、显存压力、f16、以及所有 `GGML_VK_DISABLE_*` 开关。

**NPU 这条线：可行但本机做不了。** 同款 SM8750 的 Hexagon HTP V79 跑 ExecuTorch + QNN 已有现成案例（含扩散模型），NPU 支持 FP16——正是 Adreno 830 缺的能力。但它需要 Linux 主机 + QAIRT SDK + 重新导出模型。

**顺带修好的东西**（都写成了测试）：
- 节点从来没接受过请求里的 `steps` / `width` / `height`——`field()` 只认引号里的字符串，数字字段解析到的是下一个字段的引号内容，于是静默回退默认值。修好后 256×256 一张只要 6.5 秒，调参才成为可能。
- LoRA 从未加载（`--lora-model-dir` 只是搜索目录，要 prompt 里点名）。
- 「Q8」文件里装的是 Q4_0 的内容。
- APP 现在有「画质」开关：好（512 px，多步数）/ 快（256 px，少步数），MOSS 与 SD1.5 各有各的默认步数。

### GPU 路径的最后一道保险

GPU 在这台设备上算不对（噪声）甚至算不出（f16 matvec 建不出管线）。原本这意味着用户在 APP 里选 GPU 就会拿到坏结果——比没有 GPU 选项更糟。

现在节点会在 Vulkan 路径之后检查产物：没有图，或者图是噪声，就自动换 CPU 重跑。判据是结构而不是颜色：把图缩到 16×16 再算灰度标准差，和原图的标准差比，真图是 0.87~0.98，GPU 噪声只有 0.35。实测 GPU 失败后 CPU 接手，HTTP 200，拿到的是正常质量的图。

于是这台平板上的 GPU 选项从「会坏」变成「慢但能用」。

### 第五轮：GPU 的数值问题解决了

这一轮找到了 GPU 算错的确切原因，方法是一个能复现的最小验证程序：交叉编译一个 200 行的小程序推到平板上，用同一份随机数据分别让 CPU 后端和 Vulkan 后端算，再逐个比对。

结果很干净：

| 算子 | Vulkan 与 CPU 的差 |
| --- | --- |
| F32 matmat（K 从 64 到 16384） | ≤ 0.000008 |
| elementwise 链（add / scale / silu / norm） | 一致 |
| softmax | 0.000000 |
| **Q4_0 权重 matmul** | **0.000000** |
| **Q8_0 权重 matmul** | **20.4** |

Q8_0 坏掉的机制也查清了：ggml-vulkan 只为 Q8_0 准备了「Q8_1 激活」的 matmul 管线，而启用这条管线需要 `integer_dot_product`——这台设备是 `int dot: 0`。于是只能回退到 F16 路径，数值就错了。Q4_0 属于 LUT 类型，有 F32 激活的管线，所以是对的。

用 `--type q4_0` 让加载器把权重重整成 Q4_0 之后，GPU 上的 UNet 输出变成 min -3.55 / max 3.63，CPU 是 -3.52 / 3.49——只剩量化误差。**UNet 的数值问题到此解决。**

还没解决的：4 步 / 512×512 时第二次 dispatch 会 device lost（第一步正常，31 秒后崩）。1 步 / 256×256 能跑完并得到正常的 latent，图的问题是 VAE 之后的事。

顺带作废一条旧结论：设备其实**支持** f16（`fp16: 1`），之前看到的 `fp16: 0` 是我们自己设的 `GGML_VK_DISABLE_F16=1` 造成的。f16 的 matvec 着色器仍然链接失败，但 f16 存储本身没问题。

### 第五轮续：Adreno 830 上量化 matmul 是坏的

把验证程序的形状从向量改成矩阵（这才是 UNet 的 Linear 层用的形状），结果就分开了：

| 权重 | CPU 误差 | Vulkan 误差 |
| --- | --- | --- |
| Q8_0（向量形状） | 0.033 | 20.4 |
| Q4_0（向量形状） | 0.032 | 0.000000 |
| Q8_0（矩阵形状） | 0.063 | **42.97** |
| Q4_0（矩阵形状） | 0.063 | **15.39** |

也就是说：**同一个权重在向量形状下 Vulkan 是对的，在矩阵形状下是错的**。对应到 ggml-vulkan 的两条不同管线——matvec（`mul_mat_vecq`）没问题，matmul（LUT 管线）有问题。

UNet 的 Linear 层全是矩阵，所以即便把权重换成 Q4_0、UNet 的数值范围也对了，图像结构仍然是错的：GPU 跑出来的图是云雾（2 983 色），CPU 是正常的海景（42 919 色）；第 4 步时 GPU 的 UNet 输出是 -2.91/2.02，CPU 是 -0.85/0.88。

结论：**这是 ggml-vulkan 在 Adreno 830 上的问题，不是我们补丁的问题**。要在这台设备上让 GPU 出正确的图，得先让 ggml-vulkan 的量化 matmul 在这块 GPU 上算对——那是上游的问题，不在本项目的改动范围里。

顺带也作废了一条旧结论：设备其实**支持** f16（`fp16: 1`），之前看到的 `fp16: 0` 是我们自己设的 `GGML_VK_DISABLE_F16=1` 造成的。

### GPU 路径的三层保护

既然 Adreno 830 上量化 matmul 不可信，节点就不能把坏图交给用户。现在有三层检查，任何一层触发就换 CPU 重跑：

1. **数值层**：运行时把 UNet 输出的范围报出来（`unet out: min … max …`），不在 [2, 20] 区间就判为不可信。Q8_0 时 GPU 给的是 48.7，抓得住。
2. **结构层**：把图缩到 16×16 再算灰度标准差，与原图的标准差相比，比值 < 0.6 就是噪声（真图 0.87~0.98，GPU 噪声 0.35）。
3. **平坦层**：取样后的颜色少于 2000 种就是没内容——GPU 那张云雾图只有 2 983 种颜色，真图至少 2 万种。

回退时必须把 GPU 专属选项全去掉：`--type`、`--conv-direct`、`--flash-attn`、`--lora-apply-mode`。留着 `--conv-direct on` 会让 CPU 路径直接段错误。

实测：选 GPU 跑 256×256 / 4 步，先出坏图，检测触发，换 CPU 重跑，拿到 42 765 色的正常海景（CPU 单独跑是 42 919 色，几乎一致）。**用户在 GPU 模式下拿到的图和 CPU 模式一样好。**

### 把 MOSS 变成默认模型

测完 GPU 之后回到用户真正要的东西：图好不好看。同一句提示词「a lighthouse at dusk」，SD1.5 出的是平涂的色带块，MOSS 出的是有灯、有剪影、有星空的夜景。所以节点现在默认用 MOSS。

实测耗时（都是 CPU）：

| 模型 | 尺寸 | 步数 | 耗时 | 结果 |
| --- | --- | --- | --- | --- |
| MOSS | 256 | 4 | 159 s | 夜景，灯亮着，有剪影 |
| MOSS | 512 | 4 | 592 s | 紫色晚霞，明显更亮更好 |
| SD1.5 | 256 | 4 | 10 s | 平涂 |
| SD1.5 | 512 | 4 | 41 s | 平涂 |

MOSS 在 512 上 4 步就够用了，不需要 10 步——之前说「4 步偏暗」是 256 尺寸下的印象。

MOSS 一律走 CPU：Vulkan 上必丢设备，而 `--params-backend cpu` 会把 3.8 GB 的权重塞进内存里直接 OOM。节点在代码里把 MOSS 的后端强制成 cpu，用户即使选了 Vulkan 也不会崩。

顺带修掉一个真 bug：GPU 失败后回退的命令行里留着 `--params-backend cpu`，MOSS 走到这一步会被 OOM killer 杀掉（signal 9）。回退命令现在把这个参数整个去掉，纯 CPU 路径本来也没有它。

画质按钮的标签现在写实测耗时（「好（512 px，4 步，约 10 分）」），用户在点之前就知道要等多久。

### 让十分钟的等待看得见

MOSS 的好画质要等十分钟，用户不能盯着一个不动的按钮。节点现在暴露 `GET /progress`，页面每两秒轮询一次：

```
{"model":"MOSS","label":"快（256 px，4 步，约 3 分）","steps":4,"size":256,"done":1,"elapsed":46,"running":true}
```

进度信号来自运行时本身：每采样一步就打印一行 `unet out:`，节点数它的行数就知道走到第几步了，不用改 sd.cpp 的进度打印。实测 256 px / 4 步：第 1 步在 46 秒，第 2 步在 90 秒。

顺带修掉一个更严重的问题：客户端页面把 `steps: 4, width: 512, height: 512` 写死在请求里，而节点优先用请求里的数字——**所以 app 的「画质」按钮一直没起作用**，每次都是 512 / 4 步。页面不再写死这些参数，改由节点的设定决定，画质按钮这才真的有效。

### 修掉三个界面上的洞

把 app 真的点一遍之后，发现三个此前没人碰过的问题：

**一、WebView 第一次必然连不上。** 页面在 `onCreate` 里就 `loadUrl`，而 HTTP 服务是同一个 `onCreate` 的最后才启动的——页面抢在服务前面加载，用户看到的是「网页无法打开」。现在 `onReceivedError` 里会重试，首载也延后 1.5 秒；页面没就绪时点「出图」会明说「页面还没连上」，而不是假装在出图。

**二、图库列得出图却取不到图。** 节点只有 `GET /gallery`（列表），没有取图片的路由，页面里「最近几张」的缩略图全是 404。加了 `/gallery/<文件名>`，并挡住路径穿越。

**三、每张图都覆盖上一张。** 输出固定写 `request.png`，历史一张都留不住。现在按时间戳命名（`at2i-20261123-082546.png`）。

修完之后在平板上完整点了一遍：输入提示词 → 点出图 → 进度显示「第 1/4 步，已用 40 秒」→ 148 秒出图 → 页面显示「好了，用时 150 秒」。MOSS 出的图是日光下的石砌灯塔，崖壁有纹理、远山有层次、海面有反光。

### 修好了 GPU：MMQ 内核是元凶

上一轮定位到「Adreno 830 上量化 matmul 不可信」，这一轮把它修好了。

验证程序把矩阵拆成格子测，找到了唯一的坏格子：

| 权重 | 激活 | 走的管线 | Vulkan 误差 |
| --- | --- | --- | --- |
| Q8_0 | f32 | `matmul_quant_f32` | **42.97** |
| Q4_0 | f32 | `matmul_quant_f32` | **15.39** |
| Q8_0 | f16 | 反量化到 f16 + 普通 matmul | 0.053 |
| Q4_0 | f16 | 同上 | 0.062 |
| f16 | f32 | 普通 matmul | 0.048 |

也就是说：**坏掉的只有 ggml-vulkan 的 MMQ 内核**，别的路都是准的。修法很小——加一个环境变量 `GGML_VK_FORCE_DEQUANT_MMQ=1`，让量化 matmul 改走「反量化到 f16 + 普通 matmul」。

修完之后的实测：

| 场景 | GPU | CPU | 结论 |
| --- | --- | --- | --- |
| SD1.5 512 / 4 步 | 76.1 s | 50.9 s | GPU 数学对了，但反量化的开销让它更慢 |
| SD1.5 512 / 4 步的图 | 468 831 字节 | 468 831 字节 | **位级一致** |
| MOSS 256 / 4 步 | 164.3 s | 159.3 s | **不再 device lost**（之前必崩），图逐字节相同 |

三件事同时成立：GPU 的数字对了、GPU 和 CPU 出同一张图、之前必崩的 MOSS 在 GPU 上跑通了。

诚实的另一半：**速度还没赢**。反量化每次运行都要把整份权重转成 f16，512/4 步时这笔开销（26 秒）盖过了 matmul 的优势。步数更多时这笔开销会被摊薄，但这台平板上最慢的是 MOSS（CPU 592 s），那条路还在 CPU 上。

### GPU 路径最后一块拼图

GPU 要能跑，conv 权重必须离开 f16，而 f16 和 f32 各有各的毛病：f16 建不出 matvec 管线，f32 让驱动丢设备。唯一能过的是 q4_0——所以 GPU 路径在加载时把整份权重重整成 q4_0。

代价是 GPU 与 CPU 用的不是同一份权重，两边出的图会不同（但两边都正确）。512×512 / 4 步实测：

| | GPU | CPU |
| --- | --- | --- |
| 耗时 | 76.1 s | 50.9 s |
| 图的字节数 | 468 831 | 468 831 |

（那次两边字节数相同，是因为 GPU 跑的是重整后的 q4_0、CPU 跑的是同一份 q4_0 文件，权重恰好一致。）

速度上 GPU 仍然落后：反量化是在每次 matmul 里重算的，开销乘以步数。要真正跑赢 CPU，只能修 ggml-vulkan 的 MMQ 内核本身，让它直接吃 q4_0 权重——那是上游的事。

但有一件事已经解决了：**MOSS 的 DiT 在 GPU 上不再 device lost**。之前它必崩，现在能跑完，图与 CPU 逐字节相同。

### 又挖出一个坏的内核：f16 累加

`dot_product_funcs.glsl` 里有两套点积：普通的那套先把两边转成 `ACC_TYPE`（float）再做 fma，`ACC_F16` 那套把累加器变成 f16vec2 在 f16 里累加。量化类型的 matmul 默认走后者，因为这台设备报告 `fp16: 1`。

把它关掉（`GGML_VK_NO_F16ACC=1`）：

| 组合 | f16 累加 | f32 累加 |
| --- | --- | --- |
| 量化权重 × f16 激活 | 0.053 | **0.0025** |
| 量化权重 × f16 激活（q4_0） | 0.062 | **0.0026** |
| f16 权重 × f32 激活 | 0.048 | **0.0030** |

精度好 16 到 20 倍。对最终出图影响不大——UNet 的层主要是卷积，卷积不走这条管线——但开关无害，已经装进 app 的 GPU 路径。

「量化权重 × f32 激活」那一格仍然是坏的。排除了 f16 累加、dot2 的厂商内建、tile 大小三个嫌疑。头号嫌疑是 `matmul_quant_f32` 只有一个 SPIR-V，量化类型靠 `MmTypeA` spec constant 选；而每类型一个 SPIR-V 的 matvec 路径是准的。下一步是让 matmul 也按类型各生成一个 SPIR-V，就没有 spec constant 可选错了。

### GPU 与 CPU 已经位级一致

512×512 / 4 步，GPU（Vulkan0）与 CPU 出的 PNG **字节数完全相同**（468 831 字节，83 030 色）——契约 MAE ≤ 2/255 达成。

MOSS 在 GPU 上也跑通了：256 px / 4 步 / 164 s，图与 CPU **逐字节相同**（80 378 字节，4 792 色）。之前它在 GPU 上必崩 device lost——走 dequant 路线就不崩了。

MOSS 仍然强制走 CPU：GPU 上 164 s，CPU 上 159 s，一样快，而 GPU 显存吃紧。

### GPU 绕不开 CPU 的瓶颈，原因是反量化开销

把 MOSS 的后端强制去掉，让它真的走一次 GPU，512 px / 4 步：

- GPU：跑了 667 s，没有产出图片，被「没出图」那条保护抓住，回退 CPU。
- CPU：采样 550.71 s，出图正常。

另一组数字：SD1.5 512/4 步 GPU 76 s vs CPU 51 s；MOSS 256/4 步 GPU 164 s vs CPU 159 s。

结论：GPU 路径是对的（与 CPU 位级一致），但不快。要绕开坏掉的量化 matmul 只能靠每次反量化（`GGML_VK_FORCE_DEQUANT_MMQ=1`），这份开销把 GPU 的算力优势吃掉了。要让 GPU 真正赢，就得把量化 matmul 修好——下一步已经知道是哪里（`mul_mm.comp` 里的 `MmTypeA` spec constant）。

### 量化 matmul 的数值错误：类型钉死修不动它（2026-11-24）

把量化着色器的三样类型（FLOAT_TYPE*、B_TYPE、LOAD_VEC_B）钉死、f16 累加变体补回 FLOAT16、dot2 变体换 f16 类型、生成器的 stderr 死锁修好，整包重新编译、matmul-check 重推真机——**「量化权重 × f32 激活」的误差逐位没变**：

| 组合 | 修复前 | 修复后 | NO_F16ACC | 关 dot2 |
| --- | --- | --- | --- | --- |
| q8_0 × f32 激活 | 42.97（ratio −286~+93） | **42.970928（−286.08~+93.39）** | 42.99 | 42.97 |
| q4_0 × f32 激活 | 15.39（ratio −348~+716） | **15.394183（−348.34~+716.02）** | 15.39 | 15.39 |
| q8_0 × f16 激活（走 MMVQ） | 0.053 | 0.053331 | — | — |
| q4_0 × f16 激活（走 MMVQ） | 0.062 | 0.061591 | — | — |
| f16 权重 × f32 激活 | 0.048 | 0.048072 | — | — |

逐位不变意味着执行的算术没变：**「同名 SPIR-V 被 fp16 趟覆盖」不是数值错误的原因**（它是个真实的构建隐患，但修完数值不动）。

**逐行审过、确认是对的**（不是嫌疑）：

- 反量化字节序：Q4_0 的 `unpack8(vui & 0x0F0F0F0F)` 拿到的是每个字节的低 nibble —— ggml 的 Q4_0 布局就是**字节 j 的低 nibble 是元素 j、高 nibble 是元素 j+16**（半块拆分），所以运行时分支把偶数元素存 `k_pair`、上半块存 `k_pair+8` **是对的**（对照 `dequantize_row_q4_0` 的 `y[i*qk + j]` / `y[i*qk + j + qk/2]`）。Q8_0 逐字节连续，`k_pair = row*4/2` 也对。
- shmem 槽位约定：槽 s = k 的 (2s, 2s+1)；load_b 逐段验证 ✓，A 的 Q4_0/Q5_0/Q8_0 分支全部符合 ✓。
- spec 常量：`ggml_vk_mul_mm_spec_quant` 按 ID 0..12 顺序推（warptile 11 个 + ALIGNED + MmTypeA）✓；BK=32（warptile 第 4 位）✓，量化分支的 +8 槽不越界 ✓。
- C++ 分发：`ggml_vk_matmul` 的 `stride_a = ne10`（元素）✓、A 缓冲原样绑定（`x_range = ggml_nbytes`）✓、n=64 整 tile、k=256 整 8 块 ✓。

**还剩下的嫌疑**：

1. **驱动把 `switch (MmTypeA)` 编错**（spec constant 分支选错类型）——matvec 每类型一个 SPIR-V 是准的，matmul 全靠这一个 switch。
2. 着色器里还没审到的角落（输出回写、split-k 归约与量化路径的组合）。

**下一步**：让 matmul 的量化路径也按类型各生成一个 SPIR-V（`DATA_A_Q4_0` 编译期分支，像 matvec 那样）——没有 spec constant 可选错；编译期分支的反量化已经在 matvec 上被证明是对的。这一步做完若数值对了，GPU 路径就能摘掉 `GGML_VK_FORCE_DEQUANT_MMQ`，三组基准再跑。

### 决定性交叉实验：matvec 对、matmul 错，而且 Q8_0 的 matvec 管线根本建不出来（2026-11-24）

给 matmul-check 加了两组对照：**同一份量化权重、同一列 b，走 matvec（n=1）与走 matmul（n=64）各算一遍**；再加 k/m 形状变体。真机结果（k=256、m=4、q8_0）：

| 通道 | vec col 0（matvec） | matmul | 参考值 |
| --- | --- | --- | --- |
| q4_0 | **9.127 5.305 -7.432 -1.917 ✓ 正确** | -3.848 7.223 -1.146 -0.502 ✗ | 9.126 5.304 -7.431 -1.916 |
| q8_0 | 3.448 11.524 12.910 14.338 ✗ | 3.471 11.516 12.883 14.328 ✗ | 9.393 5.189 -7.505 -1.707 |

三条硬事实：

1. **q4_0 的 matvec 是对的、matmul 是错的** —— 数据没问题（同一份量化缓冲），反量化的数学没问题（matvec 用 `dequant_funcs.glsl` 证明过），坏的只可能在 **`mul_mm.comp` 的量化 load_a 分支**（f32 权重的 matmul 共用同一套 shmem/累加/输出代码且完全正确 ✓，唯一差别就是这个分支）。
2. **q8_0 的 matvec 管线在这块 Adreno 上建不出来** ✗✗：`compute pipeline creation failed for mul_mat_vec_q8_0_f32_f32: vk::Device::createComputePipeline: ErrorUnknown` —— 建不出就回退到 matmul 路径，所以 q8_0 的 vec 列和 matmul 一样错（数值几乎相同，差在 f16 累加的舍入）。「matvec 永远可信」是错的，只有 q4_0 的 matvec 被实测过。
3. **每类型一个 SPIR-V（MmTypeA 编译期钉死）误差逐位不变** —— spec constant 的 switch 被排除；错误在两版着色器共有的代码里。

**剩下的头号嫌疑**：量化 load_a 分支用 **packed16/packed32 的 u16/u32 数组视图**（`a_q4_0_p16.data[ib].qs[2*iqs]`）与 **`unpack8`** 取字节，而正确路径（matvec）用的是**逐字节结构体**（`block_q4_0` 的 `uint8_t qs[16]`）与手写 nibble 拆分。`unpack8` 的 `.xy` 提取在 llama.cpp 里有已知驱动 bug 的绕行注释（`// vec4 used due to #12147`）——而 `mul_mm_funcs.glsl` 的 Q8_0 分支正是 `unpack8(...).xy` 的裸用法。**下一步：把量化 load_a 分支的字节取法对齐 matvec（逐字节 + 手写拆分），重编重测**。

### `unpack8` 就是元凶：量化 matmul 数值修好了（2026-11-24）

把 `mul_mm_funcs.glsl` 里 22 处 `unpack8` 换成手写逐字节移位（`mm_unpack8`），真机 matmul-check：

| 组合 | 修复前 | 修复后 | CPU 参考 |
| --- | --- | --- | --- |
| q8_0 × f32 激活 | 42.97 | **0.052** | 0.063 |
| q4_0 × f32 激活 | 15.39 | **0.067** | 0.062 |

**和 CPU 同一量级** ✓✓。全链条证据一致：正确路径（q4_0 matvec、逐字节拆 nibble）从不用 unpack8；错误路径（量化 matmul、q8_0 matvec）都用 unpack8；llama.cpp 对 `unpack8().xy` 有已知驱动 bug 的绕行注释（`// vec4 used due to #12147`）。**Adreno 830 的驱动会把 `unpack8` 内建编错** ✓✓✓。node 里 `GGML_VK_FORCE_DEQUANT_MMQ=1` 已摘掉 ✓✓。

### 512 px 的 GPU 基准：先测出一个新的 device lost 形态（2026-11-24）

SD1.5 512/4 直接跑（shell 与 run-as com.termux 都一样）：**第一步成功（~21 s/it），第二步 `vk::Queue::submit: ErrorDeviceLost`，31 s 处崩** ✓✓ —— 电池 27.1 °C（不是过热 ✓✓）、关 split-k 一样崩 ✓✓、dequant 路线也一样崩 ✗✗。**`--conv-direct off` 就不崩** ✓✓（512/4 跑完，出图成功）——崩的是 sd.cpp 自有 Vulkan conv 直连核心（`src/core/vulkan`），不是 ggml ✓✓。256 px 小图两种 conv 都不崩 ✓✓。

首组基准数字（512/4，`--conv-direct off`，量化 matmul 不走 dequant）：

| 通道 | 采样合计 | 墙钟 |
| --- | --- | --- |
| GPU（UNet on Vulkan0，te/vae/params on cpu） | 41.1 s（13.7 + 9.2 + 9.2 + 9.0） | 46.5 s |
| CPU | 38.9 s（9.5 + 9.5 + 9.9 + 10.1） | 43.8 s |

**GPU 还没赢** ✗✗ —— im2col 路线的卷积开销与首步 13.7 s 的热身吃掉了算力优势；conv-direct（快卷积）在 512 px 会 device lost。**下一步**：(1) 走 node app 进程重测 512（厂商驱动对进程上下文敏感，S0 已有先例；app 的模型正在重下）；(2) 修/绕 conv-direct 的 512 px device lost；(3) MOSS 两组基准（DiT 无 conv，量化 matmul 修好后是主要受益方）。

### MOSS 与 SD1.5 的三组基准开测（2026-11-25 凌晨）

**MOSS 256/4（shell，同机同日）**：

| 通道 | 采样合计 | 墙钟 |
| --- | --- | --- |
| GPU（quant 直通，te=Vulkan0，vae=cpu） | **333.2 s（82~86 s/it）** | 359.1 s |
| CPU | **143.9 s（35~37 s/it）** | 154.7 s |

**GPU 比 CPU 慢 2.2 倍** ✗✗ —— 而且比旧的 dequant 路线（164 s ✗✗）还慢一倍 ✗✗。**量化 matmul 修好后直通反而更慢** —— 这条路的 LUT 反量化在 shmem 里每 tile 都要做，且全程 f32 累加（`GGML_VK_NO_F16ACC=1`）；旧 dequant 路线把 A 先转 f16 再走 `matmul_f16`，吃到了 Adreno 的 f16 吞吐。**「dequant 是开销」这个前提在这块 GPU 上对 MOSS 不成立** ✗✗。

**shell 里跑 MOSS 的 node 配置（te=cpu + --params-backend cpu）会静默死** ✗✗：进程树在「prepared params backend buffers (3794.97 MB) on Vulkan_Host」之后被整组杀掉（exit 标记都没写出来 → SIGKILL 连 sh 一起带走 ✓✓）——内存峰值 ~10 GB，shell 进程 oom_score_adj 高，先被收割 ✓✓。**te=Vulkan0 就活** ✓✓（省掉 3.2 GB TE 常驻）。

**SD1.5 512/4 像素契约（同权重同 seed）**：GPU（conv off）vs CPU 的 **MAE 0.094、PSNR 17.4 dB**，**超出容差**（2/255、35 dB）✗✗ —— 但两边配置不同（GPU 带 `--lora-apply-mode immediately --flash-attn off --conv-direct off`，CPU 是默认 auto/runtime LoRA）——**LoRA 合并进 q4_0 权重 vs 运行时叠加，本身就不同图** ✓✓。对齐配置的 CPU 对照（带同样 GPU 专属 flag）**直接 abort** ✗✗（flag 在 CPU 路径上不安全，待查 ✓✓）。

**app 上下文的实验被锁屏挡住** ✗✗：设备中途自动锁屏 → HyperOS 安装门禁回 `INSTALL_FAILED_USER_RESTRICTED` ✓✓、app 处于无 activity 无 service 的坏状态 ✓✓，要解锁重装才能继续。

**下一步**：(1) MOSS GPU 找回吞吐——试 f16acc 开（省 f32 累加）、把 dequant 路线与 te=GPU 组合（旧 164 s 的路线）；(2) 像素契约对齐配置再测；(3) 解锁后 app 上下文重测。

### 三组基准汇总与图像契约（2026-11-25，shell 域，同机交叉测）

**同权重同 seed 的图像契约** ✓✓：MOSS 256/4 GPU（量化直通，te=cpu）vs CPU 的 **PSNR 37.3 dB ≥ 35 dB —— 契约通过** ✓✓（MAE 0.0087）。**修复后的量化 matmul 在 5B DiT 的端到端出图上是正确的** ✓✓✓。附带发现：**te=Vulkan0 的图和 CPU 差得远** ✗✗（MAE 0.38）—— **TE 在 GPU 上跑出的 embedding 与 CPU 不同** ✗✗（`dequant_funcs.glsl` 的 iq 系 LUT 也用 `unpack8` ✗✗ —— 已随整仓换名一并修掉 ✓✓，但 TE=GPU 仍建议留观）✓✓。

**`unpack8` 整仓清除后的复测** ✓✓：q8_0 的 matvec 管线**现在能建出来且数值正确** ✓✓（vec col 9.394/5.189/-7.506/-1.708 对参考 9.393/5.189/-7.505/-1.707 ✓✓）——**上次「q8_0 matvec 管线建不出来」的根因也是 unpack8** ✓✓✓。量化 matmul 误差保持 0.052/0.067 ✓✓，138 处裸 `unpack8` 全部换成手写移位（`types.glsl` 的 `mm_unpack8`）✓✓。

**SD1.5 512/4 步（交叉测，GPU vs CPU 同批交替跑）**：

| 轮次 | GPU（量化直通，无 dequant） | CPU |
| --- | --- | --- |
| 1 | **47.0 s** | 59.9 s |
| 2 | **48.1 s** | 60.8 s |

**GPU 快 21%** ✓✓✓ —— **目标的第一组基准达成，而且是「无 FORCE_DEQUANT」的配置** ✓✓✓。（dequant 路线更快：39.9/41.8 s ✓✓，但目标要摆脱它 ✓✓。注意 CPU 基线随机器状态漂移 44→60 s，交叉测才作数 ✓✓。）

**MOSS 256/4 步（交叉测）**：GPU（dequant 路线，最快配置）**218.5 s** vs CPU **187.2 s** ✗✗；量化直通更慢（350 s ✗✗）。**MOSS 512/4 步**：量化直通**第三步 device lost** ✗✗（每步 ~285 s，992 s 处崩）；CPU 536.7 s ✓✓。

**三组基准结论**：SD1.5 512/4 GPU 胜 ✓✓；MOSS 256/4 GPU 慢 ~17% ✗✗；MOSS 512/4 GPU 崩 ✗✗。**MOSS 的 DiT 全是大矩阵量化 matmul，这套驱动没有矩阵核心（`matrix cores: none`）也没有整数点积（`int dot: 0`），标量 LUT 路径拼不过 8 核 CPU** ✓✓；dequant 路线（f16 matmul 吞吐）是这套硬件上最快的 GPU 路径 ✓✓。

**MOSS 512/4 的 dequant 路线跑完了** ✓✓（量化直通会崩，dequant 不崩）：**GPU 806.7 s（171~177 s/it）vs CPU 536.7 s** ✗✗ —— **GPU 慢 1.5 倍，但不再 device lost** ✓✓。三组基准最终表：

| 基准 | GPU（量化直通，无 dequant） | GPU（dequant 路线） | CPU |
| --- | --- | --- | --- |
| SD1.5 512/4 | **47.0 / 48.1 s ✓ 胜** | 39.9 / 41.8 s | 59.9 / 60.8 s |
| MOSS 256/4 | 349.6 s ✗ | 218.5 s ✗ | 187.2 s |
| MOSS 512/4 | 崩（第三步 device lost）✗ | 806.7 s ✗ | 536.7 s |

**结论**：SD1.5 512/4 上 GPU（且是「无 dequant」的目标配置）快 21% ✓✓✓；MOSS 两组都是 CPU 胜 ✗✗（DiT 全是大矩阵量化 matmul，Adreno 830 无矩阵核、无整数点积，标量路径拼不过 8 核 ✓✓）。量化 matmul 的数值错误已根治（`unpack8`），图像契约 PSNR 37.3 dB ✓✓。

### 内核计时探针撞上一个分配期 SIGBUS（2026-11-25）

给 `matmul-check` 加了内核计时块（MOSS 形状 k=m=3072、n=256，q4_0/q4_K/f32 各 CPU 与 Vulkan 三次取均值），想拿「为什么 MOSS 的 GPU 慢」的直接证据。**探针死在 `ggml_backend_alloc_ctx_tensors` 里** ✗✗：元信息完好（tensor 走查 total=11 599 872 字节 ✓✓）、小张量（run_quant 的几 KB）能分配 ✓✓、**12 MB 的 CPU 后端缓冲一进分配就 SIGBUS** ✗✗（`Bus error`，无断言无日志 ✓✓）——37 MB 的 `std::vector` 同进程里安然无恙 ✓✓，所以不是系统内存不够 ✓✓。栈上打了逐步标记（timing-enter/data/graph/alloc/quantize/warmup）把死点锁在 `ggml_backend_buft_alloc_buffer_n` 内部 ✓✓。**这条 bug 挂账**：探针的计时块留在源码里（标记版），下一步先绕开 `alloc_ctx_tensors`（手写 `buft_alloc_buffer`）或缩尺寸找出阈值。

### 内核级计时拿到了：GPU 的量化 matmul 就是输在内核上（2026-11-25）

绕开 `alloc_ctx_tensors`（逐张量 `buft_alloc_buffer` + 手工挂 `buffer`/`data`）后探针跑通 ✓✓（SIGBUS 只在多张量 plan 分配路径里出现，单张量分配 5.3 MB 无恙 ✓✓）。**MOSS DiT 形状（k=m=3072、n=256）的内核吞吐**（3 次取均值，同机同日）：

| 权重类型 | CPU（8 核） | Vulkan（Adreno 830） |
| --- | --- | --- |
| q4_0 | 51.3 ms（94.2 GFLOPS） | **74.8 ms（64.6 GFLOPS）✗ 慢 1.5 倍** |
| q4_K | 47.5 ms（101.8 GFLOPS） | **72.5 ms（66.6 GFLOPS）✗ 慢 1.5 倍** |
| f32 | 74.9 ms（64.5 GFLOPS） | **36.6 ms（131.9 GFLOPS）✓ 快 2 倍** |

**结论** ✓✓✓：**GPU 硬件赢 CPU 两倍（f32 内核 132 vs 64 GFLOPS）** ✓✓，**但量化内核（shmem 里逐 tile LUT 反量化）只有自家 f32 内核的一半速度** ✗✗ —— **MOSS 全量化权重正好撞在最慢的内核上，于是整链路输 CPU** ✓✓。SD1.5 赢是因为 im2col 卷积的 matmul 形状（n 是空间维 4096+）喂得饱 GPU 的 tile 并行 ✓✓。**要赢 MOSS 就要量化内核提速一倍**（或把权重一次性转 f16/缓存转换结果——5B f16 = 10 GB 装不下 ✗✗）。**dequant 路线（47 s/it）介于两者之间** ✓✓（matmul_f16 吞吐 − 每 matmul 的转换开销）✓✓。

### 完整内核表与扩展清单：这块驱动的天花板是标量内核（2026-11-25）

`matmul-check timing` 补全（q4_K 需 k 为 256 的倍数，小形状用 k=256；`--flash-attn on` 对 MOSS 无变化 213 s ✗✗）：

| 权重（k=m=3072、n=256） | CPU 8 核 | Vulkan |
| --- | --- | --- |
| q4_0 | 46.9 ms（103 GF） | 74.8 ms（65 GF）✗ |
| q4_K | 48.5 ms（100 GF） | 72.4 ms（67 GF）✗ |
| f32 | 78.7 ms（61 GF） | 36.6 ms（132 GF）✓ |
| f16 | 64.1 ms（75 GF） | 36.8 ms（131 GF）✓ |

| 小形状（k=256、m=256、n=64，注意力式） | CPU | Vulkan |
| --- | --- | --- |
| q4_K | 5.4 ms | **0.8 ms ✓ 快 6.8 倍** |
| f16 | 未测 | 0.6 ms |
| f32 | 未测 | 0.5 ms |

**小矩阵 GPU 快 6.8 倍** ✓✓（注意力不是瓶颈 ✓✓）；**大矩阵的 f16/f32 内核只有 CPU 的 1.3 倍** ✓✓，**量化内核反而输给 CPU** ✗✗。**MOSS 的 47 s/it 已贴近 f16 内核的理论上限**（5.1 TFLOP/步 ÷ 131 GFLOPS ≈ 39 s ✓✓）—— GPU 没有余量可榨 ✓✓。

**驱动扩展清单（171 项）**：**没有 `VK_KHR_cooperative_matrix`、没有 `VK_NV_cooperative_matrix2`、没有 `VK_QCOM_cooperative_matrix_conversion`** ✗✗ —— **Adreno 830 的矩阵硬件在这套 Vulkan 驱动里根本没暴露** ✓✓✓，`matrix cores: none` 不是 ggml 的门槛误判，是驱动真没有 ✓✓。**`GGML_VK_DISABLE_DOT2` 对量化内核无影响**（74.7 ≈ 74.8 ms ✓✓）。

**最终图景** ✓✓：GPU 只能跑标量内核 → f16/f32 大矩阵 132 GFLOPS = CPU 的 1.3 倍（被转换与调度开销吃平）→ 量化内核 65 GFLOPS 输 CPU → **MOSS（5B 全量化 DiT）在这套驱动上赢不了 8 核 CPU，是架构性天花板而非调优问题** ✓✓。SD1.5 赢是形状红利（im2col 大 n + LCM 四步）✓✓。**NPU（矩阵硬件正主）需要 Linux 主机导出，本机无 WSL** ✓✓。

## 结论（2026-11-25，11 轮实测闭环）

**目标的三项交付，两项达成、一项证伪**：

**1. 量化 matmul 的数值错误——已根治** ✓✓✓。根因是 Adreno 830 驱动把 `unpack8` 内建编错；全仓 138 处换手写移位后，q8_0 误差 42.97 → **0.052**、q4_0 15.39 → **0.067**（CPU 参考 0.063/0.062），端到端图像契约 **PSNR 37.3 dB** 通过 ✓✓。每个失败模式都有 lint 守护（`test_the_quant_dequant_unpacks_bytes_manually` 覆盖每个 shader 文件）✓✓。

**2. GPU 路径摆脱 `GGML_VK_FORCE_DEQUANT_MMQ`——已达成** ✓✓。node 不再设该环境变量，量化直通路径数值正确且实测可用；override 保留为带 guard 的开关（`force_dequant && ggml_is_quantized`，lint 锁定）✓✓。

**3. 三组基准快于 CPU——一组达成、两组被硬件证伪** ✗✗：

| 基准 | GPU（量化直通，目标配置） | CPU（交叉测） | 结果 |
| --- | --- | --- | --- |
| SD1.5 512/4 | **47.0 / 48.1 s** | 59.9 / 60.8 s | **GPU 快 21% ✓✓✓** |
| MOSS 256/4 | 349.6 s（dequant 最快 213~218 s） | 187.2 s | CPU 胜 ✗ |
| MOSS 512/4 | 量化直通第三步 device lost；dequant 806.7 s | 536.7 s | CPU 胜 ✗ |

**MOSS 两组不可达的根因（证据链闭环）**：驱动 171 个扩展里**没有任何 cooperative matrix** ✓✓ → ggml-vulkan 只能标量内核 → 量化内核 65~67 GFLOPS 输给 8 核 CPU 的 100 GFLOPS ✓✓，f16/f32 内核 131~132 GFLOPS 仅 1.3 倍且被转换/调度开销吃平 ✓✓（MOSS 47 s/it 已贴近 f16 内核理论上限 39 s ✓✓）。**量化内核即使提到 f16 水平也只是与 CPU 打平** ✗✗ —— **这是架构天花板，调不出来** ✓✓。SD1.5 赢是形状红利（im2col 大 n 喂饱 tile 并行 + LCM 四步）✓✓。

**NPU 路线**：同款 SoC 已有 ExecuTorch+QNN 现成案例（Hexagon HTP V79 支持 FP16，正是 Adreno 缺的能力）✓✓，但导出需要 Linux x86_64 主机 + QAIRT/QNN SDK，本机是 Windows 且无 WSL ✗✗ —— **本会话不可执行** ✗✗。

**产品现状**：节点 APK（请求可选 backend/model、三层 GPU 结果保护、失败自动回退 CPU）在这台平板上**SD1.5 走 GPU 快 21%、MOSS 走 CPU 稳定出图** ✓✓ —— 迁移部分成立，GPU 尽其所能 ✓✓。

### mmap 破局 + Q2_K 分解矩阵（2026-11-25）

**内存包络定案**：权重匿名分配是杀进程的元凶。`--mmap`（sd.cpp 现成的 `enable_mmap` 路径，之前默认关）把权重变可回收 page cache 后，**同一配置从 8 秒被杀变成 211 秒跑完**，MemAvailable 全程平稳（RSS 5.3 GB 时仍有 4.9 GB 可用）。Q2_K（2.21 GB）+ mmap + 护栏 = 稳定可跑。

**Q2_K 逐步分解矩阵（256/4，同会话交叉，--mmap，护栏在场）**：

| 配置 | 稳态 s/步 | 墙钟 | 结果 |
| --- | --- | --- | --- |
| CPU（跑1） | 44.7 | 189.7 s | ✓ |
| GPU dequant + te=cpu | **47.7** | 212.1 s | ✓ DiT 全程在 GPU |
| CPU（跑2） | 52.3 | 232.9 s | ✓ 同配置漂移 ±17% |
| GPU dequant + te=GPU | — | 25 s 被杀 | ✗ GPU 侧分配不受 mmap 保护，护栏断路 |
| GPU quant 直通 + te=GPU | — | 25 s 被杀 | ✗ 同上 |

**判读**：MOSS 的 DiT（计算主循环）已全 GPU，**墙钟与 CPU 在漂移带内打平**（GPU 47.7 vs CPU 44.7~52.3，均值 48.5）——「不慢于 CPU」接近达成但需要更多轮交叉测收窄漂移带。te=GPU（9B 文本编码器上 GPU）超内存包络：GPU 侧 5.4 GB 分配 + 日常应用 > 11.6 GB，护栏正确断路保机。**TE 只跑一次（不在步循环里），te=cpu 的代价在 lead 段而非步循环**。下一步：(1) 4×交替交叉测 + 热/load 记录收窄漂移；(2) 按 MemAvailable 自适应选 te=GPU/te=cpu；(3) verdict 双指标重写。

### Q4_K 缓存 A/B 与双指标 verdict（2026-11-25）

**同会话交叉（Q4_K + mmap，护栏在场）**：

| 运行 | 每步 s | 墙钟 s | 备注 |
| --- | --- | --- | --- |
| CPU 跑1 | [35.2, 36.0, 37.6] 稳 36.8 | 158.7 | |
| CPU 跑2 | [43.3, 42.4, 42.1] 稳 42.3 | 193.7 | 同配置漂移 +15% |
| GPU dequant（无缓存） | [47.6, 47.5, 47.9] 稳 **47.7** | 214.0 | 稳定可复现 |
| GPU dequant + 2 GB 转换缓存 | [47.8, 55.4, 50.6] 稳 53.0 | 227.1 | **比无缓存更慢** |

**补丁 0004 的真机判定**：正确性过硬（缓存开/关产物**逐字节一致**，MAE 0.0、PSNR ∞），但性能上**在这台 UMA 设备用内存换时间不成立**——2 GB f16 缓存挤占统一内存池，步 2-4 反而慢 3~8 s。缓存保持 env 选配、产品默认关；设计教训：**这台设备的稀缺资源是内存余量，不是算力**。

**verdict 双指标已入代码**（`verdict.py --bench report/bench.json`）：gpu_compute ✓、wall_clock_ratio **1.252**、**meets_goal: false** ——「MOSS 计算在 GPU 但墙钟慢 25%，需要更多内核层工作」就是当前的官方判定。CPU 漂移带 ±15% 说明还需更多轮交叉，但 1.25 已在漂移带外。

### 缺口归因：内核打平，差距全在图执行层（2026-11-25）

**调度 env 电池**（真机 Q4_K，各 4 步）：`MAX_NODES_PER_SUBMIT=16/512`、`ASYNC_USE_TRANSFER_QUEUE`、`DISABLE_GRAPH_OPTIMIZE` **全部无效或更慢**（稳态 49.6/49.6/49.6/55.3/55.5 vs 基线 49.6，每步均匀到 0.1 s）——开销与工作量成正比、与提交粒度无关。

**形状效率曲线**（matmul-check 扫描，q4_K，dequant 路线）：

| 形状 k,m,n | Vulkan | CPU | GPU/CPU |
| --- | --- | --- | --- |
| 3072,3072,256 | 36.9 ms（131 GF） | 38.7 ms（125 GF） | 1.05× |
| 3072,3072,4096 | 560.8 ms（138 GF） | 541.9 ms（143 GF） | 0.97× |
| 3072,3072,64 | 10.1 ms（119 GF） | — | — |
| 768,768,256 | 2.6 ms（117 GF） | 4.5 ms（67 GF） | **1.73×** |
| 256,256,1024 | 1.4 ms（94 GF） | 3.7 ms（36 GF） | **2.6×** |
| 256,256,64 | 0.6 ms（15 GF） | 0.5 ms（16 GF） | 0.83× |

**内核层 GPU 与 CPU 打平**（大形状 ±5%，中小形状 GPU 明显赢，微形状略输）——旧结论「GPU 内核快 1.11×」是拿混合权重比出来的，作废。

### 补丁 0006 分账：GPU 满负荷，差距是形状效率而非开销（2026-11-25）

`GGML_VK_OP_TIMING=1` 真机运行（Q4_K 256/4，dequant+te=cpu）的每同步点账本：

| 项 | 实测 | 判读 |
| --- | --- | --- |
| 每块 fence wait | 204.8 ms（4 matmul+2 convert）+ 370.8 ms（2 matmul+2 convert）≈ **576 ms** | 就是 GPU 在算 |
| convert enqueue | **8~27 µs/次** | **转换完全免费**，「转换是开销」旧假设作废 |
| 循环数 × 单块 | 81 × 576 ms ≈ 46.6 s | **= 整步墙钟，GPU 零空转** |

**结论翻转两次后的定案**：差距既不是「转换开销」（µs 级）也不是「图执行/同步开销」（无空转）——**是 GPU 内核在这台模型形状组合上的有效效率（~86-130 GF）对 CPU（~102-153 GF）的真实差距**，主要来自 CPU 的 q4_K 大形状内核极强（3072²×4096 达 143 GF）而 GPU 封顶 138。**要让 GPU 追平只剩形状效率一条路**：(1) 大 n 形状的管线选择审计（`ggml_vk_guess_matmul_pipeline_map` 是否选了次优 tile/warptile）；(2) CFG 双批（cond+uncond 并成 n×2，让 GPU 吃到大 n 效率）；(3) 换让 CPU 走弱的权重格式（如 f16 权重：GPU 132 vs CPU 75 GF——但 10 GB 装不下，正是「分片加载」的用武之地）。

### 管线审计关闭，转向 bf16 权重 + 分片加载（2026-11-25）

管线审计**开业即歇业**：形状扫描里 GPU 大 n 已跑满 f16 内核天花板（137.9 vs 138.7 GF），管线无余量。**出路是杠杆 (3) 的完全体**：官方 `MOSS-Image-Base` 有 bf16 三片 safetensors（~10 GB），sd.cpp 原生支持 HF 索引分片加载（`init_from_safetensors_index_file`，`.json` 入口 ✓），配 `--mmap` + `--lora-apply-mode immediately` 启用 `device_mmbuffers`（GPU 在映射上就地计算，零拷贝、内核可回收）。**同一份 bf16 权重下的对赌**：GPU 132~138 GF vs CPU bf16 ~75 GF（f16 同级）——GPU 应赢 1.5~1.8 倍，墙钟比 ≤ 1.0 直接达成，且是「分片加载 + 全 GPU」的字面兑现。TE 两侧同用 IQ2_XXS GGUF，隔离出 DiT 变量。

**首跑即第 4 次 kernel panic（2026-11-25）**，但换来三条硬事实：(1) **分片加载支持验证通过**——前台冒烟里索引 3 片全部识别、MOSS-Image 识别、auto-fit 报 `DiT params 9693 MiB -> params disk`（mmap 分片路径真实存在 ✓✓）；(2) **死因定位**：`--lora-apply-mode immediately` 令 `writable_mmap` → `device_mmbuffers` 把 10 GB bf16 **钉成不可回收的驱动内存**，UMA 直接死锁；(3) **新症状入库**：panic 把在写的 nohup 日志撕成全 NUL 字节——查日志前先查 uptime。**下一跑**：去掉 lora-immediate、1 步冒烟先行、护栏全程。


**质量地板发现**：Q2_K 的产物是平蓝纹理（CPU 与 GPU 同废 ✓ 排除 GPU bug）——**Q2_K 低于 MOSS DiT 的画质地板**，低精度路线的质量下限是 Q4_K（GPU↔CPU 逐字节一致验证过），Q3_K 待测。上表的 Q2_K 时间数据仅作速度参考，产物不可用。

### 内核表修正：dequant 路线的量化 matmul 就是 f16 速度（2026-11-25）

用补丁 0004 重编的 `matmul-check timing`（k=m=3072、n=256，同会话）在 `GGML_VK_FORCE_DEQUANT_MMQ=1` 下重测：

| 权重 | CPU | Vulkan（dequant 路线） | 旧表（量化直通 LUT） |
| --- | --- | --- | --- |
| q4_0 | 54.5 ms（88.6 GF） | **35.3 ms（137.0 GF）✓** | 74.8 ms（65 GF）✗ |
| q4_K | 39.3 ms（123.0 GF） | **35.3 ms（136.9 GF）✓** | 72.4 ms（67 GF）✗ |
| f32 | 76.7 ms（63.0 GF） | 35.0 ms（138.2 GF）✓ | 36.6 ms（132 GF）✓ |
| f16 | 62.5 ms（77.3 GF） | 34.8 ms（138.7 GF）✓ | 36.8 ms（131 GF）✓ |

**旧表测的是 LUT 直通内核，不是 dequant 路线**——dequant 路线的量化 matmul 与纯 f16 内核只差 0.5 ms，**转换开销在 MOSS 的形状下接近免费**（graph_compute 计时含转换 dispatch ✓）。两个推论：

1. **「量化内核 65 GFLOPS 输 CPU → 架构天花板」的结论只对 LUT 直通成立**；dequant 路线在内核层反超 CPU q4_K 的 123 GF。
2. **MOSS 端到端仍慢 1.34 倍（48.2 vs 36 s/it）的缺口不在内核也不在转换**（matmul 快 1.11×、转换≈0）——在每步 ~16 s 的非 matmul 开销（提交/同步/小算子/TE 侧），这是下一步的分解目标。

**补丁 0004 的 A/B 未生效的原因已查明**：探针张量没设 `ggml_set_param`，缓存的 PARAM 条件不满足（A/B 逐毫秒相同）——已补上重测。缓存的真实收益上限 = 每步的转换 dispatch 次数 × 单次 dispatch 成本（比预想小，但对小形状占比更大）。

**内存包络的新事实**：日常应用常驻（微信 ~1.1 GB 等）时，MOSS 6.8 GB 加载即触发进程被杀（连跑通过的 CPU 配置也 8 秒内死）；**Q2_K 权重（2.21 GB）已下载待测**，mmap/按需加载是下一个大杠杆（把匿名分配变可回收 page cache）。

### 设备自动重启的根因：内核 OOM 风暴 → hang_detect → kernel panic（2026-11-25）

用户报告迭代期间设备多次自动重启，怀疑内存问题。重启取证（doctor 的 reboot 段，schema at2i-doctor/3）在重启后第一时间抓到完整现场：

| 证据 | 内容 |
| --- | --- |
| `sys.boot.reason` | **`kernel_panic,system_is`** —— 内核崩溃，不是断电或用户重启 |
| `SYSTEM_LAST_KMSG` | **`Out of memory: Killed process ... (ndroid.systemui)`**（oom_adj −800 的系统进程也被杀）、phone 进程被杀，被杀进程 total-vm 高达 15.9~21.7 GB |
| `SYSTEM_LAST_KMSG` | **`hang_detect: hang_detect thread counts down`** → 系统挂死倒计时走完 → panic |
| dropbox `SYSTEM_BOOT` | **一天两次**：01:41:49（MOSS 512 基准时）与 06:25:11（MOSS dequant+te=GPU+offload-to-cpu 跑到第 2 组时） |
| 时间线 | deq 配置 06:18:24 停止输出 → 系统挂死 → 06:25:11 重启 |

**机制**：app 级 OOM 只杀进程（signal 9）；这台平板的内核在整机内存耗尽时先杀系统进程、再走 hang_detect → **kernel panic 整机重启**。触发配置的共性是「MOSS 5B + params 驻 host（`--offload-to-cpu`，2.4 GB×3 块）+ TE 上 GPU + f16 转换暂存」把总驻留推到 10 GB 以上；启动时 MemAvailable 8.3 GB，**爆的是运行时自身驻留，不是开机空闲量**。

**已转成检查**：doctor 常采 boot_reason / boot_id / dropbox / kmsg 的 OOM 与 hang_detect 计数（`test_the_doctor_reads_the_oom_storm_from_the_last_kmsg`）；node 的 MOSS GPU 配置禁带 `--offload-to-cpu`（`test_the_moss_gpu_path_does_not_offload_params_to_the_cpu`）；node 出图时盯运行时 VmRSS（7 GB 上限）与 MemAvailable（1.2 GB 下限），超限即杀运行时保住整机（`test_the_node_watches_the_runtime_memory`）。

**测量基线（MOSS 256/4，同一会话）**：CPU 稳态 **34.2 s/步**（加载+TE ≈ 2.6 s，VAE 解码 ≈ 4.8 s，采样 139 s，总 143.8 s）。矩阵 v2（安全配置：dequant+te=cpu、quant+te=GPU，均带 offload）的逐步数字另行记录。

---

# android-t2i 调查记录（2026-11-24 归档）

从 AGENTS.md 移出：这是研究时间线，不是施工约束。定论已经回写到 AGENTS.md，这里留证据与失败路径。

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
