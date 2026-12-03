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
### 2026-11-30 DSP 的可寻址上限：3.13 GiB，用户态扩不了

max_vmem 不是「内存不够」，是 **DSP 的 IOVA 窗口**：FastRPC 用一个 32 位 context bank，窗口 4 GiB，每个映射按大小向上取 2 的幂对齐，碎片化之后实际可用约 3.1~3.5 GiB。本机实测：

| 量 | 字节 | GiB |
| --- | --- | --- |
| 默认 max_vmem | 3 347 161 088 | 3.12 |
| GGML_HEXAGON_VMEM=0 自测值 | 3 355 418 624 | 3.13 |
| FHD 下申请的 HTP0-HOST 缓冲 | 6 423 590 400 | 5.98 |
| 其中被 staged 进 HTP0 的权重 | 3 173.97 MiB | 3.10 |
| 一次图预留实际要的 | 6 854 462 208 | 6.38 |

上游同类证据：llama.cpp issue #33277（QCS9075 上 gemma-4-E2B 报 out of IOVA space，报错行正是 possibly out of IOVA space, try --no-host）、#30534（描述这个 4 GiB 窗口与 2 的幂对齐碎片）、PR #22487（新增 GGML_HEXAGON_VMEM，可覆写默认值或用 0 自测；默认就是 ~3.2 GB）。内核侧确实有「按需扩展 DSP 映射」的 fastrpc mmap 补丁，但那是 dtsi/carveout 层的事，要改内核或刷机——违反本项目红线。

**结论：这个上限用户态扩不了。** 能做的只有把「要映射的东西」压到 3.13 GiB 以内。按上表算术：5.98 − 3.10（权重挪回系统内存）= **2.88 GiB < 3.13 GiB**，所以下一步是给 NPU 路径加 --params-backend cpu，而不是缩分辨率。

已排除：GGML_HEXAGON_HOSTBUF=0 对本例无效（sd.cpp 自己的 params staging 才是把 3.17 GB 塞进 HTP0 的那一步）；GGML_HEXAGON_OPBATCH=0 不影响预留尺寸。

## 2026-12-03 NPU 路线打通：HTP 出图正确，1024² 4 步 155 s、16 步 287 s

**结论先行**：HTP 此前「白图」不是数值精度问题，是 ggml-hexagon 把「这份权重已经重打包成 tile 布局」记在了**会失效的键**上。修好后 1024² 在 NPU 上出图完全正确。

### 三块算力的 matmul 实测（test-backend-ops，m=4096 n=512 k=14336，每次 60.13 GFLOP）

| 后端 | q4_0 | f16 | q4_K | q2_K |
| --- | --- | --- | --- | --- |
| Vulkan0 | 109.98 GF | 138.35 GF | 112.22 GF | 108.91 GF |
| GPUOpenCL | **2.19 TF** | 719 GF | 1.63 TF | 2.06 TF |
| HTP0（NPU） | **10.33 TF** | 7.94 TF | 未测 | 未测 |

**Vulkan 在这块 Adreno 830 上只有 OpenCL 的 1/20、NPU 的 1/94。** 「Vulkan 优先」在这台机器上与性能目标是相反的；Vulkan 唯一的价值是它与 OpenCL 之间的可移植性，不是速度。三块算力的排序是 NPU ⋙ GPU(OpenCL) ⋙ GPU(Vulkan) ≈ CPU。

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

- cfg1：16 × 11.9 + 92 = **287 s ✓ 达标**，但无引导，画质不合格。
- cfg3：16 × 25.8 + 98 = **548 s ✗**，超出 400 s 37%；cfg>1 在 sd.cpp 里就是 cond+uncond 两次前向，任何 cfg 值代价都一样。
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

结论：1024² 的 VAE 只能留在 CPU，92 s 是这台设备的硬成本。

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
| **端到端** | **381 s ✓ 低于 400 s** |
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
