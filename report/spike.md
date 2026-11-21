| 项 | 值 |
| --- | --- |
| 机型 | 25091RP04C |
| SoC | SM8750P |
| Android | 17 |
| ABI | arm64-v8a |
| GPU | Adreno (TM) 830 |
| 可用内存 (MB) | None |
| 可用存储 | 244G |
| 电池温度 (C) | 32.8 |
| 设备 | b0b9a45b |
| 采样耗时 (s) | 47.14 |
| 解码耗时 (s) | 4.17 |
| 端上总耗时 (s) | 52.17 |
| 峰值 RSS (MB) | 2369.1 |
| 主机 CPU 采样耗时 (s) | None |
| 主机峰值 RSS (MB) | None |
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
| None | 27.16 |
| 1 | 27.16 |
| None | 30.61 |
| 2 | 30.61 |
| None | 31.03 |
| 3 | 31.03 |
| None | 30.59 |
| 4 | 30.59 |
| None | 30.77 |
| 5 | 30.77 |
| None | 30.95 |
| 6 | 30.95 |
| None | 31.06 |
| 7 | 31.06 |
| None | 31.48 |
| 8 | 31.48 |
| None | 31.46 |
| 9 | 31.46 |
| None | 31.8 |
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
