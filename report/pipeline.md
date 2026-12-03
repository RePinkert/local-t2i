# 从点击「生成」到图片落盘的完整流水线

实测日期 2026-12-03，设备小米平板 `b0b9a45b`，MOSS-Image Q4_0 + HTP0（NPU）+ CPU VAE。
数据来源：`artifacts/timeline1.out`（逐行打时间戳的 1024² 单步跑）、`artifacts/hp_*.log`、`vae_knobs.out`、`cpu_probe`。

## 一、两层结构

```
用户点「生成」
  │
  ├─【应用层 NodeServer.java / TinyHttp】
  │   1. HTTP 请求体解析（手写 JSON 取字段）              <10 ms
  │   2. 空闲内存检查 /proc/meminfo，不足直接 503          ~1 ms
  │   3. 拼命令行（backend / accel / 分片 / LoRA 标签）    ~0 ms
  │   4. ProcessBuilder 启动 sd-cli                      ~50 ms
  │   5. 守护线程：每 1 s 扫 /proc 找 pid、读 VmRSS、比内存底线
  │   6. 逐行读 stdout：识别阶段、unet out 计数、进度
  │   7. 进程退出后：PictureCheck（NPU 路径跳过）、落相册、回 JSON
  │
  └─【运行时层 sd-cli】
      8.  动态加载 + 后端初始化（HTP 注册、会话）        0.05 s
      9.  模型头解析 + 权重统计                         0.86 s
      10. 文本编码器权重加载（2.4 GB）                   1.41 s
      11. 文本编码（condition graph，CPU）              3.64 s
      12. 采样器初始化                                  0.26 s
      13. 首段（segment）权重装载                        1.66 s
      14. DiT 采样：N 步 × 每步一次完整前向              11.9 s/步
      15. （LoRA 路径）运行时 LoRA 应用                  +3.35 s/步
      16. VAE 权重加载                                  0.20 s
      17. VAE 解码（CPU，8 核跑满）                      77~98 s
      18. PNG 编码 + 落盘                               0.26 s
```

## 二、逐行时间戳的实测瀑布（1024²，1 步，cfg1）

| t (s) | 事件 | 本段耗时 |
| --- | --- | --- |
| 0.00 | 进程入口 | — |
| 0.05 | 第一条日志（后端注册） | 0.05 |
| 0.91 | 模型头解析完（DiT 3069 MiB / TE 2365 MiB / VAE 122 MiB） | 0.86 |
| 2.31 | TE 权重加载完 | 1.41 |
| 4.49 | **文本编码完** | 3.64 |
| 4.75 | 采样器就绪 | 0.26 |
| 6.25 | 首段权重装载完（336/463 张量） | 1.66 |
| 19.06 | **DiT 一步完** | 12.81 |
| 19.31 | VAE 权重加载完 | 0.20 |
| 95.93 | **VAE 解码完** | 76.62 |
| 96.21 | PNG 落盘 | 0.28 |

**固定开销 ≈ 7.9 s**（进程入口到第一个 DiT 步），与步数无关；**每步 11.9 s**；**VAE 77–98 s** 与步数无关。

## 三、各阶段的可优化空间

| 节点 | 实测成本 | 已试过 | 还能做什么 | 预计收益 |
| --- | --- | --- | --- | --- |
| 17. VAE 解码 | 77~98 s | GPUOpenCL（更慢且失败）、Vulkan（崩）、`-t 4/8`、`--vae-tiling` 512、`vae.`=f16、`--conv-direct vae=on`、`--flash-attn vae=on` | 只剩「CPU 后端按 armv8.2+fp16+dotprod 重编」再配 f16 VAE 重测 | 未知，0~30 s |
| 14. DiT 单步 | 11.9 s（MUL_MAT 3.9 / FA 2.6 / **逐元素 5.4**） | `MM_SELECT`、`NHMX`、`FA_SELECT`、`RT_REPACK`、`OPFUSION` 全试过，默认即最优 | 逐元素融合（affine 合并、消 CONT/CONCAT）、激活 f16 | **2~3 s/步**，cfg3 16 步 −100 s 级 |
| 15. LoRA 运行时应用 | +3.35 s/步 | `--lora-apply-mode immediately` 在 HTP 上 **ABORT**（`run the operation (CPY)`，hexagon 后端不支持 CPY 就直接 abort） | ① 给 hexagon 实现 CPY / 让 CPY 回退 CPU；② 离线把 LoRA 烘进 GGUF | 4 步 LoRA −13 s（155→142），且消掉一类运行时路径 |
| 11. 文本编码 | 3.64 s | — | TE 走 dotprod 重编、或 TE 上 GPU、或按 prompt 缓存 embedding | −1~2 s（改 prompt 时才有意义） |
| 13. 首段权重装载 | 1.66 s | — | 与文本编码重叠（预取下一个 segment） | −1.6 s |
| 10. TE 权重加载 | 1.41 s | — | 常驻进程复用、页面缓存预热 | −1.4 s（仅首启慢） |
| 18. PNG | 0.26 s | — | 无 | 0 |
| 应用层整体 | <0.1 s（NPU 路径 PictureCheck 跳过） | — | 守护线程 1 s 粒度足够；logcat 全量打印可降噪 | 可忽略 |

## 四、算到 400 s 的账（1024²，16 步，cfg3，当前 548 s）

需要砍 **148 s**。可叠加的项：

| 动作 | 收益 | 累计 |
| --- | --- | --- |
| 逐元素砍半（5.36→2.7 s/前向，32 次前向） | −85 s | 463 s |
| VAE 压到 55 s（需 armv8.2 重编见效） | −43 s | 420 s |
| TE + 首段 + 加载复用 | −5 s | 415 s |
| LoRA 烘焙（cfg3 基础模型路径无关，0） | 0 | 415 s |

**结论：即使逐元素砍半 + VAE 提速全实现，cfg3 16 步约 415 s，仍差 15 s。** 要真正进 400 s，还必须再压 10% 的矩阵乘或注意力，或者接受「16 步用 cfg1 + 更强 LoRA / 更少的引导补偿」。

另一条更现实的路线：**4 步蒸馏 LoRA 已经 155 s、画质合格、可复现**——如果目标允许用 LoRA，这条早就在预算内了。

## 五、优先级建议

1. **逐元素融合**（唯一能改变 16 步结局的项，但工作量最大，动 `htp-fusion.cpp` / `htp-kparams.cpp`）。
2. **修 hexagon 的 CPY abort**（最容易，4 步 LoRA 直接 −13 s，还能把 `--lora-apply-mode immediately` 打开）。
3. **CPU 后端 armv8.2+fp16+dotprod 重编**（赌一把 VAE，顺带 TE）。
4. 首段装载与文本编码重叠、常驻进程复用（小钱，加起来 ~3 s）。

### 附：CPY abort 的准确位置

`--lora-apply-mode immediately` 崩溃链路已定位：

- sd.cpp 把 LoRA 合并写进**预先分配**的权重张量，图里出现 `CPY` 节点，输出是该权重张量；
- `ggml_backend_sched_backend_from_cur()` 发现张量已有 buffer，不能换后端，于是 `GGML_ABORT`（`ggml/src/ggml-backend.cpp:1369`）；
- 根因是 hexagon 后端的 `supports_op` 走 `htp_kparams_check()`，**没有 CPY 这个算子**，调度器无法把该节点分给 HTP。

两条修法：① 在 hexagon 后端实现 `CPY`（缓冲区本来就是共享内存，`cpy_tensor` 现在是 `return false`）；② 让 sd.cpp 在 HTP 上不走「预分配输出 + CPY」这条路。
