# android-t2i 3.0.0

`com.at2i.node` · versionCode 16 · versionName 3.0.0 · minSdk 26 · targetSdk 35

第三个大版本把整条生成链路从 GPU 分片彻底搬到 Hexagon NPU：文本编码、DiT 采样与 VAE 解码全部在 HTP v79 上完成，Adreno GPU 不再参与推理。免 Root、不刷机、不装系统服务。## 本版重点

### 全链路 NPU
- `diffusion=HTP0,te=HTP0`：DiT 与文本编码同在 NPU，长 prompt 文本编码由 72.4 s 降到 14.7 s。
- **QNN 切片 VAE**：VAE 解码改为独立 QNN context binary 的 256² FP16 分块，1024² 由 87 s 降到 1.9 s，PSNR 75.73 dB（近乎逐像素无损）。

### 最高档（FHD 1216×1664）现在可用
FHD 曾因两处上限被静默挤回 CPU（单步 308 s）。均已修复并实机验证：
- `GGML_HEXAGON_MBUF=1G,1G`：默认 512 MiB 动态计算缓冲区装不下 FHD 下 518 MiB 的 `ffn_up_gate` 激活，放宽后 42 层全部留在 NPU。
- `SD_RAM_HEADROOM_MB=640`：宿主内存预留从硬编码 1 GiB 改为可配置，LoRA 运行期合并不再差 7 MiB 而失败。
- 实测 **FHD + 4 步 LoRA 端到端 149.4 s**（`lora_dropped=false`，`peak_rss_mb=2794`），产物与裸 `sd-cli` 逐像素一致。

### 风格模型（LoRA）
- 系统文件选择器原生导入，导入即校验并自动启用。
- 每个 LoRA 独立强度，重启与覆盖安装都保留。
- 触发词（Trigger Word）持久化，生成时隐式注入正向 prompt，不改写用户输入。
- 再次点击已启用的 LoRA 可改触发词、临时停用或移除；停用不删文件也不丢设置。

### 自定义底座模型
- 支持导入其它 MOSS-Image 底座 `.gguf`，导入时校验 GGUF 架构与 DiT 维度。
- 非 W8A16 量化会弹出兼容性提示，用户可取消或坚持使用。

### 界面
- 删除面向研发的措辞与不可达指标；高级选项与局域网节点收进折叠区。
- 性能页提供「普通视图 / 开发者视图」双模式：普通视图只显示状态、功耗、温度、内存压力与 CPU；开发者视图保留 NPU / 内存 / CPU 细节诊断。未参与推理的 GPU 卡片已移除。

### 稳定性
- `CPU_ALLOWED = false`：任何失败直接报错，绝不回退 CPU。
- diffusion 阶段 CPU 回退看门狗：子进程持续占满多核即中止，避免白烧十几分钟。
- 内存保护底线由 1000 MB 调到 512 MB 并加二次确认，避免 FHD + LoRA 加载毛刺被误杀。
- 4 步蒸馏 LoRA 与采样配置强绑定，LoRA 失败时不再静默降级出废图，直接返回可读错误。

## 已移除
- `2K 超清` 档位：必然撞爆 DSP 可寻址窗口。
- Vulkan / OpenCL 推理路径与相关内核选项。

## 已知限制
- 免 Root 下无法读取 NPU 硬件占用率（`devfreq` 被 SELinux 拒绝），面板以整机功耗作为活跃度代理。
- GPU 的 KGSL 计数器同样不可读，且 GPU 不参与推理，故不再展示。
- 文本编码与 DiT 交替阶段会重复读权重，故仍需分阶段加载。

## 校验

```powershell
python scripts\check.py
python -m pytest -q tests
```

`250 passed, 23 skipped`。

SHA-256 见同目录 `SHA256SUMS.txt`。安装：

```powershell
powershell -File scripts\install-apk.ps1 -Apk artifacts\release\at2i-3.0.0.apk
```
