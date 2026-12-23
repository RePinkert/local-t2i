# ExecuTorch 广谱 ARM GPU 自动研究协议（autoresearch）

本分支 `autoresearch/executorch-gpu` 参考 `karpathy/autoresearch` 方法论，独立验证 **ExecuTorch** 在广谱 ARM GPU（目标真机：**天玑 9400+ / Immortalis-G925** 与 **骁龙 8+ Gen 1 / Adreno 730**）上运行 **MOSS-Image** 与 **Krea 2**（同架构系列，覆盖 Base / SFT / Turbo / 社区微调版本）的可行性与算子覆盖率。

## 1. 文件分工（严格三件套）

- `research/executorch/models.py`：**只读**。按官方 Hugging Face `config.json` 与源码实现的 7 个架构级代理模块 + 真实宽度单层 `MOSSDiTBlock`（`dim=3072, ffn=8192, heads=24`）。不得修改以作弊。
- `research/executorch/eval_harness.py`：**只读**。固定评估基准：统计 `torch.export` + `to_edge_transform_and_lower` 通过率、Vulkan delegate 覆盖率（`vk_node_ratio`）、重算子 CPU 回退数（`heavy_cpu_fallbacks`）、未委派算子清单、运行期数值误差（`max_mae`）、规划内存与 `.pte` 体积，以及可用时的运行时/Lavapipe Vulkan 执行检验。
- `research/executorch/experiment.py`：**唯一可改文件**。在此实现导出参数、图重写 pass、算子分解、dtype 策略、`VulkanPartitioner` 配置、自定义 lowering 与量化试验。
- `report/autoresearch-results.tsv`：追加式实验账本（Tab 分隔，每轮必记 `commit / score / export_pass / vk_node_ratio / heavy_fb / pte_mb / status / description`）。
- `report/autoresearch-findings.md`：面向真机交接与人类早晨审阅的阶段总结（<= 64 KiB，无勾叉标记与本机绝对路径）。

## 2. 硬约束与目标函数

- **绝对禁止修改 `main` 分支已有代码**，所有代码保持 `scripts/check.py` 与离线 `pytest` 通过（注意：`.py` 文件禁止任何注释与 docstring，文档只放 `report/`）。
- **核心目标**：最大化 `score`（最高 1000），顺序优先级：
  1. `heavy_cpu_fallbacks == 0`（矩阵乘、卷积、SDPA、Softmax、RMSNorm、GroupNorm、LayerNorm 等重算子不得落在 CPU）；
  2. `export_pass == 7/7`；
  3. `vk_node_ratio` 趋近 `1.000`（尽量连逐元素与形状/RoPE/归一化全委派给 Vulkan）；
  4. `max_mae <= 0.01`（FP32）或 `<= 0.05`（FP16）；
  5. 更小的 `pte_mb` 与规划内存，以及对 Adreno 730（驱动易报 fp16 / Shader 限制）和 Immortalis-G925 的兼容性（避免依赖 `float64`、`conv3d` 特殊模式、数据相关控制流）。
- **简化判据**：收益相同或差值在噪声内时，保留更简单、更通用（不针对单一模型硬编码权重名）的改动；否则 `git reset --hard HEAD~1` 回滚。

## 3. 实验循环（Ratchet Loop）

1. 查看 `git status`、`git log -n 5` 与 `report/autoresearch-results.tsv` 末尾记录。
2. 针对 `unique_fallback_ops` 或报错最多的模块提出一个单一可验证假设。
3. 只修改 `research/executorch/experiment.py`，`git commit`。
4. 用 `artifacts/et-venv/bin/python research/executorch/eval_harness.py > artifacts/et_run.log 2>&1` 运行评估。
5. 只提取摘要指标行核对（崩溃则 `tail -n 60 artifacts/et_run.log`）。
6. 将结果追加到 `report/autoresearch-results.tsv`。
7. 若指标提升：`keep`（保留提交并更新 `report/autoresearch-findings.md`）；若持平/变差：`discard`（`git reset --hard HEAD~1` 回滚，但保留账本行）；若崩溃：`crash`（修 bug 或回滚跳过）。

## 4. 五小时额度窗口与过夜策略

- 每次定时唤醒只执行**有限预算（3~5 个实验）**，禁止无限死循环撑爆当前上下文或吃满 5 小时额度。
- 每次结束前：跑 `python scripts/check.py` 与 `python -m pytest -q tests`，提交账本与阶段总结，推送 `autoresearch/executorch-gpu`（绝不推 `main`）。
- 无法在云端验证的项（Adreno 730 与 Immortalis-G925 真实着色器编译、驱动 FP16 行为、实际延迟与峰值 RSS/VmHWM）明确标为「待真机验证」，并尽量产出可下载的 `arm64-v8a` 探针二进制或导出 `.pte` 工件。
