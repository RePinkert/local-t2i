# android-t2i 项目约定

根级约定见 `../AGENTS.md`。本文件只写可迁移的工程红线与契约；实验过程与机型实测结论进 `report/spike.md`。

## 设备侧红线

- 不 root、不解锁 bootloader、不刷机、不装系统服务、不做开机自启。源码中禁止出现 `su`、`adb root`、`magisk`、`fastboot flash`、`BOOT_COMPLETED`、`pm enable`、`termux-boot`。
- `termux-wake-lock` 只允许在 serving 态调用，且必须与 `termux-wake-unlock` 成对出现；停止路径必须收尾。
- 设备端不探测 USB 状态。设置期隔离靠拓扑保证：setup 只绑回环，宿主经 `adb forward` 访问，且宿主侧拒绝含冒号的无线 serial（除非显式开逃生阀）。

## 开发期禁止 CPU

- 任何一次生成都不许落在 CPU 上：后端选 CPU/混合直接拒绝（400），GPU/NPU 失败也不许回退 CPU，回退分支被 `CPU_ALLOWED = false` 关死。
- 失败要显式：GPU/NPU 路径失败宁可直接报错，也不静默降级；一次误回退就能吃掉整个迭代窗口。

## 采集与验收契约

- 每条设备事实必须带采集域标记 `ctx`（`shell` 或 `app`），二者不可混用，由 doctor schema 校验。
- 峰值内存取 `time -v` 的 Maximum RSS 或 `/proc/<pid>/status` 的 `VmHWM`，不用 `dumpsys meminfo` 瞬时快照；温度从宿主侧 `dumpsys battery` 读取。
- 验收结论只认进程表、端口、HTTP 响应与像素统计，截图不算证据。
- 像素判据：同 seed 同 prompt 容差为 MAE ≤ 2/255 或 PSNR ≥ 35 dB；换 prompt 的两张图必须明显不同；全黑/全灰/单色一律判失败。

## 权重与产物

- 权重只经 `models\models.manifest.json` 引用，源码中不写死权重文件名或下载 URL；手动导入与远端下载走同一条 SHA-256 校验路径。
- 每个下载条目必须绑定独立目标文件名，不得随当前选中模型变动。
- `models/` 下的权重文件、`tools/`、`artifacts/` 一律不进版本库。
- 临时与运行产物一律落项目目录 `artifacts/`（设备侧落 `$HOME/.local/at2i`），不依赖系统 `%TEMP%`。

## 工具链与构建

- 宿主侧 adb 统一经 `scripts\adb.ps1` / `at2i\adb.py` 调用项目内 `tools\platform-tools\adb.exe`，所有 adb 调用须带超时；adb 密钥固定在 `artifacts\adbhome\.android\adbkey` 并通过 `ADB_VENDOR_KEYS` 供给。
- APK 构建使用 `tools\apk`（JDK 17 + Android build-tools + platform），不引入 Gradle；`javac` 使用 `-encoding UTF-8` 且避免依赖 `LambdaMetafactory`。
- APK 签名密钥固定在 `artifacts\keystore\debug.keystore`；重新打包前须先清理旧 SO 条目并校验字节数。
- 设备脚本开头自行探测运行目录，不假设宿主注入的 `HOME`/`PREFIX` 有效；二进制推送经 `adb push` 到 `/data/local/tmp` 再拷贝，避免走 `adb shell` stdin。
- 模型加载参数一律带 `--mmap`（由单元测试守着）。

## 校验与提交

- 静态检查：`python scripts/check.py`；单元测试：`python -m pytest -q tests`（全离线）；`hooks/pre-commit` 两条都跑。
- 克隆后执行一次 `git config core.hooksPath hooks`，否则这道门不生效。在 Windows 上它会走 git-bash，命令是 `python`，与 PowerShell 里跑同一套用例结果一致。
- 提交信息遵循根级 `../AGENTS.md`（Conventional Commits v1.0.0）。

## 交接与验证

- `handover.md`（≤2 KB，覆盖写，不追加）字段：updated/owner/status/next/traps/decisions/verify；进仓库先读 README.md、AGENTS.md、handover.md；不写绝对路径与单机私有事实。
- 有用户可见面的仓库把验证技能放 `.agents/skills/verify-<app>/`（SKILL.md 含 Launch/Doctor/Drive/Evidence/Cleanup/Helpers，features/ 是功能地图），由它驱动真实应用取证；字段与体积由 scripts/check.py 把关。
