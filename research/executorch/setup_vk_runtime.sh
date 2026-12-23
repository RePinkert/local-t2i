set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ET_REF="${AT2I_ET_RUNTIME_REF:-v1.7.0}"
SDK_VER="${AT2I_VULKAN_SDK_VER:-1.4.341.1}"
JOBS="${AT2I_BUILD_JOBS:-$(nproc)}"
ART="$ROOT/artifacts"
ET_SRC="$ART/executorch"
ET_BUILD="$ART/et-vk-build-${ET_REF}"
ET_INSTALL="$ART/et-vk-install-${ET_REF}"
RUNNER_BUILD="$ART/et-vk-runner-build-${ET_REF}"
SDK_DIR="$ART/vulkan-sdk"
SDK_GLSLC="$SDK_DIR/${SDK_VER}/x86_64/bin/glslc"

mkdir -p "$ART"

APT_PKGS=""
for pkg in cmake ninja-build libvulkan1 libvulkan-dev vulkan-tools glslang-tools spirv-tools curl xz-utils; do
  if ! dpkg -s "$pkg" >/dev/null 2>&1; then
    APT_PKGS="$APT_PKGS $pkg"
  fi
done
if [ "${AT2I_INSTALL_LAVAPIPE:-auto}" = "1" ] || { [ "${AT2I_INSTALL_LAVAPIPE:-auto}" = "auto" ] && ! dpkg -s mesa-vulkan-drivers >/dev/null 2>&1; }; then
  APT_PKGS="$APT_PKGS mesa-vulkan-drivers"
fi
if [ -n "$APT_PKGS" ]; then
  SUDO=""
  if [ "$(id -u)" != "0" ] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  fi
  $SUDO apt-get update -qq
  $SUDO apt-get install -y --no-install-recommends $APT_PKGS
fi

check_glslc_idp() {
  local bin="$1"
  if [ ! -x "$bin" ]; then
    return 1
  fi
  printf '#version 450\n#extension GL_EXT_integer_dot_product : require\nlayout(local_size_x = 1) in;\nvoid main() {}\n' | "$bin" -fshader-stage=comp -o /tmp/at2i_idp_check.spv - >/dev/null 2>&1
  local rc=$?
  rm -f /tmp/at2i_idp_check.spv
  return $rc
}

GLSLC_BIN=""
if command -v glslc >/dev/null 2>&1 && check_glslc_idp "$(command -v glslc)"; then
  GLSLC_BIN="$(command -v glslc)"
elif check_glslc_idp "$SDK_GLSLC"; then
  GLSLC_BIN="$SDK_GLSLC"
else
  mkdir -p "$SDK_DIR"
  TMP_TAR="$SDK_DIR/vulkansdk-${SDK_VER}.tar.xz"
  curl -sfL -o "$TMP_TAR" "https://sdk.lunarg.com/sdk/download/${SDK_VER}/linux/vulkansdk-linux-x86_64-${SDK_VER}.tar.xz"
  tar -xf "$TMP_TAR" -C "$SDK_DIR" "${SDK_VER}/x86_64/bin/glslc" "${SDK_VER}/x86_64/lib"
  rm -f "$TMP_TAR"
  GLSLC_BIN="$SDK_GLSLC"
fi

if ! check_glslc_idp "$GLSLC_BIN"; then
  echo "ERROR: glslc at $GLSLC_BIN lacks GL_EXT_integer_dot_product" >&2
  exit 1
fi
export PATH="$(dirname "$GLSLC_BIN"):$PATH"
if [ "$GLSLC_BIN" = "$SDK_GLSLC" ]; then
  export VULKAN_SDK="$SDK_DIR/${SDK_VER}/x86_64"
fi

PY_BIN="${AT2I_PYTHON_BIN:-}"
if [ -z "$PY_BIN" ]; then
  if [ -x "$ART/et-venv/bin/python" ]; then
    PY_BIN="$ART/et-venv/bin/python"
  else
    PY_BIN="$(command -v python3)"
  fi
fi
if ! "$PY_BIN" -c "import yaml" >/dev/null 2>&1; then
  "$PY_BIN" -m pip install -q pyyaml
fi

if [ ! -d "$ET_SRC/.git" ]; then
  git clone --depth 1 --branch "$ET_REF" https://github.com/pytorch/executorch.git "$ET_SRC"
fi
git -C "$ET_SRC" submodule update --init --depth 1 \
  backends/vulkan/third-party/Vulkan-Headers \
  backends/vulkan/third-party/VulkanMemoryAllocator \
  backends/vulkan/third-party/volk \
  backends/xnnpack/third-party/FP16 \
  backends/xnnpack/third-party/FXdiv \
  backends/xnnpack/third-party/cpuinfo \
  backends/xnnpack/third-party/pthreadpool \
  third-party/flatbuffers \
  third-party/flatcc \
  third-party/gflags \
  third-party/json \
  third-party/prelude

ET_SWIFTSHADER_ENV=""
if [ "${AT2I_SWIFTSHADER_COMPAT:-0}" = "1" ]; then
  ET_SWIFTSHADER_ENV="ETVK_USING_SWIFTSHADER=1"
fi

env $ET_SWIFTSHADER_ENV cmake -G Ninja -S "$ET_SRC" -B "$ET_BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$ET_INSTALL" \
  -DPYTHON_EXECUTABLE="$PY_BIN" \
  -DGLSLC_PATH="$GLSLC_BIN" \
  -DEXECUTORCH_BUILD_VULKAN=ON \
  -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=ON \
  -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
  -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
  -DEXECUTORCH_BUILD_EXTENSION_FLAT_TENSOR=ON \
  -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
  -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
  -DEXECUTORCH_BUILD_EXTENSION_EVALUE_UTIL=ON \
  -DEXECUTORCH_BUILD_EXTENSION_RUNNER_UTIL=ON \
  -DEXECUTORCH_BUILD_XNNPACK=OFF \
  -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=OFF \
  -DEXECUTORCH_BUILD_KERNELS_QUANTIZED=OFF \
  -DEXECUTORCH_BUILD_KERNELS_LLM=OFF \
  -DEXECUTORCH_ENABLE_LOGGING=ON \
  -DEXECUTORCH_VULKAN_SHADER_COMPILE_NTHREADS="$JOBS"

cmake --build "$ET_BUILD" -j "$JOBS"
cmake --install "$ET_BUILD"

cmake -G Ninja -S "$ROOT/research/executorch/vk_runtime" -B "$RUNNER_BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$ET_INSTALL" \
  -DEXECUTORCH_ROOT="$ET_SRC"

cmake --build "$RUNNER_BUILD" -j "$JOBS"

OUT_BIN_DIR="$ART/et-vk-runtime-${ET_REF}/bin"
mkdir -p "$OUT_BIN_DIR"
cp "$RUNNER_BUILD/vk_probe_runner" "$OUT_BIN_DIR/vk_probe_runner"
cp -a "$ET_INSTALL"/lib/libexecutorch_vulkan_shared_runtime.so* "$OUT_BIN_DIR/" 2>/dev/null || true
if [ -x "$ET_BUILD/executor_runner" ]; then
  cp "$ET_BUILD/executor_runner" "$OUT_BIN_DIR/executor_runner"
fi

echo "VK_RUNTIME_READY: $OUT_BIN_DIR/vk_probe_runner"
echo "GLSLC_USED: $GLSLC_BIN"
vulkaninfo --summary 2>&1 | grep -E 'deviceName|driverName|apiVersion|deviceType' | head -n 16 || true
