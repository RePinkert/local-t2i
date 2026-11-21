set -e
if [ -d /data/data/com.termux/files/home ]; then
  HOME=/data/data/com.termux/files/home
  export HOME
fi
if [ -d /data/data/com.termux/files/usr/bin ]; then
  PREFIX=/data/data/com.termux/files/usr
  PATH="$PREFIX/bin:$PATH"
  export PREFIX PATH
fi
BASE="${AT2I_BASE:-}"
if [ -z "$BASE" ]; then
  if [ -d /data/data/com.termux/files/home/.local/at2i ]; then
    BASE=/data/data/com.termux/files/home/.local/at2i
  else
    BASE="$HOME/.local/at2i"
  fi
fi
SRC="$BASE/src/stable-diffusion.cpp"
MODEL="$BASE/models/checkpoints/stable-diffusion-v1-5-Q4_0.gguf"
TAE="$BASE/models/vae/diffusion_pytorch_model.safetensors"
mkdir -p "$BASE/out" "$BASE/models/checkpoints" "$BASE/models/vae" "$BASE/models/loras" "$BASE/src"
rm -f "$BASE/out/bootstrap.done" "$BASE/out/vulkan-enabled"
touch "$BASE/out/bootstrap.sh.started"
apt update -y > "$BASE/out/apt.log" 2>&1 || true
apt install -y libc++ clang cmake ninja git python time unzip >> "$BASE/out/apt.log" 2>&1 || true
apt install -y vulkan-headers shaderc spirv-headers spirv-tools vulkan-loader-android >> "$BASE/out/apt.log" 2>&1 || true
if [ ! -d "$SRC" ]; then
  rm -rf "$BASE/src/stable-diffusion.cpp-master"
  unzip -q "$BASE/sd-cpp-src.zip" -d "$BASE/src"
  mv "$BASE/src/stable-diffusion.cpp-master" "$SRC"
fi
cd "$SRC"
configure_vulkan() {
  rm -rf build
  cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_SYSTEM_VERSION=24 -DSD_VULKAN=ON >> "$BASE/out/build.log" 2>&1 || return 1
  return 0
}
configure_cpu() {
  rm -rf build
  cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_SYSTEM_VERSION=24 >> "$BASE/out/build.log" 2>&1 || return 1
  return 0
}
if configure_vulkan; then
  touch "$BASE/out/vulkan-enabled"
else
  configure_cpu
fi
cmake --build build -j"$(nproc)" >> "$BASE/out/build.log" 2>&1
SD="$SRC/build/bin/sd"
if [ ! -x "$SD" ]; then
  SD="$SRC/build/bin/sd-cli"
fi
if [ -f "$MODEL" ] && [ -f "$TAE" ]; then
  if ! "$SD" --backend cpu -m "$MODEL" --taesd "$TAE" --steps 1 --cfg-scale 1 -s 1 -W 256 -H 256 -o "$BASE/out/smoke.png" > "$BASE/out/smoke.log" 2>&1; then
    if [ -f "$BASE/out/vulkan-enabled" ]; then
      rm -f "$BASE/out/vulkan-enabled"
      configure_cpu
      cmake --build build -j"$(nproc)" >> "$BASE/out/build.log" 2>&1
      "$SD" --backend cpu -m "$MODEL" --taesd "$TAE" --steps 1 --cfg-scale 1 -s 1 -W 256 -H 256 -o "$BASE/out/smoke.png" > "$BASE/out/smoke2.log" 2>&1 || true
    fi
  fi
fi
ls -1 build/bin
touch "$BASE/out/bootstrap.done"