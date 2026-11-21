set -e
BASE="$HOME/.local/at2i"
mkdir -p "$BASE/out" "$BASE/models/checkpoints" "$BASE/models/vae" "$BASE/models/loras" "$BASE/src"
rm -f "$BASE/out/bootstrap.done" "$BASE/out/vulkan-enabled"
touch "$BASE/out/bootstrap.sh.started"
apt update -y > "$BASE/out/apt.log" 2>&1 || true
apt install -y clang cmake ninja git python time unzip >> "$BASE/out/apt.log" 2>&1 || true
apt install -y vulkan-headers shaderc vulkan-loader-android >> "$BASE/out/apt.log" 2>&1 || true
if [ ! -d "$BASE/src/stable-diffusion.cpp" ]; then
  rm -rf "$BASE/src/stable-diffusion.cpp-master"
  unzip -q "$BASE/sd-cpp-src.zip" -d "$BASE/src"
  mv "$BASE/src/stable-diffusion.cpp-master" "$BASE/src/stable-diffusion.cpp"
fi
cd "$BASE/src/stable-diffusion.cpp"
if cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_VULKAN=ON >> "$BASE/out/build.log" 2>&1; then
  touch "$BASE/out/vulkan-enabled"
else
  rm -rf build
  if ! cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release >> "$BASE/out/build.log" 2>&1; then
    rm -rf build
    cmake -B build -DCMAKE_BUILD_TYPE=Release >> "$BASE/out/build.log" 2>&1
  fi
fi
cmake --build build -j"$(nproc)" >> "$BASE/out/build.log" 2>&1
ls -1 build/bin
touch "$BASE/out/bootstrap.done"