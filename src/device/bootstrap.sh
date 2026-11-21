set -e
BASE="$HOME/.local/at2i"
mkdir -p "$BASE/out" "$BASE/models/checkpoints" "$BASE/models/vae" "$BASE/models/loras" "$BASE/src"
rm -f "$BASE/out/bootstrap.done"
touch "$BASE/out/bootstrap.sh.started"
apt update -y
apt install -y clang cmake ninja git python time unzip
if [ ! -d "$BASE/src/stable-diffusion.cpp" ]; then
  rm -rf "$BASE/src/stable-diffusion.cpp-master"
  unzip -q "$BASE/sd-cpp-src.zip" -d "$BASE/src"
  mv "$BASE/src/stable-diffusion.cpp-master" "$BASE/src/stable-diffusion.cpp"
fi
cd "$BASE/src/stable-diffusion.cpp"
if ! cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release; then
  rm -rf build
  cmake -B build -DCMAKE_BUILD_TYPE=Release
fi
cmake --build build -j"$(nproc)"
ls -1 build/bin
touch "$BASE/out/bootstrap.done"
