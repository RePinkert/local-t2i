set -e
BASE="$HOME/.local/at2i"
mkdir -p "$BASE/out"
mkdir -p "$BASE/models/checkpoints"
mkdir -p "$BASE/models/vae"
mkdir -p "$BASE/models/loras"
rm -f "$BASE/out/bootstrap.done"
apt update -y
apt install -y clang cmake ninja git python time
cd "$BASE"
if [ ! -d stable-diffusion.cpp ]; then
  git clone --depth 1 https://github.com/leejet/stable-diffusion.cpp
fi
cd stable-diffusion.cpp
git submodule update --init --recursive
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ls -1 build/bin
touch "$BASE/out/bootstrap.done"
