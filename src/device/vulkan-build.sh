set -e
BASE="$HOME/.local/at2i"
cd "$BASE/src/stable-diffusion.cpp"
apt install -y vulkan-headers shaderc vulkan-loader-android
touch "$BASE/out/vulkan-build.sh.started"
cmake -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_VULKAN=ON
cmake --build build-vk -j"$(nproc)"
ls -1 build-vk/bin
touch "$BASE/out/vulkan-build.done"
