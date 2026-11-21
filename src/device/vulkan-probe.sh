set -e
if [ -d /data/data/com.termux/files/home ]; then
  HOME=/data/data/com.termux/files/home
  export HOME
fi
if [ -d /data/data/com.termux/files/usr/bin ]; then
  PREFIX=/data/data/com.termux/files/usr
  PATH="$PREFIX/bin:$PATH"
  export PATH
fi
BASE="${AT2I_BASE:-}"
if [ -z "$BASE" ]; then
  if [ -d /data/data/com.termux/files/home/.local/at2i ]; then
    BASE=/data/data/com.termux/files/home/.local/at2i
  else
    BASE="$HOME/.local/at2i"
  fi
fi
BIN="$BASE/src/stable-diffusion.cpp/build/bin"
SD="$BIN/sd"
if [ ! -x "$SD" ]; then
  SD="$BIN/sd-cli"
fi
MODEL="$BASE/models/checkpoints/stable-diffusion-v1-5-Q4_0.gguf"
TAE="$BASE/models/vae/diffusion_pytorch_model.safetensors"
LORAS="$BASE/models/loras"
OUT="$BASE/out"
mkdir -p "$OUT"
rm -f "$OUT/vulkan-devices.log" "$OUT/vulkan-ref.png" "$OUT/vulkan-ref.log" "$OUT/vulkan-probe.done"
touch "$OUT/vulkan-probe.sh.started"
"$SD" --list-devices > "$OUT/vulkan-devices.log" 2>&1 || true
run_once() {
  tag="$1"
  shift
  env "$@" "$SD" \
    -m "$MODEL" \
    --taesd "$TAE" \
    --lora-model-dir "$LORAS" \
    -p "a lovely cat<lora:lcm-lora-sdv1-5:1>" \
    --steps 1 \
    --cfg-scale 1 \
    -s 42 \
    -W 256 \
    -H 256 \
    --backend vulkan \
    -o "$OUT/vulkan-$tag.png" \
    -v > "$OUT/vulkan-$tag.log" 2>&1
}

rm -f "$OUT/vulkan-winner.txt"
if run_once plain; then
  echo "plain" > "$OUT/vulkan-winner.txt"
elif run_once nof16 GGML_VK_DISABLE_F16=1; then
  echo "GGML_VK_DISABLE_F16=1" > "$OUT/vulkan-winner.txt"
elif run_once nocomp GGML_VK_DISABLE_F16=1 GGML_VK_DISABLE_COOPMAT=1; then
  echo "GGML_VK_DISABLE_F16=1 GGML_VK_DISABLE_COOPMAT=1" > "$OUT/vulkan-winner.txt"
elif run_once bare GGML_VK_DISABLE_F16=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_ASYNC=1 GGML_VK_DISABLE_GRAPH_OPTIMIZE=1 GGML_VK_DISABLE_MULTI_ADD=1 GGML_VK_DISABLE_FUSION=1 GGML_VK_DISABLE_DESCRIPTOR_REUSE=1; then
  echo "bare" > "$OUT/vulkan-winner.txt"
fi
if [ -f "$OUT/vulkan-winner.txt" ]; then
  echo "vulkan ladder winner: $(cat "$OUT/vulkan-winner.txt")" >> "$OUT/vulkan-ref.log"
fi

if "$SD" \
  -m "$MODEL" \
  --taesd "$TAE" \
  --lora-model-dir "$LORAS" \
  -p "a lovely cat<lora:lcm-lora-sdv1-5:1>" \
  --steps 4 \
  --cfg-scale 1 \
  -s 42 \
  -W 512 \
  -H 512 \
  --backend vulkan \
  -o "$OUT/vulkan-ref.png" \
  -v > "$OUT/vulkan-ref.log" 2>&1; then
  echo "vulkan run finished" >> "$OUT/vulkan-ref.log"
else
  echo "vulkan run failed, retrying with the build default backend" >> "$OUT/vulkan-ref.log"
  "$SD" \
    -m "$MODEL" \
    --taesd "$TAE" \
    --lora-model-dir "$LORAS" \
    -p "a lovely cat<lora:lcm-lora-sdv1-5:1>" \
    --steps 4 \
    --cfg-scale 1 \
    -s 42 \
    -W 512 \
    -H 512 \
    -o "$OUT/vulkan-ref.png" \
    -v > "$OUT/vulkan-default.log" 2>&1 || true
fi
touch "$OUT/vulkan-probe.done"
