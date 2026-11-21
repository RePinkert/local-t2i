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
rm -f "$OUT/device-ref.png" "$OUT/device-ref.log" "$OUT/cpu-baseline.done"
touch "$OUT/cpu-baseline.sh.started"
RUNNER="$SD"
if [ -x "$PREFIX/bin/time" ]; then
  RUNNER="$PREFIX/bin/time -v $SD"
fi
$RUNNER \
  -m "$MODEL" \
  --taesd "$TAE" \
  --lora-model-dir "$LORAS" \
  -p "a lovely cat<lora:lcm-lora-sdv1-5:1>" \
  --steps 4 \
  --cfg-scale 1 \
  --backend cpu \
  -s 42 \
  -W 512 \
  -H 512 \
  -o "$OUT/device-ref.png" \
  -v > "$OUT/device-ref.log" 2>&1
touch "$OUT/cpu-baseline.done"
