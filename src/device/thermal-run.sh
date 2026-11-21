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
LOG="$OUT/thermal.log"
mkdir -p "$OUT"
rm -f "$LOG" "$OUT/thermal.done"
touch "$OUT/thermal-run.sh.started"
i=1
while [ "$i" -le 10 ]; do
  start=$(date +%s%3N)
  "$SD" \
    -m "$MODEL" \
    --taesd "$TAE" \
    --lora-model-dir "$LORAS" \
    -p "a lovely cat<lora:lcm-lora-sdv1-5:1>" \
    --steps 2 \
    --cfg-scale 1 \
    -s "$i" \
    -W 512 \
    -H 512 \
    -o "$OUT/thermal-$i.png" \
    --backend cpu \
    -v >> "$LOG" 2>&1 || true
  end=$(date +%s%3N)
  echo "iteration $i ms $((end - start))" >> "$LOG"
  i=$((i + 1))
done
touch "$OUT/thermal.done"
