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
BASE="$HOME/.local/at2i"
SRC="$BASE/src"
OUT="$BASE/out"
mkdir -p "$BASE" "$SRC" "$OUT" "$BASE/models"

log() {
  printf '%s\n' "$*" >> "$OUT/standalone.log"
  printf '%s\n' "$*"
}

if [ -z "$1" ] || [ -z "$2" ]; then
  log "usage: standalone.sh PAYLOAD_URL WEIGHTS_ENV_URL"
  exit 2
fi
PAYLOAD="$1"
WEIGHTS="$2"

log "step: fetch payload"
PAYLOAD_DEST="$BASE/payload.tar.gz"
case "$PAYLOAD" in
  http://*|https://*)
    curl -fsSL "$PAYLOAD" -o "$PAYLOAD_DEST"
    ;;
  *)
    cp "$PAYLOAD" "$PAYLOAD_DEST"
    ;;
esac
tar xzf "$PAYLOAD_DEST" -C "$BASE"

log "step: fetch weights list"
WEIGHTS_DEST="$BASE/weights.env"
case "$WEIGHTS" in
  http://*|https://*)
    curl -fsSL "$WEIGHTS" -o "$WEIGHTS_DEST"
    ;;
  *)
    cp "$WEIGHTS" "$WEIGHTS_DEST"
    ;;
esac
. "$WEIGHTS_DEST"

log "step: install build dependencies"
apt update -y >> "$OUT/standalone.log" 2>&1 || true
apt install -y clang cmake ninja git python time unzip curl >> "$OUT/standalone.log" 2>&1 || true

log "step: build the runtime"
cd "$SRC"
if [ ! -d stable-diffusion.cpp ]; then
  git clone --depth 1 https://github.com/leejet/stable-diffusion.cpp >> "$OUT/standalone.log" 2>&1
fi
cd stable-diffusion.cpp
git submodule update --init --recursive >> "$OUT/standalone.log" 2>&1 || true
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release >> "$OUT/standalone.log" 2>&1
cmake --build build -j"$(nproc)" >> "$OUT/standalone.log" 2>&1
SD="$SRC/stable-diffusion.cpp/build/bin/sd"
if [ ! -x "$SD" ]; then
  SD="$SRC/stable-diffusion.cpp/build/bin/sd-cli"
fi

log "step: fetch weights"
mkdir -p "$BASE/models/checkpoints" "$BASE/models/vae" "$BASE/models/loras"
fetch_one() {
  name="$1"
  url="$2"
  sha="$3"
  dest="$BASE/models/$name"
  if [ -f "$dest" ] && [ "$(sha256sum "$dest" | cut -d' ' -f1)" = "$sha" ]; then
    log "weight $name already present"
    return 0
  fi
  log "weight $name"
  curl -fsSL --retry 3 -o "$dest.part" "$url" >> "$OUT/standalone.log" 2>&1
  got="$(sha256sum "$dest.part" | cut -d' ' -f1)"
  if [ "$got" != "$sha" ]; then
    log "weight $name sha256 mismatch $got"
    rm -f "$dest.part"
    exit 3
  fi
  mv "$dest.part" "$dest"
}
fetch_one "checkpoints/$MODEL_FILE" "$MODEL_URL" "$MODEL_SHA256"
fetch_one "vae/$VAE_FILE" "$VAE_URL" "$VAE_SHA256"
fetch_one "loras/$LORA_FILE" "$LORA_URL" "$LORA_SHA256"

log "step: cpu baseline"
LORA_TAG=""
if [ -n "$LORA_TAG_TEXT" ]; then
  LORA_TAG="<$LORA_TAG_TEXT>"
fi
START=$(date +%s%3N)
"$PREFIX/bin/time" -v "$SD" \
  -m "$BASE/models/checkpoints/$MODEL_FILE" \
  --taesd "$BASE/models/vae/$VAE_FILE" \
  --lora-model-dir "$BASE/models/loras" \
  -p "a lovely cat$LORA_TAG" \
  --steps 4 \
  --cfg-scale 1 \
  --backend cpu \
  -s 42 \
  -W 512 \
  -H 512 \
  -o "$OUT/standalone-ref.png" \
  -v > "$OUT/standalone-ref.log" 2>&1
END=$(date +%s%3N)

SAMPLING=""
TOTAL=""
PEAK=""
TEMP=""
SAMPLING=$(grep -o 'sampling completed, taking [0-9.]*' "$OUT/standalone-ref.log" | head -1 | awk '{print $4}')
TOTAL=$(grep -o 'generate_image completed in [0-9.]*' "$OUT/standalone-ref.log" | head -1 | awk '{print $5}')
PEAK=$(grep -o 'Maximum resident set size (kbytes): [0-9]*' "$OUT/standalone-ref.log" | head -1 | awk '{print $6}')
TEMP=$(dumpsys battery 2>/dev/null | grep -i temperature | head -1 | tr -dc '0-9')
[ -n "$SAMPLING" ] || SAMPLING=null
[ -n "$TOTAL" ] || TOTAL=null
[ -n "$PEAK" ] || PEAK=null
[ -n "$TEMP" ] || TEMP=null

cat > "$OUT/result.json" <<JSON
{
  "schema": "at2i-standalone/1",
  "model": "$MODEL_FILE",
  "sampling_seconds": $SAMPLING,
  "total_seconds": $TOTAL,
  "peak_rss_kb": $PEAK,
  "wall_ms": $((END - START)),
  "battery_temperature_c": $TEMP,
  "device": "$(getprop ro.product.model)",
  "soc": "$(getprop ro.soc.model)",
  "android": "$(getprop ro.build.version.release)",
  "abi": "$(getprop ro.product.cpu.abi)",
  "threads": "$(nproc)"
}
JSON

log "step: start the lan service"
cd "$BASE"
exec python "$BASE/serve.py" --port "${AT2I_PORT:-8081}" --root "$BASE"
