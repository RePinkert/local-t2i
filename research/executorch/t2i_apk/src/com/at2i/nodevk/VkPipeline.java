package com.at2i.nodevk;

import android.graphics.Bitmap;
import android.os.Build;

import org.pytorch.executorch.DType;
import org.pytorch.executorch.EValue;
import org.pytorch.executorch.Module;
import org.pytorch.executorch.Tensor;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

public final class VkPipeline {

    public static final boolean CPU_ALLOWED = false;

    public interface Listener {
        void onProgress(String phase, int percent, String detail);
        void onLog(String line);
    }

    public static final class Request {
        public String prompt = "";
        public String negativePrompt = "";
        public int steps = 0;
        public float cfg = 0.0f;
        public long seed = 42L;
        public boolean keepDitResident = true;
    }

    public static final class Result {
        public byte[] png;
        public int width;
        public int height;
        public long elapsedMs;
        public long teMs;
        public long ditMs;
        public long vaeMs;
        public long vmHwmKb;
        public long memAvailAfterKb;
        public boolean pixelHealthy;
        public String backend = "vulkan";
        public String logs = "";
    }

    private static final class BoolTensor extends Tensor {
        private final ByteBuffer data;

        BoolTensor(ByteBuffer data, long[] shape, int[] dimOrder) {
            super(shape, dimOrder);
            this.data = data;
        }

        @Override
        public DType dtype() {
            return DType.BOOL;
        }

        @Override
        public java.nio.Buffer getRawDataBuffer() {
            return data;
        }
    }

    private final ModelPack pack;
    private ByteLevelBpe cachedTokenizer;
    private File cachedTokenizerFile;
    private long cachedTokenizerLen = -1L;

    public VkPipeline(ModelPack pack) {
        this.pack = pack;
    }

    public synchronized void releaseTokenizer() {
        cachedTokenizer = null;
        cachedTokenizerFile = null;
        cachedTokenizerLen = -1L;
    }

    private synchronized ByteLevelBpe getTokenizer(File tokFile) throws IOException {
        if (cachedTokenizer != null && tokFile.equals(cachedTokenizerFile) && tokFile.length() == cachedTokenizerLen) {
            return cachedTokenizer;
        }
        cachedTokenizer = ByteLevelBpe.load(tokFile);
        cachedTokenizerFile = tokFile;
        cachedTokenizerLen = tokFile.length();
        return cachedTokenizer;
    }

    public Result generate(Request req, AtomicBoolean cancel, Listener listener) throws Exception {
        if (CPU_ALLOWED) {
            throw new IllegalStateException("CPU fallback must remain disabled");
        }
        ModelPack.Manifest m = pack.loadManifest();
        if (m == null) {
            throw new IOException("vk_manifest.json not found in " + pack.rootDir().getAbsolutePath());
        }
        List<String> missing = pack.missingFiles(m);
        if (!missing.isEmpty()) {
            throw new IOException("Missing model pack files: " + missing.get(0));
        }

        long tStart = System.nanoTime();
        StringBuilder logBuf = new StringBuilder();
        emitLog(logBuf, listener, "ctx=app soc=" + (Build.VERSION.SDK_INT >= 31 ? Build.SOC_MODEL : Build.HARDWARE)
                + " model=" + Build.MODEL + " pack=" + m.id + " size=" + m.width + "x" + m.height + " quant=" + m.quant);

        int steps = req.steps > 0 ? req.steps : m.defaultSteps;
        float cfg = req.cfg > 0.0f ? req.cfg : m.defaultCfg;
        boolean doCfg = Math.abs(cfg - 1.0f) > 1e-4f;
        int hLat = m.height / 16;
        int wLat = m.width / 16;
        int hw = hLat * wLat;
        int textLen = m.textLen;
        int totalSeq = hw + textLen;
        int headDim = m.headDim;

        checkCancel(cancel);
        emit(listener, "tokenize", 2, "正在加载分词器");
        ByteLevelBpe bpe = getTokenizer(pack.fileFor(m.tokenizer));
        int[] posIds = bpe.encode(ByteLevelBpe.formatMossPrompt(req.prompt));
        int[] negIds = doCfg ? bpe.encode(ByteLevelBpe.formatMossPrompt(req.negativePrompt)) : null;
        int posValid = Math.min(posIds.length, textLen);
        int negValid = doCfg ? Math.min(negIds.length, textLen) : 0;
        emitLog(logBuf, listener, "tokens pos=" + posIds.length + " (used " + posValid + ")"
                + (doCfg ? (" neg=" + negIds.length + " (used " + negValid + ")") : ""));

        long te0 = System.nanoTime();
        emit(listener, "text_encoder", 6, "正在编码提示词 (Vulkan)");
        File embedFile = pack.fileFor(m.teEmbed);
        float[] posEmb = HadConvRot.lookupEmbedRows(embedFile, posIds, textLen, m.teHidden, m.teConvrotGs);
        float[] negEmb = doCfg ? HadConvRot.lookupEmbedRows(embedFile, negIds, textLen, m.teHidden, m.teConvrotGs) : null;

        int teCount = m.teChunks.size();
        for (int i = 0; i < teCount; i++) {
            checkCancel(cancel);
            ModelPack.FileEntry entry = m.teChunks.get(i);
            int pct = 8 + (int) ((i * 18.0) / Math.max(1, teCount));
            emit(listener, "text_encoder", pct, "TE 分片 " + (i + 1) + "/" + teCount + " (" + entry.file + ")");
            Module mod = Module.load(pack.fileFor(entry).getAbsolutePath(), Module.LOAD_MODE_MMAP);
            try {
                posEmb = runSingleTensor(mod, posEmb, new long[]{1, textLen, m.teHidden});
                if (doCfg) {
                    negEmb = runSingleTensor(mod, negEmb, new long[]{1, textLen, m.teHidden});
                }
                appendModuleLogs(logBuf, entry.name, mod);
            } finally {
                safeDestroy(mod);
            }
        }
        long teMs = Math.round((System.nanoTime() - te0) / 1e6);
        emitLog(logBuf, listener, "TE done in " + teMs + " ms, memAvailKb=" + readProcKb("/proc/meminfo", "MemAvailable:"));

        long dit0 = System.nanoTime();
        MossScheduler.Schedule sched = MossScheduler.build(steps, m.numTrainTimesteps, m.shift, m.trainingShift);
        int numSteps = sched.timesteps.length;
        int latSize = m.latentChannels * hw;
        float[] latents = MossScheduler.initialNoise(latSize, req.seed);
        float[] fullRope = MossScheduler.buildMossRope(hLat, wLat, textLen, headDim, 10000.0);
        float[] txtRope = MossScheduler.sliceTextRope(fullRope, hw, textLen, headDim);
        byte[] posMask = MossScheduler.buildAttnMask(hw, textLen, posValid);
        byte[] posTxtMask = MossScheduler.buildAttnMask(0, textLen, posValid);
        byte[] negMask = doCfg ? MossScheduler.buildAttnMask(hw, textLen, negValid) : null;
        byte[] negTxtMask = doCfg ? MossScheduler.buildAttnMask(0, textLen, negValid) : null;

        long availKbBeforeDit = readProcKb("/proc/meminfo", "MemAvailable:");
        long ditTotalBytes = pack.fileFor(m.ditStem).length() + pack.fileFor(m.ditHead).length();
        for (ModelPack.FileEntry c : m.ditChunks) {
            ditTotalBytes += pack.fileFor(c).length();
        }
        boolean keepResident = req.keepDitResident && (availKbBeforeDit <= 0 || availKbBeforeDit * 1024L > ditTotalBytes + 1400L * 1024L * 1024L);
        emitLog(logBuf, listener, "DiT mode=" + (keepResident ? "resident" : "stream")
                + " ditBytes=" + ditTotalBytes + " memAvailKb=" + availKbBeforeDit + " steps=" + numSteps);

        Module stemMod = null;
        Module headMod = null;
        List<Module> chunkMods = new ArrayList<>();
        try {
            if (keepResident) {
                emit(listener, "dit_load", 28, "正在加载 DiT 分片 (Vulkan mmap)");
                stemMod = Module.load(pack.fileFor(m.ditStem).getAbsolutePath(), Module.LOAD_MODE_MMAP);
                for (int i = 0; i < m.ditChunks.size(); i++) {
                    checkCancel(cancel);
                    chunkMods.add(Module.load(pack.fileFor(m.ditChunks.get(i)).getAbsolutePath(), Module.LOAD_MODE_MMAP));
                }
                headMod = Module.load(pack.fileFor(m.ditHead).getAbsolutePath(), Module.LOAD_MODE_MMAP);
            }

            for (int si = 0; si < numSteps; si++) {
                checkCancel(cancel);
                long step0 = System.nanoTime();
                int pct = 30 + (int) ((si * 58.0) / Math.max(1, numSteps));
                emit(listener, "denoise", pct, "去噪步 " + (si + 1) + "/" + numSteps);
                float tVal = sched.timesteps[si];
                float[] predC = runDitOnce(m, stemMod, chunkMods, headMod, keepResident,
                        latents, hLat, wLat, tVal, posEmb, fullRope, txtRope, posMask, posTxtMask, false, cancel, logBuf, si == 0);
                float[] pred;
                if (doCfg) {
                    float[] predU = runDitOnce(m, stemMod, chunkMods, headMod, keepResident,
                            latents, hLat, wLat, tVal, negEmb, fullRope, txtRope, negMask, negTxtMask, true, cancel, logBuf, si == 0);
                    pred = new float[latSize];
                    for (int k = 0; k < latSize; k++) {
                        pred[k] = predU[k] + cfg * (predC[k] - predU[k]);
                    }
                } else {
                    pred = predC;
                }
                float dt = sched.sigmas[si + 1] - sched.sigmas[si];
                for (int k = 0; k < latSize; k++) {
                    latents[k] += dt * pred[k];
                }
                long stepMs = Math.round((System.nanoTime() - step0) / 1e6);
                emitLog(logBuf, listener, "step " + (si + 1) + "/" + numSteps + " t=" + tVal + " " + stepMs + "ms");
            }
        } finally {
            safeDestroy(stemMod);
            safeDestroy(headMod);
            for (Module cm : chunkMods) {
                safeDestroy(cm);
            }
            chunkMods.clear();
        }
        long ditMs = Math.round((System.nanoTime() - dit0) / 1e6);

        long vae0 = System.nanoTime();
        checkCancel(cancel);
        emit(listener, "vae", 90, "正在解码图像 (Flux.2 VAE)");
        float[][] bn = ModelPack.loadVaeBn(pack.fileFor(m.vaeBn));
        float[] zUnp = Flux2VaeTile.denormAndUnpatchify(latents, hLat, wLat, bn[0], bn[1], m.vaeBnEps);
        int hUnp = hLat * 2;
        int wUnp = wLat * 2;
        int[] ys = Flux2VaeTile.computeStarts(hUnp, m.vaeTileUnp, m.vaeStrideUnp);
        int[] xs = Flux2VaeTile.computeStarts(wUnp, m.vaeTileUnp, m.vaeStrideUnp);
        float[] rgbAcc = new float[3 * m.height * m.width];
        float[] wAcc = new float[m.height * m.width];

        Module vaeMod = Module.load(pack.fileFor(m.vaeTile).getAbsolutePath(), Module.LOAD_MODE_MMAP);
        try {
            int doneTiles = 0;
            int totalTiles = ys.length * xs.length;
            for (int yi = 0; yi < ys.length; yi++) {
                for (int xi = 0; xi < xs.length; xi++) {
                    checkCancel(cancel);
                    int y0 = ys[yi];
                    int x0 = xs[xi];
                    float[] tileIn = Flux2VaeTile.extractTile(zUnp, hUnp, wUnp, y0, x0, m.vaeTileUnp);
                    EValue[] out = vaeMod.forward(EValue.from(makeFloatTensor(tileIn, new long[]{1, 32, m.vaeTileUnp, m.vaeTileUnp})));
                    float[] tileRgb = tensorToFloatArray(out[0].toTensor());
                    float[] wt = Flux2VaeTile.buildFeatherWeights(
                            m.vaeTilePx, m.vaeOverlapPx, yi > 0, yi < ys.length - 1, xi > 0, xi < xs.length - 1);
                    Flux2VaeTile.accumulateTile(rgbAcc, wAcc, m.height, m.width, tileRgb, m.vaeTilePx, y0 * 8, x0 * 8, wt);
                    doneTiles++;
                    emit(listener, "vae", 90 + (int) ((doneTiles * 8.0) / Math.max(1, totalTiles)),
                            "VAE 分块 " + doneTiles + "/" + totalTiles);
                }
            }
            appendModuleLogs(logBuf, m.vaeTile.name, vaeMod);
        } finally {
            safeDestroy(vaeMod);
        }

        int[] argb = Flux2VaeTile.finalizeArgb(rgbAcc, wAcc, m.height, m.width);
        boolean healthy = Flux2VaeTile.checkPixelHealth(argb);
        Bitmap bmp = Bitmap.createBitmap(argb, m.width, m.height, Bitmap.Config.ARGB_8888);
        ByteArrayOutputStream pngOut = new ByteArrayOutputStream();
        bmp.compress(Bitmap.CompressFormat.PNG, 100, pngOut);
        bmp.recycle();

        long vaeMs = Math.round((System.nanoTime() - vae0) / 1e6);
        long totalMs = Math.round((System.nanoTime() - tStart) / 1e6);
        long hwmKb = readProcKb("/proc/self/status", "VmHWM:");
        long availAfterKb = readProcKb("/proc/meminfo", "MemAvailable:");
        emitLog(logBuf, listener, "DONE total=" + totalMs + "ms te=" + teMs + "ms dit=" + ditMs + "ms vae=" + vaeMs
                + "ms vmHwmKb=" + hwmKb + " healthy=" + healthy);
        emit(listener, "done", 100, healthy ? "完成" : "完成（像素异常警告）");

        Result res = new Result();
        res.png = pngOut.toByteArray();
        res.width = m.width;
        res.height = m.height;
        res.elapsedMs = totalMs;
        res.teMs = teMs;
        res.ditMs = ditMs;
        res.vaeMs = vaeMs;
        res.vmHwmKb = hwmKb;
        res.memAvailAfterKb = availAfterKb;
        res.pixelHealthy = healthy;
        res.logs = logBuf.toString();
        return res;
    }

    private float[] runDitOnce(
            ModelPack.Manifest m,
            Module resStem,
            List<Module> resChunks,
            Module resHead,
            boolean keepResident,
            float[] latents,
            int hLat,
            int wLat,
            float tVal,
            float[] textEmb,
            float[] fullRope,
            float[] txtRope,
            byte[] mask,
            byte[] txtMask,
            boolean isUncond,
            AtomicBoolean cancel,
            StringBuilder logBuf,
            boolean captureLogs) throws Exception {
        int hw = hLat * wLat;
        int totalSeq = hw + m.textLen;
        float[] x;
        float[] modArr;
        float[] hmodArr;

        Module stem = keepResident ? resStem : Module.load(pack.fileFor(m.ditStem).getAbsolutePath(), Module.LOAD_MODE_MMAP);
        try {
            EValue[] sOut = stem.forward(
                    EValue.from(makeFloatTensor(latents, new long[]{1, m.latentChannels, hLat, wLat})),
                    EValue.from(makeFloatTensor(new float[]{tVal}, new long[]{1})),
                    EValue.from(makeFloatTensor(textEmb, new long[]{1, m.textLen, m.teHidden})),
                    EValue.from(makeFloatTensor(txtRope, new long[]{1, m.textLen, m.headDim})),
                    EValue.from(makeBoolTensor(txtMask, new long[]{1, 1, 1, m.textLen})));
            x = tensorToFloatArray(sOut[0].toTensor());
            modArr = tensorToFloatArray(sOut[1].toTensor());
            hmodArr = tensorToFloatArray(sOut[2].toTensor());
            if (captureLogs) {
                appendModuleLogs(logBuf, m.ditStem.name, stem);
            }
        } finally {
            if (!keepResident) {
                safeDestroy(stem);
            }
        }

        Tensor ropeTensor = makeFloatTensor(fullRope, new long[]{1, totalSeq, m.headDim});
        Tensor modTensor = makeFloatTensor(modArr, new long[]{1, 6, m.dim});
        Tensor maskTensor = makeBoolTensor(mask, new long[]{1, 1, 1, totalSeq});
        for (int i = 0; i < m.ditChunks.size(); i++) {
            checkCancel(cancel);
            ModelPack.FileEntry entry = m.ditChunks.get(i);
            if (isUncond && entry.skipOnUncond) {
                continue;
            }
            Module cm = keepResident ? resChunks.get(i) : Module.load(pack.fileFor(entry).getAbsolutePath(), Module.LOAD_MODE_MMAP);
            try {
                EValue[] out = cm.forward(
                        EValue.from(makeFloatTensor(x, new long[]{1, totalSeq, m.dim})),
                        EValue.from(ropeTensor),
                        EValue.from(modTensor),
                        EValue.from(maskTensor));
                x = tensorToFloatArray(out[0].toTensor());
                if (captureLogs && i == 0 && !isUncond) {
                    appendModuleLogs(logBuf, entry.name, cm);
                }
            } finally {
                if (!keepResident) {
                    safeDestroy(cm);
                }
            }
        }

        float[] videoTok = new float[hw * m.dim];
        System.arraycopy(x, 0, videoTok, 0, hw * m.dim);
        float[] predTok;
        Module head = keepResident ? resHead : Module.load(pack.fileFor(m.ditHead).getAbsolutePath(), Module.LOAD_MODE_MMAP);
        try {
            EValue[] hOut = head.forward(
                    EValue.from(makeFloatTensor(videoTok, new long[]{1, hw, m.dim})),
                    EValue.from(makeFloatTensor(hmodArr, new long[]{1, 2, m.dim})));
            predTok = tensorToFloatArray(hOut[0].toTensor());
            if (captureLogs && !isUncond) {
                appendModuleLogs(logBuf, m.ditHead.name, head);
            }
        } finally {
            if (!keepResident) {
                safeDestroy(head);
            }
        }

        int c = m.latentChannels;
        float[] predChw = new float[c * hw];
        for (int p = 0; p < hw; p++) {
            int srcBase = p * c;
            for (int ch = 0; ch < c; ch++) {
                predChw[ch * hw + p] = predTok[srcBase + ch];
            }
        }
        return predChw;
    }

    private static float[] runSingleTensor(Module mod, float[] x, long[] shape) {
        EValue[] out = mod.forward(EValue.from(makeFloatTensor(x, shape)));
        return tensorToFloatArray(out[0].toTensor());
    }

    private static int[] defaultDimOrder(int rank) {
        int[] order = new int[rank];
        for (int i = 0; i < rank; i++) {
            order[i] = i;
        }
        return order;
    }

    private static Tensor makeFloatTensor(float[] data, long[] shape) {
        return Tensor.fromBlob(data, shape, defaultDimOrder(shape.length));
    }

    private static Tensor makeBoolTensor(byte[] raw, long[] shape) {
        ByteBuffer bb = ByteBuffer.allocateDirect(raw.length);
        bb.order(ByteOrder.LITTLE_ENDIAN);
        bb.put(raw);
        bb.flip();
        return new BoolTensor(bb, shape, defaultDimOrder(shape.length));
    }

    private static float[] tensorToFloatArray(Tensor t) {
        DType dt = t.dtype();
        if (dt == DType.FLOAT) {
            return t.getDataAsFloatArray();
        }
        if (dt == DType.HALF) {
            short[] arr = t.getDataAsShortArray();
            float[] out = new float[arr.length];
            for (int i = 0; i < arr.length; i++) {
                out[i] = halfToFloat(arr[i]);
            }
            return out;
        }
        if (dt == DType.BFLOAT16) {
            short[] arr = t.getDataAsShortArray();
            float[] out = new float[arr.length];
            for (int i = 0; i < arr.length; i++) {
                out[i] = Float.intBitsToFloat((arr[i] & 0xFFFF) << 16);
            }
            return out;
        }
        throw new IllegalStateException("Unsupported output dtype: " + dt);
    }

    private static float halfToFloat(short hVal) {
        int h = hVal & 0xFFFF;
        int sign = (h >>> 15) << 31;
        int exp = (h >>> 10) & 0x1F;
        int mant = h & 0x03FF;
        int bits;
        if (exp == 0) {
            if (mant == 0) {
                bits = sign;
            } else {
                exp = 1;
                while ((mant & 0x0400) == 0) {
                    mant <<= 1;
                    exp--;
                }
                mant &= 0x03FF;
                bits = sign | ((exp + 112) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            bits = sign | 0x7F800000 | (mant << 13);
        } else {
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
        return Float.intBitsToFloat(bits);
    }

    private static void safeDestroy(Module m) {
        if (m != null) {
            try {
                m.destroy();
            } catch (Exception ignored) {
            }
        }
    }

    private static void appendModuleLogs(StringBuilder buf, String tag, Module mod) {
        try {
            String[] logs = mod.readLogBuffer();
            if (logs == null) {
                return;
            }
            int start = Math.max(0, logs.length - 4);
            for (int i = start; i < logs.length; i++) {
                buf.append("[").append(tag).append("] ").append(logs[i]).append("\n");
            }
        } catch (Exception ignored) {
        }
    }

    private static void checkCancel(AtomicBoolean cancel) throws InterruptedException {
        if (cancel != null && cancel.get()) {
            throw new InterruptedException("cancelled");
        }
    }

    private static void emit(Listener l, String phase, int pct, String detail) {
        if (l != null) {
            l.onProgress(phase, pct, detail);
        }
    }

    private static void emitLog(StringBuilder buf, Listener l, String line) {
        buf.append(line).append("\n");
        if (l != null) {
            l.onLog(line);
        }
    }

    public static long readProcKb(String path, String prefix) {
        try {
            RandomAccessFile raf = new RandomAccessFile(path, "r");
            try {
                String line;
                while ((line = raf.readLine()) != null) {
                    if (line.startsWith(prefix)) {
                        String[] parts = line.trim().split("\\s+");
                        if (parts.length >= 2) {
                            return Long.parseLong(parts[1]);
                        }
                    }
                }
            } finally {
                raf.close();
            }
        } catch (Exception ignored) {
        }
        return -1L;
    }
}
