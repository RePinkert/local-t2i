package com.at2i.node.vk;

import com.at2i.node.PictureCheck;

import android.content.Context;
import android.graphics.Bitmap;
import android.os.Build;

import org.json.JSONArray;
import org.json.JSONObject;
import org.pytorch.executorch.DType;
import org.pytorch.executorch.EValue;
import org.pytorch.executorch.MethodMetadata;
import org.pytorch.executorch.Module;
import org.pytorch.executorch.Tensor;

import com.at2i.node.SystemTelemetry;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

public final class VkPipeline {

    public static final boolean CPU_ALLOWED = false;
    private static final int DIM = 3072;
    private static final int LATENT_CH = 128;
    private static final int HEAD_DIM = 128;
    private static final int TE_HIDDEN = 4096;
    private static final int TEXT_LEN = CompiledStore.TEXT_LEN;
    private static final int VAE_TILE_UNP = 32;
    private static final int VAE_STRIDE_UNP = 16;
    private static final int VAE_TILE_PX = 256;
    private static final int VAE_OVERLAP_PX = 128;
    private static final float VAE_BN_EPS = 1e-4f;
    private static final float SHIFT = 5.0f;
    private static final float TRAINING_SHIFT = 1.0f;
    private static final int NUM_TRAIN_TIMESTEPS = 1000;
    private static final long LOW_MEM_FLOOR_KB = 512L * 1024L;

    public interface Listener {
        void onProgress(String phase, int percent, String detail, long etaSec);
        void onLog(String line);
    }

    public static final class Request {
        public String jobId = "";
        public String prompt = "";
        public String negativePrompt = "";
        public int width = 512;
        public int height = 512;
        public String tier = "512";
        public int steps = 12;
        public String accel = "guided";
        public float cfg = 3.0f;
        public long seed = 42L;
        public String quant = CompiledStore.DEFAULT_QUANT;
        public String checkpointId = "";
        public boolean keepDitResident = true;
        public boolean trace = false;
        public List<CompiledStore.LoraItem> loras = new ArrayList<CompiledStore.LoraItem>();
    }

    public static final class Result {
        public String jobId = "";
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
        public String traceJson = "";
    }

    private static final class DitPassStats {
        long loadMs = 0L;
        long copyMs = 0L;
        long forwardMs = 0L;
        long destroyMs = 0L;
        JSONArray chunks = new JSONArray();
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

    private final CompiledStore store;
    private final Context context;
    private ByteLevelBpe cachedTokenizer;
    private File cachedTokenizerFile;
    private long cachedTokenizerLen = -1L;

    public VkPipeline(CompiledStore store) {
        this(store, null);
    }

    public VkPipeline(CompiledStore store, Context context) {
        this.store = store;
        this.context = context != null ? context.getApplicationContext() : null;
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

    private Module loadVulkanModule(File pte, String tag, StringBuilder logBuf) {
        if (CPU_ALLOWED) {
            throw new IllegalStateException("CPU fallback must remain disabled");
        }
        Module mod = Module.load(pte.getAbsolutePath(), Module.LOAD_MODE_MMAP);
        try {
            MethodMetadata meta = mod.getMethodMetadata("forward");
            String[] backends = meta != null ? meta.getBackends() : null;
            boolean hasVk = false;
            StringBuilder bs = new StringBuilder();
            if (backends != null) {
                for (int i = 0; i < backends.length; i++) {
                    if (i > 0) bs.append(",");
                    bs.append(backends[i]);
                    if ("VulkanBackend".equals(backends[i])) {
                        hasVk = true;
                    }
                }
            }
            if (!hasVk) {
                throw new IllegalStateException("检测到非 Vulkan 后端（" + bs.toString() + "），已按 CPU_ALLOWED=false 拦截");
            }
            if (logBuf != null) {
                logBuf.append("[").append(tag).append("] backend=").append(bs.toString()).append("\n");
            }
            return mod;
        } catch (RuntimeException e) {
            safeDestroy(mod);
            throw e;
        }
    }

    public Result generate(Request req, AtomicBoolean cancel, final Listener listener) throws Exception {
        if (CPU_ALLOWED) {
            throw new IllegalStateException("CPU fallback must remain disabled");
        }
        final String quant = CompiledStore.normalizeQuant(req.quant);
        final String tier = CompiledStore.normalizeTier(req.tier);
        final String ckptId = (req.checkpointId == null || req.checkpointId.isEmpty())
                ? store.activeCheckpointId() : req.checkpointId;
        if (ckptId.isEmpty()) {
            throw new IOException("请先导入并预编译 MOSS-Image 底座模型");
        }
        if (!store.isTokenizerReady()) {
            throw new IOException("缺少分词器 tokenizer.json，请先在「模型准备」里一键下载缺失项");
        }
        if (!store.isVaeReady()) {
            throw new IOException("Flux.2 VAE 解码器尚未预编译，请先在「模型准备」里一键下载缺失项");
        }
        if (!store.isTeReady(quant)) {
            throw new IOException("内核 " + quant + " 的文本编码器尚未预编译，请先在「模型准备」里预编译该内核");
        }
        if (!store.isDitReady(ckptId, quant)) {
            throw new IOException("当前底座模型尚未针对 " + quant + " 内核完成本地预编译，请先在「模型准备」里预编译该内核");
        }

        final StringBuilder logBuf = new StringBuilder();
        final long tStart = System.nanoTime();
        final String jobId = (req.jobId == null || req.jobId.isEmpty()) ? ("vk-" + System.currentTimeMillis()) : req.jobId;
        final String soc = Build.VERSION.SDK_INT >= 31 ? Build.SOC_MODEL : Build.HARDWARE;
        final JSONArray telemetrySeries = new JSONArray();
        final AtomicBoolean samplerStop = new AtomicBoolean(false);
        final String[] samplerPhase = new String[]{"starting"};
        final long[] powerSum = new long[]{0L};
        final long[] powerCount = new long[]{0L};
        final long[] powerPeak = new long[]{0L};
        final long[] minAvailKb = new long[]{Long.MAX_VALUE};
        Thread samplerThread = null;
        if (req.trace && context != null) {
            samplerThread = new Thread(new Runnable() {
                @Override
                public void run() {
                    while (!samplerStop.get()) {
                        try {
                            long rssKb = Math.max(0L, readProcKb("/proc/self/status", "VmRSS:"));
                            long hwmKb = Math.max(0L, readProcKb("/proc/self/status", "VmHWM:"));
                            long availKb = readProcKb("/proc/meminfo", "MemAvailable:");
                            if (availKb > 0 && availKb < minAvailKb[0]) {
                                minAvailKb[0] = availKb;
                            }
                            String raw = SystemTelemetry.sampleJson(context, -1, rssKb, hwmKb, quant, 0, true, samplerPhase[0]);
                            JSONObject s = new JSONObject(raw);
                            JSONObject pt = new JSONObject();
                            pt.put("t_ms", Math.round((System.nanoTime() - tStart) / 1e6));
                            pt.put("phase", samplerPhase[0]);
                            JSONObject bat = s.optJSONObject("battery");
                            long pmw = bat != null ? bat.optLong("power_mw", 0L) : 0L;
                            if (pmw != 0L) {
                                long ap = Math.abs(pmw);
                                powerSum[0] += ap;
                                powerCount[0]++;
                                if (ap > powerPeak[0]) powerPeak[0] = ap;
                            }
                            pt.put("power_mw", pmw);
                            pt.put("batt_temp_c", bat != null ? bat.optDouble("temp_c", -1.0) : -1.0);
                            JSONObject gpu = s.optJSONObject("gpu");
                            pt.put("gpu_cur_mhz", gpu != null ? gpu.optInt("cur_mhz", -1) : -1);
                            pt.put("gpu_load_pct", gpu != null ? gpu.optInt("load_pct", -1) : -1);
                            JSONObject cpu = s.optJSONObject("cpu");
                            pt.put("cpu_total_pct", cpu != null ? cpu.optInt("total_pct", -1) : -1);
                            JSONObject mem = s.optJSONObject("mem");
                            pt.put("mem_avail_mb", mem != null ? mem.optLong("avail_mb", -1L) : -1L);
                            pt.put("rss_mb", rssKb / 1024L);
                            pt.put("psi_some", mem != null ? mem.optDouble("psi_some", -1.0) : -1.0);
                            synchronized (telemetrySeries) {
                                telemetrySeries.put(pt);
                            }
                        } catch (Exception ignored) {
                        }
                        try {
                            Thread.sleep(500L);
                        } catch (InterruptedException ignored) {
                            return;
                        }
                    }
                }
            });
            samplerThread.setDaemon(true);
            samplerThread.start();
        }
        try {
        emitLog(logBuf, listener, "ctx=app soc=" + soc + " model=" + Build.MODEL
                + " ckpt=" + ckptId + " tier=" + tier + " size=" + req.width + "x" + req.height
                + " quant=" + quant + " accel=" + req.accel + " loras=" + (req.loras != null ? req.loras.size() : 0));

        checkCancel(cancel);
        samplerPhase[0] = "repack";
        long repack0 = System.nanoTime();
        store.ensureDitTier(ckptId, quant, tier, new CompiledStore.ProgressCb() {
            @Override
            public void onProgress(String mode, String phase, int percent, String detail, long etaSec) {
                emit(listener, "repack", Math.min(4, percent / 25), detail, etaSec);
            }
        }, cancel);
        long repackMs = Math.round((System.nanoTime() - repack0) / 1e6);

        final boolean useLoraOverlay = req.loras != null && !req.loras.isEmpty();
        long loraMerge0 = System.nanoTime();
        if (useLoraOverlay) {
            samplerPhase[0] = "lora_merge";
            store.ensureDitLoraOverlay(ckptId, quant, tier, req.loras, new CompiledStore.ProgressCb() {
                @Override
                public void onProgress(String mode, String phase, int percent, String detail, long etaSec) {
                    emit(listener, "lora_merge", Math.min(4, percent / 25), detail, etaSec);
                }
            }, cancel);
        }
        long loraMergeMs = useLoraOverlay ? Math.round((System.nanoTime() - loraMerge0) / 1e6) : 0L;

        int steps = req.steps > 0 ? req.steps : 12;
        String accel = req.accel == null ? "guided" : req.accel;
        float cfg = req.cfg > 0.0f ? req.cfg : 3.0f;
        boolean needNeg = !"turbo".equals(accel) && Math.abs(cfg - 1.0f) > 1e-4f;
        int hLat = req.height / 16;
        int wLat = req.width / 16;
        int hw = hLat * wLat;
        int sCap = store.tierSeqCap(tier);
        int actualSeq = hw + TEXT_LEN;
        if (actualSeq > sCap) {
            throw new IOException("目标分辨率超出档位容量：" + actualSeq + " > " + sCap);
        }

        long tok0 = System.nanoTime();
        samplerPhase[0] = "tokenize";
        checkCancel(cancel);
        emit(listener, "tokenize", 4, "正在分词处理提示词", 0L);
        int[] posIds;
        int[] negIds = null;
        try {
            ByteLevelBpe bpe = getTokenizer(store.tokenizerFile());
            posIds = bpe.encode(ByteLevelBpe.formatMossPrompt(req.prompt));
            if (needNeg) {
                negIds = bpe.encode(ByteLevelBpe.formatMossPrompt(req.negativePrompt));
            }
        } finally {
            releaseTokenizer();
            System.gc();
        }
        long tokMs = Math.round((System.nanoTime() - tok0) / 1e6);
        int posValid = Math.min(posIds.length, TEXT_LEN);
        int negValid = needNeg ? Math.min(negIds.length, TEXT_LEN) : 0;
        emitLog(logBuf, listener, "tokens pos=" + posIds.length + " (used " + posValid + ")"
                + (needNeg ? (" neg=" + negIds.length + " (used " + negValid + ")") : ""));

        long te0 = System.nanoTime();
        samplerPhase[0] = "text_encoder";
        emit(listener, "text_encoder", 6, "正在编码提示词 (Vulkan)", 0L);
        long emb0 = System.nanoTime();
        File embedFile = store.teEmbedFile(quant);
        float[] posEmb = HadConvRot.lookupEmbedRows(embedFile, posIds, TEXT_LEN, TE_HIDDEN, 0);
        float[] negEmb = needNeg ? HadConvRot.lookupEmbedRows(embedFile, negIds, TEXT_LEN, TE_HIDDEN, 0) : null;
        long embMs = Math.round((System.nanoTime() - emb0) / 1e6);

        JSONArray teChunksTrace = new JSONArray();
        for (int i = 0; i < 8; i++) {
            checkCancel(cancel);
            File chunkFile = store.teChunkFile(quant, i);
            int pct = 8 + (int) ((i * 18.0) / 8.0);
            emit(listener, "text_encoder", pct, "文本编码分片 " + (i + 1) + "/8", 0L);
            long tl0 = System.nanoTime();
            Module mod = loadVulkanModule(chunkFile, "qwen35_c" + i, i == 0 ? logBuf : null);
            long tLoadMs = Math.round((System.nanoTime() - tl0) / 1e6);
            long tf0 = System.nanoTime();
            try {
                posEmb = runSingleTensor(mod, posEmb, new long[]{1, TEXT_LEN, TE_HIDDEN});
                if (needNeg) {
                    negEmb = runSingleTensor(mod, negEmb, new long[]{1, TEXT_LEN, TE_HIDDEN});
                }
                if (i == 0) {
                    appendModuleLogs(logBuf, "qwen35_c0", mod);
                }
            } finally {
                long tfMs = Math.round((System.nanoTime() - tf0) / 1e6);
                long td0 = System.nanoTime();
                safeDestroy(mod);
                long tdMs = Math.round((System.nanoTime() - td0) / 1e6);
                JSONObject tc = new JSONObject();
                tc.put("idx", i);
                tc.put("load_ms", tLoadMs);
                tc.put("forward_ms", tfMs);
                tc.put("destroy_ms", tdMs);
                teChunksTrace.put(tc);
            }
        }
        long teMs = Math.round((System.nanoTime() - te0) / 1e6);
        emitLog(logBuf, listener, "TE done in " + teMs + " ms, memAvailKb=" + readProcKb("/proc/meminfo", "MemAvailable:"));

        long dit0 = System.nanoTime();
        MossScheduler.Schedule sched = MossScheduler.build(steps, NUM_TRAIN_TIMESTEPS, SHIFT, TRAINING_SHIFT);
        int numSteps = sched.timesteps.length;
        int latSize = LATENT_CH * hw;
        float[] latents = MossScheduler.initialNoise(latSize, req.seed);
        float[] rawRope = MossScheduler.buildMossRope(hLat, wLat, TEXT_LEN, HEAD_DIM, 10000.0);
        float[] txtRope = MossScheduler.sliceTextRope(rawRope, hw, TEXT_LEN, HEAD_DIM);
        float[] paddedRope = new float[sCap * HEAD_DIM];
        System.arraycopy(rawRope, 0, paddedRope, 0, Math.min(rawRope.length, paddedRope.length));
        byte[] posMask = buildPaddedAttnMask(hw, TEXT_LEN, posValid, sCap);
        byte[] posTxtMask = MossScheduler.buildAttnMask(0, TEXT_LEN, posValid);
        byte[] negMask = needNeg ? buildPaddedAttnMask(hw, TEXT_LEN, negValid, sCap) : null;
        byte[] negTxtMask = needNeg ? MossScheduler.buildAttnMask(0, TEXT_LEN, negValid) : null;

        long availKbBeforeDit = readProcKb("/proc/meminfo", "MemAvailable:");
        long ditTotalBytes = store.ditStemFile(ckptId, quant).length() + store.ditHeadFile(ckptId, quant).length();
        for (int i = 0; i < 5; i++) {
            ditTotalBytes += store.ditChunkFile(ckptId, quant, i).length();
        }
        boolean keepResident = req.keepDitResident
                && (availKbBeforeDit <= 0 || availKbBeforeDit * 1024L > ditTotalBytes + 1500L * 1024L * 1024L);
        emitLog(logBuf, listener, "DiT mode=" + (keepResident ? "resident" : "stream")
                + " ditBytes=" + ditTotalBytes + " memAvailKb=" + availKbBeforeDit
                + " steps=" + numSteps + " sCap=" + sCap);

        Module stemMod = null;
        Module headMod = null;
        List<Module> chunkMods = new ArrayList<Module>();
        int lowMemStrikes = 0;
        long denoiseStartMs = System.currentTimeMillis();
        long ditLoadMs = 0L;
        long ditForwardSumMs = 0L;
        long ditLoadSumMs = 0L;
        long ditCopySumMs = 0L;
        JSONArray ditStepsTrace = new JSONArray();
        try {
            if (keepResident) {
                samplerPhase[0] = "dit_load";
                long dl0 = System.nanoTime();
                emit(listener, "dit_load", 28, "正在加载 DiT 分片 (Vulkan mmap)", 0L);
                stemMod = loadVulkanModule(store.ditStemFile(ckptId, quant), "moss_stem", logBuf);
                for (int i = 0; i < 5; i++) {
                    checkCancel(cancel);
                    File cf = useLoraOverlay ? store.ditLoraChunkFile(ckptId, quant, i) : store.ditChunkFile(ckptId, quant, i);
                    chunkMods.add(loadVulkanModule(cf, "moss_c" + i, i == 0 ? logBuf : null));
                }
                headMod = loadVulkanModule(store.ditHeadFile(ckptId, quant), "moss_head", logBuf);
                ditLoadMs = Math.round((System.nanoTime() - dl0) / 1e6);
                ditLoadSumMs += ditLoadMs;
            }

            samplerPhase[0] = "denoise";
            int guidedLimit = Math.max(1, (int) Math.ceil(numSteps * 0.6));
            for (int si = 0; si < numSteps; si++) {
                checkCancel(cancel);
                long availNow = readProcKb("/proc/meminfo", "MemAvailable:");
                if (availNow > 0 && availNow < LOW_MEM_FLOOR_KB) {
                    lowMemStrikes++;
                    emitLog(logBuf, listener, "LOW_MEM warning strike=" + lowMemStrikes + " availKb=" + availNow);
                    if (lowMemStrikes >= 2) {
                        throw new IOException("可用内存持续低于 512 MB，已安全中止生成以防闪退");
                    }
                } else {
                    lowMemStrikes = 0;
                }
                boolean stepCfg = "full".equals(accel)
                        ? needNeg
                        : ("guided".equals(accel) && needNeg && si < guidedLimit);
                long step0 = System.nanoTime();
                int pct = 30 + (int) ((si * 58.0) / Math.max(1, numSteps));
                long etaSec = 0L;
                if (si > 0) {
                    long elapsedMs = System.currentTimeMillis() - denoiseStartMs;
                    etaSec = Math.max(0L, Math.round((elapsedMs / (double) si) * (numSteps - si) / 1000.0));
                }
                emit(listener, "denoise", pct, "去噪步 " + (si + 1) + "/" + numSteps + (stepCfg ? " (CFG)" : " (单路)"), etaSec);
                float tVal = sched.timesteps[si];
                DitPassStats condStats = new DitPassStats();
                float[] predC = runDitOnce(ckptId, quant, useLoraOverlay, stemMod, chunkMods, headMod, keepResident,
                        latents, hLat, wLat, sCap, tVal, posEmb, paddedRope, txtRope, posMask, posTxtMask, false, cancel, logBuf, si == 0, condStats);
                ditLoadSumMs += condStats.loadMs;
                ditCopySumMs += condStats.copyMs;
                ditForwardSumMs += condStats.forwardMs;
                DitPassStats uncondStats = null;
                float[] pred;
                if (stepCfg) {
                    uncondStats = new DitPassStats();
                    float[] predU = runDitOnce(ckptId, quant, useLoraOverlay, stemMod, chunkMods, headMod, keepResident,
                            latents, hLat, wLat, sCap, tVal, negEmb, paddedRope, txtRope, negMask, negTxtMask, true, cancel, logBuf, si == 0, uncondStats);
                    ditLoadSumMs += uncondStats.loadMs;
                    ditCopySumMs += uncondStats.copyMs;
                    ditForwardSumMs += uncondStats.forwardMs;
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
                JSONObject stObj = new JSONObject();
                stObj.put("step", si + 1);
                stObj.put("t", tVal);
                stObj.put("cfg", stepCfg);
                stObj.put("total_ms", stepMs);
                stObj.put("cond_chunks", condStats.chunks);
                if (uncondStats != null) {
                    stObj.put("uncond_chunks", uncondStats.chunks);
                }
                ditStepsTrace.put(stObj);
                emitLog(logBuf, listener, "step " + (si + 1) + "/" + numSteps + " t=" + tVal + " cfg=" + stepCfg + " " + stepMs + "ms");
            }
        } finally {
            safeDestroy(stemMod);
            safeDestroy(headMod);
            for (int i = 0; i < chunkMods.size(); i++) {
                safeDestroy(chunkMods.get(i));
            }
            chunkMods.clear();
        }
        long ditMs = Math.round((System.nanoTime() - dit0) / 1e6);

        long vae0 = System.nanoTime();
        samplerPhase[0] = "vae";
        checkCancel(cancel);
        emit(listener, "vae", 90, "正在解码图像 (Flux.2 VAE)", 0L);
        float[][] bn = CompiledStore.loadVaeBn(store.vaeBnFile());
        float[] zUnp = Flux2VaeTile.denormAndUnpatchify(latents, hLat, wLat, bn[0], bn[1], VAE_BN_EPS);
        int hUnp = hLat * 2;
        int wUnp = wLat * 2;
        int[] ys = Flux2VaeTile.computeStarts(hUnp, VAE_TILE_UNP, VAE_STRIDE_UNP);
        int[] xs = Flux2VaeTile.computeStarts(wUnp, VAE_TILE_UNP, VAE_STRIDE_UNP);
        float[] rgbAcc = new float[3 * req.height * req.width];
        float[] wAcc = new float[req.height * req.width];

        Module vaeMod = loadVulkanModule(store.vaeTileFile(), "flux2_vae", logBuf);
        try {
            int doneTiles = 0;
            int totalTiles = ys.length * xs.length;
            for (int yi = 0; yi < ys.length; yi++) {
                for (int xi = 0; xi < xs.length; xi++) {
                    checkCancel(cancel);
                    int y0 = ys[yi];
                    int x0 = xs[xi];
                    float[] tileIn = Flux2VaeTile.extractTile(zUnp, hUnp, wUnp, y0, x0, VAE_TILE_UNP);
                    EValue[] out = vaeMod.forward(EValue.from(makeFloatTensor(tileIn, new long[]{1, 32, VAE_TILE_UNP, VAE_TILE_UNP})));
                    float[] tileRgb = tensorToFloatArray(out[0].toTensor());
                    float[] wt = Flux2VaeTile.buildFeatherWeights(
                            VAE_TILE_PX, VAE_OVERLAP_PX, yi > 0, yi < ys.length - 1, xi > 0, xi < xs.length - 1);
                    Flux2VaeTile.accumulateTile(rgbAcc, wAcc, req.height, req.width, tileRgb, VAE_TILE_PX, y0 * 8, x0 * 8, wt);
                    doneTiles++;
                    emit(listener, "vae", 90 + (int) ((doneTiles * 8.0) / Math.max(1, totalTiles)),
                            "VAE 解码分块 " + doneTiles + "/" + totalTiles, 0L);
                }
            }
            appendModuleLogs(logBuf, "flux2_vae", vaeMod);
        } finally {
            safeDestroy(vaeMod);
        }

        int[] argb = Flux2VaeTile.finalizeArgb(rgbAcc, wAcc, req.height, req.width);
        boolean basicHealthy = Flux2VaeTile.checkPixelHealth(argb);
        Bitmap bmp = Bitmap.createBitmap(argb, req.width, req.height, Bitmap.Config.ARGB_8888);
        ByteArrayOutputStream pngOut = new ByteArrayOutputStream();
        bmp.compress(Bitmap.CompressFormat.PNG, 100, pngOut);
        bmp.recycle();
        byte[] pngBytes = pngOut.toByteArray();

        boolean fullHealthy = basicHealthy;
        File checkTmp = new File(store.rootDir(), ".check_" + System.currentTimeMillis() + ".png");
        try {
            FileOutputStream fos = new FileOutputStream(checkTmp);
            try {
                fos.write(pngBytes);
            } finally {
                fos.close();
            }
            if (PictureCheck.looksWrong(checkTmp)) {
                fullHealthy = false;
            }
        } catch (Exception ignored) {
        } finally {
            if (checkTmp.exists()) {
                checkTmp.delete();
            }
        }

        long vaeMs = Math.round((System.nanoTime() - vae0) / 1e6);
        long totalMs = Math.round((System.nanoTime() - tStart) / 1e6);
        long hwmKb = readProcKb("/proc/self/status", "VmHWM:");
        long availAfterKb = readProcKb("/proc/meminfo", "MemAvailable:");
        double dutyPct = ditMs > 0 ? Math.round((ditForwardSumMs * 1000.0) / ditMs) / 10.0 : 0.0;
        long avgPowerMw = powerCount[0] > 0 ? (powerSum[0] / powerCount[0]) : 0L;
        emitLog(logBuf, listener, "DONE total=" + totalMs + "ms te=" + teMs + "ms dit=" + ditMs + "ms vae=" + vaeMs
                + "ms duty=" + dutyPct + "% avgPowerMw=" + avgPowerMw + " peakPowerMw=" + powerPeak[0]
                + " vmHwmKb=" + hwmKb + " healthy=" + fullHealthy);
        emit(listener, "done", 100, fullHealthy ? "完成" : "完成（像素异常警告，建议重试）", 0L);

        JSONObject traceObj = new JSONObject();
        traceObj.put("job_id", jobId);
        traceObj.put("soc_model", soc);
        traceObj.put("device_model", Build.MODEL);
        JSONObject cfgObj = new JSONObject();
        cfgObj.put("engine", "vulkan");
        cfgObj.put("quant", quant);
        cfgObj.put("tier", tier);
        cfgObj.put("width", req.width);
        cfgObj.put("height", req.height);
        cfgObj.put("steps", numSteps);
        cfgObj.put("accel", accel);
        cfgObj.put("cfg", cfg);
        cfgObj.put("seed", req.seed);
        cfgObj.put("keep_dit_resident_requested", req.keepDitResident);
        cfgObj.put("dit_mode_actual", keepResident ? "resident" : "stream");
        cfgObj.put("s_cap", sCap);
        cfgObj.put("actual_seq", actualSeq);
        cfgObj.put("lora_count", req.loras != null ? req.loras.size() : 0);
        traceObj.put("config", cfgObj);
        JSONObject phObj = new JSONObject();
        phObj.put("repack_ms", repackMs);
        phObj.put("lora_merge_ms", loraMergeMs);
        phObj.put("tokenize_ms", tokMs);
        phObj.put("embed_ms", embMs);
        phObj.put("te_chunks", teChunksTrace);
        phObj.put("dit_load_ms", ditLoadMs);
        phObj.put("dit_steps", ditStepsTrace);
        phObj.put("vae_total_ms", vaeMs);
        traceObj.put("phases", phObj);
        JSONObject sumObj = new JSONObject();
        sumObj.put("total_ms", totalMs);
        sumObj.put("te_ms", teMs);
        sumObj.put("dit_ms", ditMs);
        sumObj.put("vae_ms", vaeMs);
        sumObj.put("dit_forward_sum_ms", ditForwardSumMs);
        sumObj.put("dit_load_sum_ms", ditLoadSumMs);
        sumObj.put("dit_copy_sum_ms", ditCopySumMs);
        sumObj.put("compute_duty_cycle_pct", dutyPct);
        sumObj.put("avg_power_mw", avgPowerMw);
        sumObj.put("peak_power_mw", powerPeak[0]);
        sumObj.put("vm_hwm_kb", hwmKb);
        sumObj.put("min_mem_avail_kb", minAvailKb[0] == Long.MAX_VALUE ? availAfterKb : minAvailKb[0]);
        sumObj.put("pixel_healthy", fullHealthy);
        sumObj.put("png_bytes", pngBytes.length);
        traceObj.put("summary", sumObj);
        synchronized (telemetrySeries) {
            traceObj.put("telemetry_series", telemetrySeries);
        }

        Result res = new Result();
        res.jobId = jobId;
        res.png = pngBytes;
        res.width = req.width;
        res.height = req.height;
        res.elapsedMs = totalMs;
        res.teMs = teMs;
        res.ditMs = ditMs;
        res.vaeMs = vaeMs;
        res.vmHwmKb = hwmKb;
        res.memAvailAfterKb = availAfterKb;
        res.pixelHealthy = fullHealthy;
        res.logs = logBuf.toString();
        res.traceJson = traceObj.toString();
        return res;
        } finally {
            samplerStop.set(true);
            if (samplerThread != null) {
                samplerThread.interrupt();
            }
        }
    }

    private float[] runDitOnce(
            String ckptId,
            String quant,
            boolean useLoraOverlay,
            Module resStem,
            List<Module> resChunks,
            Module resHead,
            boolean keepResident,
            float[] latents,
            int hLat,
            int wLat,
            int sCap,
            float tVal,
            float[] textEmb,
            float[] paddedRope,
            float[] txtRope,
            byte[] mask,
            byte[] txtMask,
            boolean isUncond,
            AtomicBoolean cancel,
            StringBuilder logBuf,
            boolean captureLogs,
            DitPassStats stats) throws Exception {
        int hw = hLat * wLat;
        int actualSeq = hw + TEXT_LEN;
        float[] xStem;
        float[] modArr;
        float[] hmodArr;

        Module stem = keepResident ? resStem : loadVulkanModule(store.ditStemFile(ckptId, quant), "moss_stem", captureLogs ? logBuf : null);
        try {
            EValue[] sOut = stem.forward(
                    EValue.from(makeFloatTensor(latents, new long[]{1, LATENT_CH, hLat, wLat})),
                    EValue.from(makeFloatTensor(new float[]{tVal}, new long[]{1})),
                    EValue.from(makeFloatTensor(textEmb, new long[]{1, TEXT_LEN, TE_HIDDEN})),
                    EValue.from(makeFloatTensor(txtRope, new long[]{1, TEXT_LEN, HEAD_DIM})),
                    EValue.from(makeBoolTensor(txtMask, new long[]{1, 1, 1, TEXT_LEN})));
            xStem = tensorToFloatArray(sOut[0].toTensor());
            modArr = tensorToFloatArray(sOut[1].toTensor());
            hmodArr = tensorToFloatArray(sOut[2].toTensor());
            if (captureLogs) {
                appendModuleLogs(logBuf, "moss_stem", stem);
            }
        } finally {
            if (!keepResident) {
                safeDestroy(stem);
            }
        }

        float[] x = new float[sCap * DIM];
        System.arraycopy(xStem, 0, x, 0, Math.min(xStem.length, actualSeq * DIM));

        Tensor ropeTensor = makeFloatTensor(paddedRope, new long[]{1, sCap, HEAD_DIM});
        Tensor modTensor = makeFloatTensor(modArr, new long[]{1, 6, DIM});
        Tensor maskTensor = makeBoolTensor(mask, new long[]{1, 1, 1, sCap});
        for (int i = 0; i < 5; i++) {
            checkCancel(cancel);
            if (isUncond && i == 2) {
                continue;
            }
            long cLoad0 = System.nanoTime();
            File cf = useLoraOverlay ? store.ditLoraChunkFile(ckptId, quant, i) : store.ditChunkFile(ckptId, quant, i);
            Module cm = keepResident ? resChunks.get(i) : loadVulkanModule(cf, "moss_c" + i, null);
            long cLoadMs = keepResident ? 0L : Math.round((System.nanoTime() - cLoad0) / 1e6);
            long cCopyIn0 = System.nanoTime();
            Tensor xTensor = makeFloatTensor(x, new long[]{1, sCap, DIM});
            long cCopyInMs = Math.round((System.nanoTime() - cCopyIn0) / 1e6);
            long cFwdMs = 0L;
            long cCopyOutMs = 0L;
            long cDesMs = 0L;
            try {
                long cFwd0 = System.nanoTime();
                EValue[] out = cm.forward(
                        EValue.from(xTensor),
                        EValue.from(ropeTensor),
                        EValue.from(modTensor),
                        EValue.from(maskTensor));
                cFwdMs = Math.round((System.nanoTime() - cFwd0) / 1e6);
                long cCopyOut0 = System.nanoTime();
                x = tensorToFloatArray(out[0].toTensor());
                cCopyOutMs = Math.round((System.nanoTime() - cCopyOut0) / 1e6);
                if (captureLogs && i == 0 && !isUncond) {
                    appendModuleLogs(logBuf, "moss_c0", cm);
                }
            } finally {
                if (!keepResident) {
                    long cDes0 = System.nanoTime();
                    safeDestroy(cm);
                    cDesMs = Math.round((System.nanoTime() - cDes0) / 1e6);
                }
            }
            if (stats != null) {
                stats.loadMs += cLoadMs;
                stats.copyMs += cCopyInMs + cCopyOutMs;
                stats.forwardMs += cFwdMs;
                stats.destroyMs += cDesMs;
                JSONObject cj = new JSONObject();
                cj.put("idx", i);
                cj.put("load_ms", cLoadMs);
                cj.put("copy_in_ms", cCopyInMs);
                cj.put("forward_ms", cFwdMs);
                cj.put("copy_out_ms", cCopyOutMs);
                cj.put("destroy_ms", cDesMs);
                stats.chunks.put(cj);
            }
        }

        float[] videoTok = new float[hw * DIM];
        System.arraycopy(x, 0, videoTok, 0, hw * DIM);
        float[] predTok;
        Module head = keepResident ? resHead : loadVulkanModule(store.ditHeadFile(ckptId, quant), "moss_head", null);
        try {
            EValue[] hOut = head.forward(
                    EValue.from(makeFloatTensor(videoTok, new long[]{1, hw, DIM})),
                    EValue.from(makeFloatTensor(hmodArr, new long[]{1, 2, DIM})));
            predTok = tensorToFloatArray(hOut[0].toTensor());
            if (captureLogs && !isUncond) {
                appendModuleLogs(logBuf, "moss_head", head);
            }
        } finally {
            if (!keepResident) {
                safeDestroy(head);
            }
        }

        float[] predChw = new float[LATENT_CH * hw];
        for (int p = 0; p < hw; p++) {
            int srcBase = p * LATENT_CH;
            for (int ch = 0; ch < LATENT_CH; ch++) {
                predChw[ch * hw + p] = predTok[srcBase + ch];
            }
        }
        return predChw;
    }

    private static byte[] buildPaddedAttnMask(int hw, int textLen, int validTextLen, int sCap) {
        byte[] mask = new byte[sCap];
        int limit = Math.min(sCap, hw + Math.min(validTextLen, textLen));
        for (int i = 0; i < limit; i++) {
            mask[i] = 1;
        }
        return mask;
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

    private static void emit(Listener l, String phase, int pct, String detail, long etaSec) {
        if (l != null) {
            l.onProgress(phase, pct, detail, etaSec);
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
