package com.at2i.node.vk;

import com.at2i.node.PictureCheck;

import android.content.Context;
import android.graphics.Bitmap;
import android.os.Build;
import android.os.PerformanceHintManager;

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
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

public final class VkPipeline {

    public static final boolean CPU_ALLOWED = false;
    private static final int DIM = 3072;
    private static final int LATENT_CH = 128;
    private static final int HEAD_DIM = 128;
    private static final int TE_HIDDEN = 4096;
    private static final int TEXT_LEN = CompiledStore.TEXT_LEN;
    private static final int VAE_TILE_UNP = Flux2VaeTile.DEFAULT_TILE_UNP;
    private static final int VAE_STRIDE_UNP = Flux2VaeTile.DEFAULT_STRIDE_UNP;
    private static final int VAE_TILE_PX = Flux2VaeTile.DEFAULT_TILE_PX;
    private static final int VAE_OVERLAP_PX = Flux2VaeTile.DEFAULT_OVERLAP_PX;
    private static final int VAE_WORKERS = 2;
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
        public String aspect = "1:1";
        public int steps = 25;
        public String accel = "full";
        public float cfg = 3.0f;
        public long seed = 42L;
        public String quant = CompiledStore.DEFAULT_QUANT;
        public String checkpointId = "";
        public boolean keepDitResident = true;
        public boolean trace = false;
        public List<CompiledStore.LoraItem> loras = new ArrayList<CompiledStore.LoraItem>();
        public int baseSteps = 0;
        public int tailSteps = 0;
        public float baseCfg = 0f;
        public float tailCfg = 1.0f;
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
        long poolsMs = 0L;
        long purePassMs = 0L;
        JSONArray chunks = new JSONArray();
    }

    private static final class NativeFloatBuf {
        final ByteBuffer raw;
        final FloatBuffer floats;
        final boolean nativeOwned;

        NativeFloatBuf(ByteBuffer raw, FloatBuffer floats, boolean nativeOwned) {
            this.raw = raw;
            this.floats = floats;
            this.nativeOwned = nativeOwned;
        }

        FloatBuffer prefixSlice(int floatCount) {
            ByteBuffer dup = raw.duplicate();
            dup.position(0);
            dup.limit(floatCount * 4);
            return dup.slice().order(ByteOrder.nativeOrder()).asFloatBuffer();
        }

        void release() {
            if (nativeOwned && raw != null) {
                NativeFastDit.nativeFreeDirect(raw);
            }
        }
    }

    private static NativeFloatBuf allocNativeFloatBuf(int floatCount) {
        long bytes = ((long) floatCount) * 4L;
        if (NativeFastDit.isLoaded()) {
            try {
                ByteBuffer raw = NativeFastDit.nativeAllocDirect(bytes);
                if (raw != null) {
                    raw.order(ByteOrder.nativeOrder());
                    return new NativeFloatBuf(raw, raw.asFloatBuffer(), true);
                }
            } catch (Throwable ignored) {
            }
        }
        ByteBuffer raw = ByteBuffer.allocateDirect((int) bytes).order(ByteOrder.nativeOrder());
        return new NativeFloatBuf(raw, raw.asFloatBuffer(), false);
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

    private static final class TeCacheEntry {
        final float[] posEmb;
        final int posValid;
        final float[] negEmb;
        final int negValid;

        TeCacheEntry(float[] posEmb, int posValid, float[] negEmb, int negValid) {
            this.posEmb = posEmb;
            this.posValid = posValid;
            this.negEmb = negEmb;
            this.negValid = negValid;
        }
    }

    private static final int MAX_TE_CACHE = 2;

    private final CompiledStore store;
    private final Context context;
    private ByteLevelBpe cachedTokenizer;
    private File cachedTokenizerFile;
    private long cachedTokenizerLen = -1L;
    private Module cachedStemMod;
    private Module cachedHeadMod;
    private String cachedModKey = "";
    private Module[] cachedVaeMods;
    private String cachedVaeKey = "";
    private final LinkedHashMap<String, TeCacheEntry> teCache = new LinkedHashMap<String, TeCacheEntry>(4, 0.75f, true) {
        @Override
        protected boolean removeEldestEntry(Map.Entry<String, TeCacheEntry> eldest) {
            return size() > MAX_TE_CACHE;
        }
    };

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

    public synchronized void clearTeCache() {
        teCache.clear();
    }

    private synchronized TeCacheEntry getTeCache(String key) {
        return teCache.get(key);
    }

    private synchronized void putTeCache(String key, TeCacheEntry entry) {
        teCache.put(key, entry);
    }

    private Object openAdpfSession() {
        if (context == null || Build.VERSION.SDK_INT < 31) {
            return null;
        }
        try {
            PerformanceHintManager mgr = (PerformanceHintManager) context.getSystemService(Context.PERFORMANCE_HINT_SERVICE);
            if (mgr == null) {
                return null;
            }
            int tid = android.os.Process.myTid();
            return mgr.createHintSession(new int[]{tid}, 16000000L);
        } catch (Throwable ignored) {
            return null;
        }
    }

    private void reportAdpf(Object sessionObj, long actualNanos) {
        if (sessionObj == null || Build.VERSION.SDK_INT < 31 || actualNanos <= 0L) {
            return;
        }
        try {
            ((PerformanceHintManager.Session) sessionObj).reportActualWorkDuration(actualNanos);
        } catch (Throwable ignored) {
        }
    }

    private void closeAdpfSession(Object sessionObj) {
        if (sessionObj == null || Build.VERSION.SDK_INT < 31) {
            return;
        }
        try {
            ((PerformanceHintManager.Session) sessionObj).close();
        } catch (Throwable ignored) {
        }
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

    private synchronized Module[] acquireFastDitModules(String ckptId, String quant, StringBuilder logBuf) throws IOException {
        File stemFile = store.ditStemFile(ckptId, quant);
        File headFile = store.ditHeadFile(ckptId, quant);
        String key = ckptId + "|" + quant + "|" + stemFile.length() + "|" + stemFile.lastModified()
                + "|" + headFile.length() + "|" + headFile.lastModified();
        if (!key.equals(cachedModKey)) {
            safeDestroy(cachedStemMod);
            safeDestroy(cachedHeadMod);
            cachedStemMod = null;
            cachedHeadMod = null;
            cachedModKey = key;
        }
        if (cachedStemMod == null) {
            cachedStemMod = loadVulkanModule(stemFile, "moss_stem", logBuf);
        }
        if (cachedHeadMod == null) {
            cachedHeadMod = loadVulkanModule(headFile, "moss_head", logBuf);
        }
        return new Module[]{cachedStemMod, cachedHeadMod};
    }

    private synchronized Module[] acquireVaeModules(StringBuilder logBuf) {
        File vaeFile = store.vaeTileFile();
        String key = vaeFile.length() + "|" + vaeFile.lastModified();
        if (cachedVaeMods != null && !key.equals(cachedVaeKey)) {
            releaseVaeModules();
        }
        if (cachedVaeMods == null) {
            Module[] mods = new Module[VAE_WORKERS];
            try {
                for (int i = 0; i < VAE_WORKERS; i++) {
                    mods[i] = loadVulkanModule(vaeFile, "flux2_vae", i == 0 ? logBuf : null);
                }
                cachedVaeMods = mods;
                cachedVaeKey = key;
            } catch (RuntimeException e) {
                for (int i = 0; i < mods.length; i++) {
                    safeDestroy(mods[i]);
                }
                throw e;
            }
        }
        return cachedVaeMods;
    }

    private synchronized void releaseVaeModules() {
        if (cachedVaeMods != null) {
            for (int i = 0; i < cachedVaeMods.length; i++) {
                safeDestroy(cachedVaeMods[i]);
                cachedVaeMods[i] = null;
            }
            cachedVaeMods = null;
            cachedVaeKey = "";
        }
    }

    private Thread startFastDitPrepare(final String w8Path, final int hw, final int validText, final long[] handleOut, final String[] errOut) {
        Thread t = new Thread(new Runnable() {
            @Override
            public void run() {
                long handle = NativeFastDit.nativeOpen(w8Path);
                if (handle <= 0L) {
                    errOut[0] = "NPU FastDiT 打开失败";
                    return;
                }
                handleOut[0] = handle;
                String res = NativeFastDit.nativePrepare(handle, hw, validText);
                if (res == null || res.startsWith("ERR:")) {
                    errOut[0] = res == null ? "NPU FastDiT 预编译失败" : res;
                    return;
                }
                errOut[0] = "";
            }
        });
        t.setDaemon(true);
        t.start();
        return t;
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
        final boolean useFastDit = NativeFastDit.isAvailable() && store.rawDitFile(ckptId) != null && !store.fastDitDisabledForMode();
        if (!store.isDitReady(ckptId, quant) && !(!useFastDit && store.hasDitStemHead(ckptId, quant))) {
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
        final Object adpfSession = openAdpfSession();
        int prevThreadPrio = 0;
        boolean prioBoosted = false;
        try {
            prevThreadPrio = android.os.Process.getThreadPriority(android.os.Process.myTid());
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_MORE_FAVORABLE);
            prioBoosted = true;
        } catch (Throwable ignored) {
        }
        final long[] fastDitHandleBox = new long[]{0L};
        final String[] fastDitPrepErr = new String[]{""};
        Thread fastDitPrepThread = null;
        File baseW8File = null;
        File tailW8File = null;
        boolean w8MarkedInUse = false;
        try {
        emitLog(logBuf, listener, "ctx=app soc=" + soc + " model=" + Build.MODEL
                + " ckpt=" + ckptId + " tier=" + tier + " size=" + req.width + "x" + req.height
                + " quant=" + quant + " accel=" + req.accel + " loras=" + (req.loras != null ? req.loras.size() : 0)
                + " adpf=" + (adpfSession != null));

        checkCancel(cancel);
        final boolean useLoraOverlay = req.loras != null && !req.loras.isEmpty();
        final int reqBaseSteps = req.baseSteps;
        final int reqTailSteps = req.tailSteps;
        if (reqBaseSteps < 0 || reqTailSteps < 0) {
            throw new IOException("baseSteps 与 tailSteps 不能为负数");
        }
        final boolean staged = (reqBaseSteps + reqTailSteps) > 0;
        final int baseSteps = Math.max(0, reqBaseSteps);
        final int tailSteps = Math.max(0, reqTailSteps);
        if (staged && !useFastDit) {
            throw new IOException("staged 采样需要 NNAPI FastDiT 与原始 DiT 权重");
        }
        final List<CompiledStore.LoraItem> tailLoras = req.loras == null
                ? new ArrayList<CompiledStore.LoraItem>() : req.loras;
        final String baseVariant = CompiledStore.W8_VARIANT_BASE;
        final String tailVariant = staged ? store.ditW8VariantFor(tailLoras) : null;
        final String currentVariant = store.ditW8VariantFor(tailLoras);
        samplerPhase[0] = "repack";
        long repack0 = System.nanoTime();
        store.ensureDitTier(ckptId, quant, tier, new CompiledStore.ProgressCb() {
            @Override
            public void onProgress(String mode, String phase, int percent, String detail, long etaSec) {
                emit(listener, "repack", Math.min(4, percent / 25), detail, etaSec);
            }
        }, cancel, !useFastDit);
        long repackMs = Math.round((System.nanoTime() - repack0) / 1e6);
        long loraMerge0 = System.nanoTime();
        if (useFastDit) {
            samplerPhase[0] = "lora_merge";
            CompiledStore.ProgressCb mergeCb = new CompiledStore.ProgressCb() {
                @Override
                public void onProgress(String mode, String phase, int percent, String detail, long etaSec) {
                    emit(listener, "lora_merge", Math.min(4, percent / 25), detail, etaSec);
                }
            };
            if (staged) {
                if (baseSteps > 0) {
                    store.cleanupDitW8Variants(ckptId, baseVariant, tailSteps > 0 ? tailVariant : null);
                    store.ensureDitW8Cache(ckptId, new ArrayList<CompiledStore.LoraItem>(), baseVariant, mergeCb, cancel);
                    if (tailSteps > 0 && !baseVariant.equals(tailVariant)) {
                        store.ensureDitW8Cache(ckptId, tailLoras, tailVariant, mergeCb, cancel);
                    }
                } else {
                    store.cleanupDitW8Variants(ckptId, currentVariant, baseVariant);
                    store.ensureDitW8Cache(ckptId, req.loras, mergeCb, cancel);
                }
            } else {
                store.cleanupDitW8Variants(ckptId, currentVariant, baseVariant);
                store.ensureDitW8Cache(ckptId, req.loras, mergeCb, cancel);
            }
        } else if (useLoraOverlay) {
            samplerPhase[0] = "lora_merge";
            store.ensureDitLoraOverlay(ckptId, quant, tier, req.loras, new CompiledStore.ProgressCb() {
                @Override
                public void onProgress(String mode, String phase, int percent, String detail, long etaSec) {
                    emit(listener, "lora_merge", Math.min(4, percent / 25), detail, etaSec);
                }
            }, cancel);
        }
        long loraMergeMs = (useFastDit || useLoraOverlay) ? Math.round((System.nanoTime() - loraMerge0) / 1e6) : 0L;
        if (staged) {
            if (baseSteps > 0) {
                baseW8File = store.ditW8File(ckptId, baseVariant);
                if (tailSteps > 0) {
                    tailW8File = baseVariant.equals(tailVariant)
                            ? baseW8File : store.ditW8File(ckptId, tailVariant);
                }
            } else if (tailSteps > 0) {
                tailW8File = store.ditW8File(ckptId, tailVariant);
            }
        }

        int steps = staged ? (baseSteps + tailSteps) : (req.steps > 0 ? req.steps : 12);
        String accel = req.accel == null ? "full" : req.accel;
        float cfg = req.cfg > 0.0f ? req.cfg : 3.0f;
        float baseCfg = staged ? (req.baseCfg > 0.0f ? req.baseCfg : cfg) : 0.0f;
        float tailCfg = staged ? (req.tailCfg > 0.0f ? req.tailCfg : 1.0f) : 1.0f;
        boolean needNeg;
        if (staged) {
            needNeg = (baseSteps > 0 && Math.abs(baseCfg - 1.0f) > 1e-4f)
                    || (tailSteps > 0 && Math.abs(tailCfg - 1.0f) > 1e-4f);
        } else {
            needNeg = !"turbo".equals(accel) && Math.abs(cfg - 1.0f) > 1e-4f;
        }
        int hLat = req.height / 16;
        int wLat = req.width / 16;
        int hw = hLat * wLat;
        int sCap = store.tierSeqCap(tier);
        int actualSeq = hw + TEXT_LEN;
        if (actualSeq > sCap) {
            throw new IOException("目标分辨率超出档位容量：" + actualSeq + " > " + sCap);
        }

        long tok0 = System.nanoTime();
        long tokMs = 0L;
        long embMs = 0L;
        long teMs = 0L;
        int posValid;
        int negValid;
        float[] posEmb;
        float[] negEmb;
        JSONArray teChunksTrace = new JSONArray();
        JSONObject tensorStatsObj = new JSONObject();
        String teKey = staged
                ? CompiledStore.teQuantFor(quant) + "\0" + (needNeg ? "1" : "0") + "\0staged\0"
                        + baseSteps + "\0" + tailSteps + "\0" + baseCfg + "\0" + tailCfg + "\0"
                        + (req.prompt == null ? "" : req.prompt) + "\0"
                        + (req.negativePrompt == null ? "" : req.negativePrompt)
                : CompiledStore.teQuantFor(quant) + "\0" + (needNeg ? "1" : "0") + "\0"
                        + (req.prompt == null ? "" : req.prompt) + "\0"
                        + (req.negativePrompt == null ? "" : req.negativePrompt);
        String openW8Path = null;
        if (useFastDit) {
            if (staged) {
                File openW8File = baseSteps > 0 ? baseW8File : tailW8File;
                if (openW8File == null) {
                    throw new IOException("staged 缺少 W8 权重路径");
                }
                openW8Path = openW8File.getAbsolutePath();
                store.markDitW8InUse(openW8Path, true);
                if (tailW8File != null) {
                    store.markDitW8InUse(tailW8File.getAbsolutePath(), true);
                }
                w8MarkedInUse = true;
            } else {
                openW8Path = store.ditW8File(ckptId, currentVariant).getAbsolutePath();
            }
        }
        TeCacheEntry teHit = getTeCache(teKey);
        final boolean teCacheHit = teHit != null;
        if (teCacheHit) {
            posEmb = teHit.posEmb;
            posValid = teHit.posValid;
            negEmb = teHit.negEmb;
            negValid = teHit.negValid;
            emit(listener, "text_encoder", 26, "命中提示词编码缓存", 0L);
            emitLog(logBuf, listener, "TE cache hit posValid=" + posValid + (needNeg ? (" negValid=" + negValid) : ""));
        } else {
            samplerPhase[0] = "tokenize";
            checkCancel(cancel);
            emit(listener, "tokenize", 4, "正在分词处理提示词", 0L);
            int[] posIds;
            int[] negIds = null;
            ByteLevelBpe bpe = getTokenizer(store.tokenizerFile());
            posIds = bpe.encodeMossPrompt(req.prompt, TEXT_LEN);
            if (needNeg) {
                negIds = bpe.encodeMossPrompt(req.negativePrompt, TEXT_LEN);
            }
            tokMs = Math.round((System.nanoTime() - tok0) / 1e6);
            posValid = Math.min(posIds.length, TEXT_LEN);
            negValid = needNeg ? Math.min(negIds.length, TEXT_LEN) : 0;
            if (req.trace) {
                tensorStatsObj.put("pos_tokens", posIds.length);
                tensorStatsObj.put("pos_valid", posValid);
                tensorStatsObj.put("neg_tokens", needNeg ? negIds.length : 0);
                tensorStatsObj.put("neg_valid", negValid);
            }
            emitLog(logBuf, listener, "tokens pos=" + posIds.length + " (used " + posValid + ")"
                    + (needNeg ? (" neg=" + negIds.length + " (used " + negValid + ")") : ""));

            if (useFastDit && openW8Path != null) {
                NativeFastDit.nativeResetCancel();
                fastDitPrepThread = startFastDitPrepare(openW8Path, hw, Math.max(posValid, negValid), fastDitHandleBox, fastDitPrepErr);
            }

            long te0 = System.nanoTime();
            samplerPhase[0] = "text_encoder";
            emit(listener, "text_encoder", 6, "正在编码提示词 (Vulkan)", 0L);
            long emb0 = System.nanoTime();
            File embedFile = store.teEmbedFile(quant);
            posEmb = HadConvRot.lookupEmbedRows(embedFile, posIds, TEXT_LEN, TE_HIDDEN, 0);
            negEmb = needNeg ? HadConvRot.lookupEmbedRows(embedFile, negIds, TEXT_LEN, TE_HIDDEN, 0) : null;
            embMs = Math.round((System.nanoTime() - emb0) / 1e6);

            long[] teShape = new long[]{1, TEXT_LEN, TE_HIDDEN};
            int[] dim3Te = defaultDimOrder(3);
            FloatBuffer tePosBuf = Tensor.allocateFloatBuffer(TEXT_LEN * TE_HIDDEN);
            tePosBuf.put(posEmb);
            tePosBuf.rewind();
            FloatBuffer teNegBuf = needNeg ? Tensor.allocateFloatBuffer(TEXT_LEN * TE_HIDDEN) : null;
            if (needNeg) {
                teNegBuf.put(negEmb);
                teNegBuf.rewind();
            }
            EValue posEv = EValue.from(Tensor.fromBlob(tePosBuf, teShape, dim3Te));
            EValue negEv = needNeg ? EValue.from(Tensor.fromBlob(teNegBuf, teShape, dim3Te)) : null;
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
                    EValue[] pOut = mod.forward(posEv);
                    copyTensorToFloatBuffer(pOut[0].toTensor(), tePosBuf);
                    if (req.trace) {
                        tensorStatsObj.put("te_c" + i + "_pos", tensorStats(tePosBuf, posValid * TE_HIDDEN));
                    }
                    if (needNeg) {
                        EValue[] nOut = mod.forward(negEv);
                        copyTensorToFloatBuffer(nOut[0].toTensor(), teNegBuf);
                    }
                    if (i == 0) {
                        appendModuleLogs(logBuf, "qwen35_c0", mod);
                    }
                } finally {
                    long tfNanos = System.nanoTime() - tf0;
                    reportAdpf(adpfSession, tfNanos);
                    long tfMs = Math.round(tfNanos / 1e6);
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
            tePosBuf.rewind();
            tePosBuf.get(posEmb);
            if (req.trace) {
                tensorStatsObj.put("pos_emb_valid", tensorStats(posEmb, posValid * TE_HIDDEN));
                tensorStatsObj.put("pos_emb_all", tensorStats(posEmb, TEXT_LEN * TE_HIDDEN));
            }
            if (needNeg) {
                teNegBuf.rewind();
                teNegBuf.get(negEmb);
                if (req.trace) {
                    tensorStatsObj.put("neg_emb_valid", tensorStats(negEmb, negValid * TE_HIDDEN));
                }
            }
            putTeCache(teKey, new TeCacheEntry(posEmb, posValid, negEmb, negValid));
            teMs = Math.round((System.nanoTime() - te0) / 1e6);
            emitLog(logBuf, listener, "TE done in " + teMs + " ms, memAvailKb=" + readProcKb("/proc/meminfo", "MemAvailable:"));
        }

        long dit0 = System.nanoTime();
        MossScheduler.Schedule sched = MossScheduler.build(steps, NUM_TRAIN_TIMESTEPS, SHIFT, TRAINING_SHIFT);
        int numSteps = sched.timesteps.length;
        int latSize = LATENT_CH * hw;
        float[] latents = MossScheduler.initialNoise(latSize, req.seed);
        float[] rawPosRope = MossScheduler.buildMossRope(hLat, wLat, TEXT_LEN, posValid, HEAD_DIM, 10000.0);
        float[] txtRope = MossScheduler.sliceTextRope(rawPosRope, hw, TEXT_LEN, HEAD_DIM);
        float[] paddedPosRope = new float[sCap * HEAD_DIM];
        System.arraycopy(rawPosRope, 0, paddedPosRope, 0, Math.min(rawPosRope.length, paddedPosRope.length));
        float[] paddedNegRope = null;
        if (needNeg) {
            float[] rawNegRope = MossScheduler.buildMossRope(hLat, wLat, TEXT_LEN, negValid, HEAD_DIM, 10000.0);
            paddedNegRope = new float[sCap * HEAD_DIM];
            System.arraycopy(rawNegRope, 0, paddedNegRope, 0, Math.min(rawNegRope.length, paddedNegRope.length));
        }
        byte[] posMask = buildPaddedAttnMask(hw, TEXT_LEN, posValid, sCap);
        byte[] posTxtMask = MossScheduler.buildAttnMask(0, TEXT_LEN, posValid);
        byte[] negMask = needNeg ? buildPaddedAttnMask(hw, TEXT_LEN, negValid, sCap) : null;
        byte[] negTxtMask = needNeg ? MossScheduler.buildAttnMask(0, TEXT_LEN, negValid) : null;

        long availKbBeforeDit = readProcKb("/proc/meminfo", "MemAvailable:");
        long ditTotalBytes = store.ditStemFile(ckptId, quant).length() + store.ditHeadFile(ckptId, quant).length();
        for (int i = 0; i < 5; i++) {
            ditTotalBytes += store.ditChunkFile(ckptId, quant, i).length();
        }
        long estResidentMb = 4900L + ((long) sCap * 1150L) / 1000L;
        long availMbBeforeDit = availKbBeforeDit > 0 ? (availKbBeforeDit / 1024L) : -1L;
        if (availMbBeforeDit > 0 && availMbBeforeDit < 3000L) {
            releaseVaeModules();
        }
        boolean keepResident = req.keepDitResident
                && sCap <= 1536
                && (availMbBeforeDit <= 0 || availMbBeforeDit > estResidentMb + 1200L);
        emitLog(logBuf, listener, "DiT mode=" + (keepResident ? "resident" : "stream")
                + " ditBytes=" + ditTotalBytes + " estResMb=" + estResidentMb
                + " memAvailKb=" + availKbBeforeDit
                + " steps=" + numSteps + " sCap=" + sCap);

        EValue posRopeEval = EValue.from(makeFloatTensor(paddedPosRope, new long[]{1, sCap, HEAD_DIM}));
        EValue negRopeEval = needNeg ? EValue.from(makeFloatTensor(paddedNegRope, new long[]{1, sCap, HEAD_DIM})) : null;
        EValue txtRopeEval = EValue.from(makeFloatTensor(txtRope, new long[]{1, TEXT_LEN, HEAD_DIM}));
        EValue posEmbEval = EValue.from(makeFloatTensor(posEmb, new long[]{1, TEXT_LEN, TE_HIDDEN}));
        EValue negEmbEval = needNeg ? EValue.from(makeFloatTensor(negEmb, new long[]{1, TEXT_LEN, TE_HIDDEN})) : null;
        EValue posMaskEval = EValue.from(makeBoolTensor(posMask, new long[]{1, 1, 1, sCap}));
        EValue posTxtMaskEval = EValue.from(makeBoolTensor(posTxtMask, new long[]{1, 1, 1, TEXT_LEN}));
        EValue negMaskEval = needNeg ? EValue.from(makeBoolTensor(negMask, new long[]{1, 1, 1, sCap})) : null;
        EValue negTxtMaskEval = needNeg ? EValue.from(makeBoolTensor(negTxtMask, new long[]{1, 1, 1, TEXT_LEN})) : null;
        NativeFloatBuf xMemC = allocNativeFloatBuf(sCap * DIM);
        NativeFloatBuf xMemU = (!useFastDit && needNeg) ? allocNativeFloatBuf(sCap * DIM) : null;
        FloatBuffer xBufC = xMemC.floats;
        FloatBuffer xBufU = xMemU != null ? xMemU.floats : null;
        FloatBuffer modBufC = Tensor.allocateFloatBuffer(6 * DIM);
        FloatBuffer hmodBufC = Tensor.allocateFloatBuffer(2 * DIM);
        FloatBuffer modBufU = needNeg ? Tensor.allocateFloatBuffer(6 * DIM) : null;
        FloatBuffer hmodBufU = needNeg ? Tensor.allocateFloatBuffer(2 * DIM) : null;
        FloatBuffer videoBuf = xMemC.prefixSlice(hw * DIM);
        FloatBuffer videoBufU = xMemU != null ? xMemU.prefixSlice(hw * DIM) : null;
        long[] seqShape = new long[]{1, sCap, DIM};
        long[] vidShape = new long[]{1, hw, DIM};
        long[] modShape = new long[]{1, 6, DIM};
        long[] hmodShape = new long[]{1, 2, DIM};
        int[] dim3 = defaultDimOrder(3);
        EValue xEvalC = EValue.from(Tensor.fromBlob(xBufC, seqShape, dim3));
        EValue xEvalU = xBufU != null ? EValue.from(Tensor.fromBlob(xBufU, seqShape, dim3)) : null;
        EValue modEvalC = EValue.from(Tensor.fromBlob(modBufC, modShape, dim3));
        EValue hmodEvalC = EValue.from(Tensor.fromBlob(hmodBufC, hmodShape, dim3));
        EValue modEvalU = needNeg ? EValue.from(Tensor.fromBlob(modBufU, modShape, dim3)) : null;
        EValue hmodEvalU = needNeg ? EValue.from(Tensor.fromBlob(hmodBufU, hmodShape, dim3)) : null;
        EValue videoEval = EValue.from(Tensor.fromBlob(videoBuf, vidShape, dim3));
        EValue videoEvalU = videoBufU != null ? EValue.from(Tensor.fromBlob(videoBufU, vidShape, dim3)) : null;

        Module stemMod = null;
        Module headMod = null;
        List<Module> chunkMods = new ArrayList<Module>();
        long fastDitHandle = 0L;
        int lowMemStrikes = 0;
        int hUnpEst = hLat * 2;
        int wUnpEst = wLat * 2;
        int estVaeTiles = Flux2VaeTile.computeStarts(hUnpEst, VAE_TILE_UNP, VAE_STRIDE_UNP).length
                * Flux2VaeTile.computeStarts(wUnpEst, VAE_TILE_UNP, VAE_STRIDE_UNP).length;
        double estVaeSec = Math.max(3.0, estVaeTiles * 0.30);
        int activePassesDone = 0;
        long activePassSumMs = 0L;
        boolean hasWarmPasses = false;
        long ditLoadMs = 0L;
        long ditForwardSumMs = 0L;
        long ditLoadSumMs = 0L;
        long ditCopySumMs = 0L;
        long w8SwitchMs = 0L;
        JSONArray ditStepsTrace = new JSONArray();
        try {
            if (useFastDit) {
                samplerPhase[0] = "dit_load";
                long dl0 = System.nanoTime();
                emit(listener, "dit_load", 28, staged ? "正在加载 DiT (NPU W8 分步)" : "正在加载 DiT (NPU W8 加速)", 0L);
                if (fastDitPrepThread != null) {
                    fastDitPrepThread.join();
                    fastDitPrepThread = null;
                    checkCancel(cancel);
                    if (fastDitPrepErr[0] != null && !fastDitPrepErr[0].isEmpty()) {
                        throw new IOException(fastDitPrepErr[0]);
                    }
                    fastDitHandle = fastDitHandleBox[0];
                    fastDitHandleBox[0] = 0L;
                }
                if (fastDitHandle <= 0L) {
                    NativeFastDit.nativeResetCancel();
                    fastDitHandle = NativeFastDit.nativeOpen(openW8Path);
                }
                if (fastDitHandle <= 0L) {
                    throw new IOException("NPU FastDiT 打开失败");
                }
                Module[] cachedMods = acquireFastDitModules(ckptId, quant, logBuf);
                stemMod = cachedMods[0];
                headMod = cachedMods[1];
                ditLoadMs = Math.round((System.nanoTime() - dl0) / 1e6);
                ditLoadSumMs += ditLoadMs;
            } else if (keepResident) {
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
            float[] prevPred = null;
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
                long switchMsStep = 0L;
                if (staged && fastDitHandle > 0L && baseSteps > 0 && si == baseSteps && tailSteps > 0
                        && baseW8File != null && tailW8File != null
                        && !tailW8File.getAbsolutePath().equals(baseW8File.getAbsolutePath())) {
                    long sw0 = System.nanoTime();
                    String swRes = NativeFastDit.nativeSwitchWeights(fastDitHandle, tailW8File.getAbsolutePath());
                    switchMsStep = Math.round((System.nanoTime() - sw0) / 1e6);
                    w8SwitchMs += switchMsStep;
                    if (swRes == null || !"OK".equals(swRes)) {
                        throw new IOException("NPU FastDiT 切换权重失败：" + swRes);
                    }
                    emitLog(logBuf, listener, "switch weights base to tail " + switchMsStep + "ms");
                }
                boolean baseStage = staged && si < baseSteps;
                String stageName = staged ? (baseStage ? "base" : "tail") : null;
                boolean stepCfg;
                float stepCfgValue;
                if (staged) {
                    stepCfgValue = baseStage ? baseCfg : tailCfg;
                    stepCfg = needNeg && Math.abs(stepCfgValue - 1.0f) > 1e-4f;
                } else {
                    stepCfg = isStepCfg(accel, needNeg, si, numSteps);
                    stepCfgValue = cfg;
                }
                boolean reuseStep = !staged
                        && isReuseStep(accel, useFastDit, useLoraOverlay, stepCfg, si, numSteps)
                        && prevPred != null;
                long step0 = System.nanoTime();
                int pct = 30 + (int) ((si * 58.0) / Math.max(1, numSteps));
                long etaSec = 0L;
                if (activePassesDone > 0) {
                    double avgPassSec = (activePassSumMs / (double) activePassesDone) / 1000.0;
                    int remPasses = staged
                            ? remainingStagedPasses(baseSteps, tailSteps, baseCfg, tailCfg, si, numSteps)
                            : remainingActivePasses(accel, needNeg, useFastDit, useLoraOverlay, si, numSteps);
                    etaSec = Math.max(1L, Math.round(remPasses * avgPassSec + estVaeSec));
                }
                String stageTag = staged ? (" [" + stageName + "]") : "";
                String cfgTag = staged
                        ? (stepCfg ? " (CFG " + stepCfgValue + ")" : " (单路 " + stepCfgValue + ")")
                        : (stepCfg ? " (CFG)" : " (单路)");
                emit(listener, "denoise", pct, "去噪步 " + (si + 1) + "/" + numSteps + stageTag
                        + (reuseStep ? " (缓存复用)" : cfgTag), etaSec);
                float tVal = sched.timesteps[si];
                DitPassStats condStats = new DitPassStats();
                DitPassStats uncondStats = stepCfg ? new DitPassStats() : null;
                float[] pred;
                if (reuseStep) {
                    pred = prevPred;
                } else {
                    pred = runDitStep(
                            ckptId, quant, useLoraOverlay, fastDitHandle, stemMod, chunkMods, headMod,
                            keepResident || useFastDit,
                            latents, hLat, wLat, sCap, posValid, negValid, tVal, stepCfg, stepCfgValue,
                            posEmbEval, negEmbEval, posRopeEval, negRopeEval, txtRopeEval,
                            paddedPosRope, paddedNegRope,
                            posMaskEval, posTxtMaskEval, negMaskEval, negTxtMaskEval,
                            xBufC, xBufU, modBufC, hmodBufC, modBufU, hmodBufU,
                            xEvalC, xEvalU, modEvalC, hmodEvalC, modEvalU, hmodEvalU, videoEval, videoEvalU,
                            cancel, logBuf, si == 0, condStats, uncondStats, adpfSession,
                            (req.trace && si == 0) ? tensorStatsObj : null);
                    prevPred = pred;
                }
                ditLoadSumMs += condStats.loadMs;
                ditCopySumMs += condStats.copyMs;
                ditForwardSumMs += condStats.forwardMs;
                if (uncondStats != null) {
                    ditLoadSumMs += uncondStats.loadMs;
                    ditCopySumMs += uncondStats.copyMs;
                    ditForwardSumMs += uncondStats.forwardMs;
                }
                float dt = sched.sigmas[si + 1] - sched.sigmas[si];
                for (int k = 0; k < latSize; k++) {
                    latents[k] += dt * pred[k];
                }
                if (req.trace && si == 0) {
                    tensorStatsObj.put("latents_step1", tensorStats(latents, latSize));
                }
                long stepMs = Math.round((System.nanoTime() - step0) / 1e6);
                if (!reuseStep) {
                    int stepPasses = stepCfg ? 2 : 1;
                    long stepPoolsMs = condStats.poolsMs + (uncondStats != null ? uncondStats.poolsMs : 0L);
                    long stepPureMs = condStats.purePassMs + (uncondStats != null ? uncondStats.purePassMs : 0L);
                    long etaStepMs = computeEtaStepMs(si, stepMs, stepPoolsMs, stepPureMs, stepPasses, useFastDit);
                    if (si > 0 && !hasWarmPasses) {
                        activePassesDone = 0;
                        activePassSumMs = 0L;
                        hasWarmPasses = true;
                    }
                    activePassesDone += stepPasses;
                    activePassSumMs += etaStepMs;
                }
                JSONObject stObj = new JSONObject();
                stObj.put("step", si + 1);
                stObj.put("t", tVal);
                stObj.put("cfg", stepCfg);
                if (staged) {
                    stObj.put("stage", stageName);
                    stObj.put("cfg_value", stepCfgValue);
                    stObj.put("switch_ms", switchMsStep);
                }
                stObj.put("reused", reuseStep);
                stObj.put("total_ms", stepMs);
                stObj.put("cond_chunks", condStats.chunks);
                if (uncondStats != null) {
                    stObj.put("uncond_chunks", uncondStats.chunks);
                }
                ditStepsTrace.put(stObj);
                emitLog(logBuf, listener, "step " + (si + 1) + "/" + numSteps + " t=" + tVal + " cfg=" + stepCfg
                        + (staged ? (" stage=" + stageName + " cfg_value=" + stepCfgValue + " switch_ms=" + switchMsStep) : "")
                        + (reuseStep ? " reused" : "") + " " + stepMs + "ms");
            }
        } finally {
            if (fastDitHandle > 0L) {
                NativeFastDit.nativeClose(fastDitHandle);
                fastDitHandle = 0L;
            }
            if (!useFastDit) {
                safeDestroy(stemMod);
                safeDestroy(headMod);
            }
            for (int i = 0; i < chunkMods.size(); i++) {
                safeDestroy(chunkMods.get(i));
            }
            chunkMods.clear();
            xEvalC = null;
            xEvalU = null;
            videoEval = null;
            videoEvalU = null;
            xBufC = null;
            xBufU = null;
            videoBuf = null;
            videoBufU = null;
            xMemC.release();
            if (xMemU != null) {
                xMemU.release();
            }
            if (w8MarkedInUse && staged) {
                if (baseW8File != null) {
                    store.markDitW8InUse(baseW8File.getAbsolutePath(), false);
                }
                if (tailW8File != null) {
                    store.markDitW8InUse(tailW8File.getAbsolutePath(), false);
                }
                w8MarkedInUse = false;
            }
        }
        long ditMs = Math.round((System.nanoTime() - dit0) / 1e6);

        long vae0 = System.nanoTime();
        samplerPhase[0] = "vae";
        checkCancel(cancel);
        emit(listener, "vae", 90, "正在解码图像 (Flux.2 VAE)", Math.max(2L, Math.round(estVaeSec)));
        float[][] bn = CompiledStore.loadVaeBn(store.vaeBnFile());
        float[] zUnp = Flux2VaeTile.denormAndUnpatchify(latents, hLat, wLat, bn[0], bn[1], VAE_BN_EPS);
        int hUnp = hLat * 2;
        int wUnp = wLat * 2;
        int[] ys = Flux2VaeTile.computeStarts(hUnp, VAE_TILE_UNP, VAE_STRIDE_UNP);
        int[] xs = Flux2VaeTile.computeStarts(wUnp, VAE_TILE_UNP, VAE_STRIDE_UNP);
        float[] rgbAcc = new float[3 * req.height * req.width];
        float[] wAcc = new float[req.height * req.width];

        final Module[] vaeMods = acquireVaeModules(logBuf);
        final int totalTiles = ys.length * xs.length;
        final float[][] tileResults = new float[totalTiles][];
        final Object accLock = new Object();
        final Throwable[] workerError = new Throwable[1];
        final AtomicInteger nextTile = new AtomicInteger(0);
        final int workerCount = Math.min(VAE_WORKERS, Math.max(1, totalTiles));
        final long[] tileShape = new long[]{1, 32, VAE_TILE_UNP, VAE_TILE_UNP};
        final int[] tileDim4 = defaultDimOrder(4);
        final int tileFloats = 32 * VAE_TILE_UNP * VAE_TILE_UNP;
        Thread[] workers = new Thread[workerCount];
        for (int w = 0; w < workerCount; w++) {
            final Module mod = vaeMods[w];
            workers[w] = new Thread(new Runnable() {
                @Override
                public void run() {
                    FloatBuffer inBuf = Tensor.allocateFloatBuffer(tileFloats);
                    EValue inEv = EValue.from(Tensor.fromBlob(inBuf, tileShape, tileDim4));
                    while (true) {
                        if (cancel != null && cancel.get()) {
                            synchronized (accLock) {
                                accLock.notifyAll();
                            }
                            return;
                        }
                        synchronized (accLock) {
                            if (workerError[0] != null) {
                                return;
                            }
                        }
                        int tidx = nextTile.getAndIncrement();
                        if (tidx >= totalTiles) {
                            return;
                        }
                        int yi = tidx / xs.length;
                        int xi = tidx % xs.length;
                        try {
                            float[] tileIn = Flux2VaeTile.extractTile(zUnp, hUnp, wUnp, ys[yi], xs[xi], VAE_TILE_UNP);
                            inBuf.clear();
                            inBuf.put(tileIn);
                            inBuf.rewind();
                            EValue[] out = mod.forward(inEv);
                            float[] decoded = tensorToFloatArray(out[0].toTensor());
                            synchronized (accLock) {
                                tileResults[tidx] = decoded;
                                accLock.notifyAll();
                            }
                        } catch (Throwable t) {
                            synchronized (accLock) {
                                if (workerError[0] == null) {
                                    workerError[0] = t;
                                }
                                accLock.notifyAll();
                            }
                            return;
                        }
                    }
                }
            });
            workers[w].start();
        }
        try {
            int doneTiles = 0;
            for (int tidx = 0; tidx < totalTiles; tidx++) {
                float[] decoded;
                synchronized (accLock) {
                    while (tileResults[tidx] == null && workerError[0] == null && (cancel == null || !cancel.get())) {
                        accLock.wait(200L);
                    }
                    if (workerError[0] != null) {
                        throw new RuntimeException(workerError[0]);
                    }
                    checkCancel(cancel);
                    decoded = tileResults[tidx];
                    tileResults[tidx] = null;
                }
                int yi = tidx / xs.length;
                int xi = tidx % xs.length;
                int y0 = ys[yi];
                int x0 = xs[xi];
                float[] wt = Flux2VaeTile.buildFeatherWeights(
                        VAE_TILE_PX, VAE_OVERLAP_PX, yi > 0, yi < ys.length - 1, xi > 0, xi < xs.length - 1);
                Flux2VaeTile.accumulateTile(rgbAcc, wAcc, req.height, req.width, decoded, VAE_TILE_PX, y0 * 8, x0 * 8, wt);
                doneTiles++;
                if ((doneTiles & 1) == 0 || doneTiles == totalTiles) {
                    long vaeElapsedMs = Math.round((System.nanoTime() - vae0) / 1e6);
                    long vaeEtaSec = (doneTiles > 0 && doneTiles < totalTiles)
                            ? Math.max(1L, Math.round((vaeElapsedMs / (double) doneTiles) * (totalTiles - doneTiles) / 1000.0))
                            : 1L;
                    emit(listener, "vae", 90 + (int) ((doneTiles * 8.0) / Math.max(1, totalTiles)),
                            "VAE 解码分块 " + doneTiles + "/" + totalTiles, vaeEtaSec);
                }
            }
            if (vaeMods[0] != null) {
                appendModuleLogs(logBuf, "flux2_vae", vaeMods[0]);
            }
        } finally {
            for (int w = 0; w < workerCount; w++) {
                try {
                    workers[w].join();
                } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                }
            }
            long availAfterVaeKb = readProcKb("/proc/meminfo", "MemAvailable:");
            if (availAfterVaeKb > 0 && availAfterVaeKb < 3000L * 1024L) {
                releaseVaeModules();
            }
        }

        int[] argb = Flux2VaeTile.finalizeArgb(rgbAcc, wAcc, req.height, req.width);
        boolean basicHealthy = Flux2VaeTile.checkPixelHealth(argb);
        boolean fullHealthy = basicHealthy && !PictureCheck.looksWrong(argb, req.width, req.height);
        Bitmap bmp = Bitmap.createBitmap(argb, req.width, req.height, Bitmap.Config.ARGB_8888);
        ByteArrayOutputStream pngOut = new ByteArrayOutputStream();
        bmp.compress(Bitmap.CompressFormat.PNG, 100, pngOut);
        bmp.recycle();
        byte[] pngBytes = pngOut.toByteArray();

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
        cfgObj.put("engine", useFastDit ? "nnapi_fast_dit" : "vulkan");
        cfgObj.put("quant", quant);
        cfgObj.put("tier", tier);
        cfgObj.put("aspect", req.aspect);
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
        cfgObj.put("staged", staged);
        cfgObj.put("base_steps", baseSteps);
        cfgObj.put("tail_steps", tailSteps);
        cfgObj.put("base_cfg", baseCfg);
        cfgObj.put("tail_cfg", tailCfg);
        if (staged) {
            JSONArray tailNames = new JSONArray();
            for (int i = 0; i < tailLoras.size(); i++) {
                tailNames.put(tailLoras.get(i).name);
            }
            cfgObj.put("tail_lora_names", tailNames);
            cfgObj.put("w8_base_variant", baseSteps > 0 ? baseVariant : "");
            cfgObj.put("w8_tail_variant", baseSteps > 0 ? (tailSteps > 0 ? tailVariant : "") : currentVariant);
            if (baseW8File != null) {
                cfgObj.put("w8_base_path", baseW8File.getAbsolutePath());
                cfgObj.put("w8_base_bytes", baseW8File.length());
                cfgObj.put("w8_base_sig", store.ditW8SignatureFor(ckptId, new ArrayList<CompiledStore.LoraItem>()));
            }
            if (tailW8File != null) {
                cfgObj.put("w8_tail_path", tailW8File.getAbsolutePath());
                cfgObj.put("w8_tail_bytes", tailW8File.length());
                cfgObj.put("w8_tail_sig", store.ditW8SignatureFor(ckptId, tailLoras));
            }
        }
        traceObj.put("config", cfgObj);
        JSONObject phObj = new JSONObject();
        phObj.put("repack_ms", repackMs);
        phObj.put("lora_merge_ms", loraMergeMs);
        phObj.put("tokenize_ms", tokMs);
        phObj.put("embed_ms", embMs);
        phObj.put("te_cache_hit", teCacheHit);
        phObj.put("te_chunks", teChunksTrace);
        phObj.put("dit_load_ms", ditLoadMs);
        phObj.put("dit_steps", ditStepsTrace);
        phObj.put("vae_total_ms", vaeMs);
        if (staged) {
            phObj.put("w8_switch_ms", w8SwitchMs);
        }
        traceObj.put("phases", phObj);
        traceObj.put("tensor_stats", tensorStatsObj);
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
        if (staged) {
            sumObj.put("w8_switch_ms", w8SwitchMs);
        }
        traceObj.put("summary", sumObj);
        String traceJson;
        synchronized (telemetrySeries) {
            traceObj.put("telemetry_series", telemetrySeries);
            traceJson = traceObj.toString();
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
        res.traceJson = traceJson;
        return res;
        } finally {
            if (fastDitPrepThread != null) {
                try {
                    fastDitPrepThread.join();
                } catch (InterruptedException ignored) {
                    Thread.currentThread().interrupt();
                }
                fastDitPrepThread = null;
            }
            if (fastDitHandleBox[0] > 0L) {
                NativeFastDit.nativeClose(fastDitHandleBox[0]);
                fastDitHandleBox[0] = 0L;
            }
            if (w8MarkedInUse) {
                if (baseW8File != null) {
                    store.markDitW8InUse(baseW8File.getAbsolutePath(), false);
                }
                if (tailW8File != null) {
                    store.markDitW8InUse(tailW8File.getAbsolutePath(), false);
                }
                w8MarkedInUse = false;
            }
            closeAdpfSession(adpfSession);
            if (prioBoosted) {
                try {
                    android.os.Process.setThreadPriority(prevThreadPrio);
                } catch (Throwable ignored) {
                }
            }
            samplerStop.set(true);
            if (samplerThread != null) {
                samplerThread.interrupt();
            }
        }
    }

    private float[] runDitStep(
            String ckptId,
            String quant,
            boolean useLoraOverlay,
            long fastDitHandle,
            Module resStem,
            List<Module> resChunks,
            Module resHead,
            boolean keepResident,
            float[] latents,
            int hLat,
            int wLat,
            int sCap,
            int posValid,
            int negValid,
            float tVal,
            boolean stepCfg,
            float cfg,
            EValue posEmbEval,
            EValue negEmbEval,
            EValue posRopeEval,
            EValue negRopeEval,
            EValue txtRopeEval,
            float[] paddedPosRope,
            float[] paddedNegRope,
            EValue posMaskEval,
            EValue posTxtMaskEval,
            EValue negMaskEval,
            EValue negTxtMaskEval,
            FloatBuffer xBufC,
            FloatBuffer xBufU,
            FloatBuffer modBufC,
            FloatBuffer hmodBufC,
            FloatBuffer modBufU,
            FloatBuffer hmodBufU,
            EValue xEvalC,
            EValue xEvalU,
            EValue modEvalC,
            EValue hmodEvalC,
            EValue modEvalU,
            EValue hmodEvalU,
            EValue videoEval,
            EValue videoEvalU,
            AtomicBoolean cancel,
            StringBuilder logBuf,
            boolean captureLogs,
            DitPassStats condStats,
            DitPassStats uncondStats,
            Object adpfSession,
            JSONObject diagStats) throws Exception {
        int hw = hLat * wLat;
        int actualSeq = hw + TEXT_LEN;
        int actualFloats = actualSeq * DIM;
        int totalFloats = sCap * DIM;

        EValue latEval = EValue.from(makeFloatTensor(latents, new long[]{1, LATENT_CH, hLat, wLat}));
        EValue tEval = EValue.from(makeFloatTensor(new float[]{tVal}, new long[]{1}));

        float[] predC;
        float[] predU = null;

        if (fastDitHandle > 0L) {
            Module stem = keepResident ? resStem : loadVulkanModule(store.ditStemFile(ckptId, quant), "moss_stem", captureLogs ? logBuf : null);
            Module head = keepResident ? resHead : loadVulkanModule(store.ditHeadFile(ckptId, quant), "moss_head", null);
            try {
                EValue[] sOutC = stem.forward(latEval, tEval, posEmbEval, txtRopeEval, posTxtMaskEval);
                fillPaddedBuffer(sOutC[0].toTensor(), xBufC, actualFloats, totalFloats);
                copyTensorToFloatBuffer(sOutC[1].toTensor(), modBufC);
                copyTensorToFloatBuffer(sOutC[2].toTensor(), hmodBufC);
                if (diagStats != null) {
                    diagStats.put("stem_xC", tensorStats(xBufC, actualFloats));
                    diagStats.put("stem_modC", tensorStats(modBufC, 6 * DIM));
                    diagStats.put("stem_hmodC", tensorStats(hmodBufC, 2 * DIM));
                }
                if (captureLogs) {
                    appendModuleLogs(logBuf, "moss_stem", stem);
                }

                checkCancel(cancel);
                long f0 = System.nanoTime();
                String resC = NativeFastDit.nativeRunPass(fastDitHandle, xBufC, paddedPosRope, modBufC, hw, posValid, null);
                long fMsC = Math.round((System.nanoTime() - f0) / 1e6);
                checkCancel(cancel);
                if (resC == null || resC.startsWith("ERR:")) {
                    throw new IOException("NPU FastDiT 执行失败：" + resC);
                }
                if (logBuf != null) {
                    logBuf.append("fast_dit_c=").append(resC).append('\n');
                }
                if (diagStats != null) {
                    diagStats.put("dit_c4_xC", tensorStats(xBufC, actualFloats));
                }
                if (condStats != null) {
                    condStats.forwardMs += fMsC;
                    JSONObject cj = new JSONObject(resC);
                    condStats.poolsMs += Math.round(cj.optDouble("pools_ms", 0.0));
                    condStats.purePassMs += Math.round(cj.optDouble("pass_ms", 0.0));
                    cj.put("idx", 0);
                    cj.put("forward_ms", fMsC);
                    condStats.chunks.put(cj);
                }

                EValue[] hOutC = head.forward(videoEval, hmodEvalC);
                predC = tensorToFloatArray(hOutC[0].toTensor());
                if (diagStats != null) {
                    diagStats.put("predC", tensorStats(predC, predC.length));
                }

                if (stepCfg) {
                    EValue[] sOutU = stem.forward(latEval, tEval, negEmbEval, txtRopeEval, negTxtMaskEval);
                    fillPaddedBuffer(sOutU[0].toTensor(), xBufC, actualFloats, totalFloats);
                    copyTensorToFloatBuffer(sOutU[1].toTensor(), modBufU);
                    copyTensorToFloatBuffer(sOutU[2].toTensor(), hmodBufU);
                    if (diagStats != null) {
                        diagStats.put("stem_xU", tensorStats(xBufC, actualFloats));
                    }

                    checkCancel(cancel);
                    long u0 = System.nanoTime();
                    String resU = NativeFastDit.nativeRunPass(fastDitHandle, xBufC, paddedNegRope, modBufU, hw, negValid, null);
                    long fMsU = Math.round((System.nanoTime() - u0) / 1e6);
                    checkCancel(cancel);
                    if (resU == null || resU.startsWith("ERR:")) {
                        throw new IOException("NPU FastDiT Uncond 执行失败：" + resU);
                    }
                    if (uncondStats != null) {
                        uncondStats.forwardMs += fMsU;
                        JSONObject uj = new JSONObject(resU);
                        uncondStats.poolsMs += Math.round(uj.optDouble("pools_ms", 0.0));
                        uncondStats.purePassMs += Math.round(uj.optDouble("pass_ms", 0.0));
                        uj.put("idx", 0);
                        uj.put("forward_ms", fMsU);
                        uncondStats.chunks.put(uj);
                    }

                    EValue[] hOutU = head.forward(videoEval, hmodEvalU);
                    predU = tensorToFloatArray(hOutU[0].toTensor());
                    if (diagStats != null) {
                        diagStats.put("predU", tensorStats(predU, predU.length));
                    }
                }
                if (captureLogs) {
                    appendModuleLogs(logBuf, "moss_head", head);
                }
            } finally {
                if (!keepResident) {
                    safeDestroy(stem);
                    safeDestroy(head);
                }
            }
        } else {
            Module stem = keepResident ? resStem : loadVulkanModule(store.ditStemFile(ckptId, quant), "moss_stem", captureLogs ? logBuf : null);
            try {
                EValue[] sOutC = stem.forward(latEval, tEval, posEmbEval, txtRopeEval, posTxtMaskEval);
                fillPaddedBuffer(sOutC[0].toTensor(), xBufC, actualFloats, totalFloats);
                copyTensorToFloatBuffer(sOutC[1].toTensor(), modBufC);
                copyTensorToFloatBuffer(sOutC[2].toTensor(), hmodBufC);
                if (diagStats != null) {
                    diagStats.put("stem_xC", tensorStats(xBufC, actualFloats));
                    diagStats.put("stem_modC", tensorStats(modBufC, 6 * DIM));
                    diagStats.put("stem_hmodC", tensorStats(hmodBufC, 2 * DIM));
                }
                if (stepCfg) {
                    EValue[] sOutU = stem.forward(latEval, tEval, negEmbEval, txtRopeEval, negTxtMaskEval);
                    fillPaddedBuffer(sOutU[0].toTensor(), xBufU, actualFloats, totalFloats);
                    copyTensorToFloatBuffer(sOutU[1].toTensor(), modBufU);
                    copyTensorToFloatBuffer(sOutU[2].toTensor(), hmodBufU);
                    if (diagStats != null) {
                        diagStats.put("stem_xU", tensorStats(xBufU, actualFloats));
                    }
                }
                if (captureLogs) {
                    appendModuleLogs(logBuf, "moss_stem", stem);
                }
            } finally {
                if (!keepResident) {
                    safeDestroy(stem);
                }
            }

            for (int i = 0; i < 5; i++) {
                checkCancel(cancel);
                long cLoad0 = System.nanoTime();
                File cf = useLoraOverlay ? store.ditLoraChunkFile(ckptId, quant, i) : store.ditChunkFile(ckptId, quant, i);
                Module cm = keepResident ? resChunks.get(i) : loadVulkanModule(cf, "moss_c" + i, null);
                long cLoadMs = keepResident ? 0L : Math.round((System.nanoTime() - cLoad0) / 1e6);
                long cFwdMsC = 0L;
                long cCopyOutMsC = 0L;
                long cFwdMsU = 0L;
                long cCopyOutMsU = 0L;
                long cDesMs = 0L;
                boolean runU = stepCfg;
                try {
                    long cFwd0 = System.nanoTime();
                    EValue[] outC = cm.forward(xEvalC, posRopeEval, modEvalC, posMaskEval);
                    long cFwdNanosC = System.nanoTime() - cFwd0;
                    reportAdpf(adpfSession, cFwdNanosC);
                    cFwdMsC = Math.round(cFwdNanosC / 1e6);
                    long cOut0 = System.nanoTime();
                    copyTensorToFloatBuffer(outC[0].toTensor(), xBufC);
                    cCopyOutMsC = Math.round((System.nanoTime() - cOut0) / 1e6);
                    if (diagStats != null) {
                        diagStats.put("dit_c" + i + "_xC", tensorStats(xBufC, actualFloats));
                    }
                    if (captureLogs && i == 0) {
                        appendModuleLogs(logBuf, "moss_c0", cm);
                    }
                    if (runU) {
                        long uFwd0 = System.nanoTime();
                        EValue[] outU = cm.forward(xEvalU, negRopeEval, modEvalU, negMaskEval);
                        long uFwdNanos = System.nanoTime() - uFwd0;
                        reportAdpf(adpfSession, uFwdNanos);
                        cFwdMsU = Math.round(uFwdNanos / 1e6);
                        long uOut0 = System.nanoTime();
                        copyTensorToFloatBuffer(outU[0].toTensor(), xBufU);
                        cCopyOutMsU = Math.round((System.nanoTime() - uOut0) / 1e6);
                        if (diagStats != null) {
                            diagStats.put("dit_c" + i + "_xU", tensorStats(xBufU, actualFloats));
                        }
                    }
                } finally {
                    if (!keepResident) {
                        long cDes0 = System.nanoTime();
                        safeDestroy(cm);
                        cDesMs = Math.round((System.nanoTime() - cDes0) / 1e6);
                    }
                }
                if (condStats != null) {
                    condStats.loadMs += cLoadMs;
                    condStats.copyMs += cCopyOutMsC;
                    condStats.forwardMs += cFwdMsC;
                    condStats.destroyMs += cDesMs;
                    JSONObject cj = new JSONObject();
                    cj.put("idx", i);
                    cj.put("load_ms", cLoadMs);
                    cj.put("copy_in_ms", 0L);
                    cj.put("forward_ms", cFwdMsC);
                    cj.put("copy_out_ms", cCopyOutMsC);
                    cj.put("destroy_ms", cDesMs);
                    condStats.chunks.put(cj);
                }
                if (runU && uncondStats != null) {
                    uncondStats.copyMs += cCopyOutMsU;
                    uncondStats.forwardMs += cFwdMsU;
                    JSONObject uj = new JSONObject();
                    uj.put("idx", i);
                    uj.put("load_ms", 0L);
                    uj.put("copy_in_ms", 0L);
                    uj.put("forward_ms", cFwdMsU);
                    uj.put("copy_out_ms", cCopyOutMsU);
                    uj.put("destroy_ms", 0L);
                    uncondStats.chunks.put(uj);
                }
            }

            Module head = keepResident ? resHead : loadVulkanModule(store.ditHeadFile(ckptId, quant), "moss_head", null);
            try {
                EValue[] hOutC = head.forward(videoEval, hmodEvalC);
                predC = tensorToFloatArray(hOutC[0].toTensor());
                if (diagStats != null) {
                    diagStats.put("predC", tensorStats(predC, predC.length));
                }
                if (stepCfg) {
                    EValue[] hOutU = head.forward(videoEvalU, hmodEvalU);
                    predU = tensorToFloatArray(hOutU[0].toTensor());
                    if (diagStats != null) {
                        diagStats.put("predU", tensorStats(predU, predU.length));
                    }
                }
                if (captureLogs) {
                    appendModuleLogs(logBuf, "moss_head", head);
                }
            } finally {
                if (!keepResident) {
                    safeDestroy(head);
                }
            }
        }

        float[] predChw = new float[LATENT_CH * hw];
        if (stepCfg && predU != null) {
            for (int p = 0; p < hw; p++) {
                int srcBase = p * LATENT_CH;
                for (int ch = 0; ch < LATENT_CH; ch++) {
                    float uc = predU[srcBase + ch];
                    predChw[ch * hw + p] = uc + cfg * (predC[srcBase + ch] - uc);
                }
            }
        } else {
            for (int p = 0; p < hw; p++) {
                int srcBase = p * LATENT_CH;
                for (int ch = 0; ch < LATENT_CH; ch++) {
                    predChw[ch * hw + p] = predC[srcBase + ch];
                }
            }
        }
        return predChw;
    }

    private static JSONObject tensorStats(float[] arr, int count) {
        int n = Math.min(arr.length, Math.max(0, count));
        double sum = 0.0;
        double sq = 0.0;
        float mn = Float.POSITIVE_INFINITY;
        float mx = Float.NEGATIVE_INFINITY;
        int nans = 0;
        int infs = 0;
        int zeros = 0;
        int fin = 0;
        for (int i = 0; i < n; i++) {
            float v = arr[i];
            if (Float.isNaN(v)) {
                nans++;
            } else if (Float.isInfinite(v)) {
                infs++;
            } else {
                if (v == 0.0f) zeros++;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
                sum += v;
                sq += (double) v * (double) v;
                fin++;
            }
        }
        JSONObject o = new JSONObject();
        try {
            double mean = fin > 0 ? sum / fin : 0.0;
            double var = fin > 0 ? Math.max(0.0, sq / fin - mean * mean) : 0.0;
            o.put("n", n);
            o.put("nan", nans);
            o.put("inf", infs);
            o.put("zero", zeros);
            o.put("min", fin > 0 ? Math.round(mn * 10000.0) / 10000.0 : 0.0);
            o.put("max", fin > 0 ? Math.round(mx * 10000.0) / 10000.0 : 0.0);
            o.put("mean", Math.round(mean * 10000.0) / 10000.0);
            o.put("std", Math.round(Math.sqrt(var) * 10000.0) / 10000.0);
        } catch (Exception ignored) {
        }
        return o;
    }

    private static JSONObject tensorStats(FloatBuffer buf, int count) {
        int n = Math.min(buf.capacity(), Math.max(0, count));
        double sum = 0.0;
        double sq = 0.0;
        float mn = Float.POSITIVE_INFINITY;
        float mx = Float.NEGATIVE_INFINITY;
        int nans = 0;
        int infs = 0;
        int zeros = 0;
        int fin = 0;
        FloatBuffer view = buf.duplicate();
        view.position(0);
        view.limit(n);
        float[] chunk = new float[8192];
        int rem = n;
        while (rem > 0) {
            int take = Math.min(rem, chunk.length);
            view.get(chunk, 0, take);
            for (int i = 0; i < take; i++) {
                float v = chunk[i];
                if (Float.isNaN(v)) {
                    nans++;
                } else if (Float.isInfinite(v)) {
                    infs++;
                } else {
                    if (v == 0.0f) zeros++;
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                    sum += v;
                    sq += (double) v * (double) v;
                    fin++;
                }
            }
            rem -= take;
        }
        JSONObject o = new JSONObject();
        try {
            double mean = fin > 0 ? sum / fin : 0.0;
            double var = fin > 0 ? Math.max(0.0, sq / fin - mean * mean) : 0.0;
            o.put("n", n);
            o.put("nan", nans);
            o.put("inf", infs);
            o.put("zero", zeros);
            o.put("min", fin > 0 ? Math.round(mn * 10000.0) / 10000.0 : 0.0);
            o.put("max", fin > 0 ? Math.round(mx * 10000.0) / 10000.0 : 0.0);
            o.put("mean", Math.round(mean * 10000.0) / 10000.0);
            o.put("std", Math.round(Math.sqrt(var) * 10000.0) / 10000.0);
        } catch (Exception ignored) {
        }
        return o;
    }

    private static void copyTensorToFloatBuffer(Tensor src, FloatBuffer dst) {
        dst.clear();
        if (src.dtype() == DType.FLOAT) {
            src.copyDataInto(dst);
            dst.rewind();
            return;
        }
        float[] arr = tensorToFloatArray(src);
        dst.put(arr, 0, Math.min(arr.length, dst.capacity()));
        dst.rewind();
    }

    private static void fillPaddedBuffer(Tensor src, FloatBuffer dst, int copyCount, int totalCount) {
        dst.clear();
        if (src.dtype() == DType.FLOAT) {
            int n = Math.min(copyCount, (int) src.numel());
            dst.limit(n);
            src.copyDataInto(dst);
            dst.limit(totalCount);
            dst.position(n);
            for (int i = n; i < totalCount; i++) {
                dst.put(0.0f);
            }
            dst.rewind();
            return;
        }
        float[] arr = tensorToFloatArray(src);
        int n = Math.min(copyCount, arr.length);
        dst.put(arr, 0, n);
        for (int i = n; i < totalCount; i++) {
            dst.put(0.0f);
        }
        dst.rewind();
    }

    private static void copyFloatBufferPrefix(FloatBuffer src, FloatBuffer dst, int count) {
        dst.clear();
        FloatBuffer view = src.duplicate();
        view.position(0);
        view.limit(Math.min(count, view.capacity()));
        dst.put(view);
        dst.rewind();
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
                out[i] = HALF_TABLE[arr[i] & 0xFFFF];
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

    private static final float[] HALF_TABLE = buildHalfTable();

    private static float[] buildHalfTable() {
        float[] table = new float[65536];
        for (int h = 0; h < 65536; h++) {
            table[h] = halfBitsToFloat(h);
        }
        return table;
    }

    private static float halfBitsToFloat(int h) {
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

    private static float halfToFloat(short hVal) {
        return HALF_TABLE[hVal & 0xFFFF];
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

    private static boolean isStepCfg(String accel, boolean needNeg, int si, int numSteps) {
        if (!needNeg) {
            return false;
        }
        if ("full".equals(accel)) {
            return true;
        }
        if ("guided".equals(accel)) {
            int guidedLimit = Math.max(1, (int) Math.ceil(numSteps * 0.6));
            return si < guidedLimit;
        }
        if ("hybrid".equals(accel)) {
            int hybridLimit = Math.max(1, Math.min(numSteps - 1, (numSteps + 2) / 3));
            return si < hybridLimit;
        }
        return false;
    }

    private static boolean isReuseStep(String accel, boolean useFastDit, boolean useLoraOverlay, boolean stepCfg, int si, int numSteps) {
        return "turbo".equals(accel) && useFastDit && useLoraOverlay && !stepCfg && numSteps == 8
                && (si == 3 || si == 5 || si == 7);
    }

    private static int remainingActivePasses(String accel, boolean needNeg, boolean useFastDit, boolean useLoraOverlay, int fromSi, int numSteps) {
        int passes = 0;
        for (int j = fromSi; j < numSteps; j++) {
            boolean cfgStep = isStepCfg(accel, needNeg, j, numSteps);
            boolean reuse = isReuseStep(accel, useFastDit, useLoraOverlay, cfgStep, j, numSteps);
            if (!reuse) {
                passes += cfgStep ? 2 : 1;
            }
        }
        return passes;
    }

    static long computeEtaStepMs(int si, long stepMs, long stepPoolsMs, long stepPureMs, int stepPasses, boolean useFastDit) {
        long cleaned = Math.max(1L, stepMs - Math.max(0L, stepPoolsMs));
        if (si == 0 && useFastDit && stepPureMs > 0L) {
            long warmCap = stepPureMs + Math.max(1, stepPasses) * 800L;
            return Math.min(cleaned, warmCap);
        }
        return cleaned;
    }

    private static int remainingStagedPasses(int baseSteps, int tailSteps, float baseCfg, float tailCfg, int fromSi, int numSteps) {
        int passes = 0;
        for (int j = fromSi; j < numSteps; j++) {
            boolean baseStage = j < baseSteps;
            float cfgValue = baseStage ? baseCfg : tailCfg;
            boolean cfgStep = Math.abs(cfgValue - 1.0f) > 1e-4f;
            passes += cfgStep ? 2 : 1;
        }
        return passes;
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
