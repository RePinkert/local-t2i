package com.at2i.node;

import android.content.Context;
import android.content.Intent;
import android.os.Build;
import android.os.PowerManager;
import android.util.Base64;
import android.util.Log;

import com.at2i.node.vk.CompiledStore;
import com.at2i.node.vk.NativeFastDit;
import com.at2i.node.vk.NativeCompiler;
import com.at2i.node.vk.VkPipeline;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.security.SecureRandom;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

public class NodeServer {

    public static final String TAG = "at2i";
    private static final boolean CPU_ALLOWED = false;

    public static final int DISCOVERY_PORT = 4711;

    private final Context context;
    private final ModelStore store;
    private final CompiledStore vkStore;
    private final VkPipeline vkPipeline;
    private final String sessionToken;
    private final File tracesDir;
    private TinyHttp server;
    private int port;
    private static String devicesJson = null;
    private static long devicesAt = 0L;

    private final AtomicBoolean vkJobActive = new AtomicBoolean(false);
    private final AtomicBoolean vkGenerating = new AtomicBoolean(false);
    private final AtomicBoolean vkCancelFlag = new AtomicBoolean(false);
    private final AtomicBoolean vkCompileCancel = new AtomicBoolean(false);
    private final AtomicBoolean w8WorkerRunning = new AtomicBoolean(false);
    private volatile boolean w8CacheDirty = false;
    private volatile String vkMode = "idle";
    private volatile String vkPhase = "idle";
    private volatile int vkPercent = 0;
    private volatile String vkDetail = "";
    private volatile long vkEtaSec = 0L;
    private volatile long vkEtaUpdatedAt = 0L;
    private volatile boolean vkUsingFastDit = false;
    private volatile String vkLastError = "";
    private volatile String vkLastLogs = "";
    private volatile String vkLastJobId = "";
    private volatile String vkLastImageName = "";
    private volatile long vkLastTeMs = 0L;
    private volatile long vkLastDitMs = 0L;
    private volatile long vkLastVaeMs = 0L;
    private volatile long vkLastTotalMs = 0L;
    private volatile long vkLastVmHwmKb = 0L;
    private volatile boolean vkLastHealthy = false;

    public NodeServer(Context context) {
        this.context = context.getApplicationContext();
        this.store = new ModelStore(this.context);
        this.vkStore = new CompiledStore(this.context);
        this.vkPipeline = new VkPipeline(this.vkStore, this.context);
        this.sessionToken = generateToken();
        this.tracesDir = new File(this.store.root(), "traces");
        if (!this.tracesDir.isDirectory()) {
            this.tracesDir.mkdirs();
        }
    }

    private static String generateToken() {
        byte[] bytes = new byte[16];
        new SecureRandom().nextBytes(bytes);
        char[] hex = new char[32];
        char[] chars = "0123456789abcdef".toCharArray();
        for (int i = 0; i < 16; i++) {
            int v = bytes[i] & 0xFF;
            hex[i * 2] = chars[v >>> 4];
            hex[i * 2 + 1] = chars[v & 0x0F];
        }
        return new String(hex);
    }

    public String sessionToken() {
        return sessionToken;
    }

    public CompiledStore vkStore() {
        return vkStore;
    }

    public ModelStore store() {
        return store;
    }

    public int port() {
        return port;
    }

    public void start(int wanted) throws IOException {
        boolean bindAll = store.lanEnabled();
        server = new TinyHttp(wanted, bindAll, new TinyHttp.Handler() {
            @Override
            public TinyHttp.Answer handle(TinyHttp.Request request) {
                return NodeServer.this.handle(request);
            }
        });
        port = server.port();
        server.start();
        writeDevSessionFile();
        if (bindAll) {
            startDiscovery();
        }
        Log.i(TAG, "node server on " + (bindAll ? "0.0.0.0:" : "127.0.0.1:") + port);
        scheduleW8CompileIfNeeded();
    }

    private void writeDevSessionFile() {
        File sessionFile = new File(store.root(), "dev_session.json");
        try {
            JSONObject o = new JSONObject();
            o.put("port", port);
            o.put("token", sessionToken);
            o.put("pid", android.os.Process.myPid());
            o.put("version", "3.2.0");
            o.put("package", "com.at2i.node");
            o.put("engine", store.effectiveEngine());
            o.put("ts", System.currentTimeMillis());
            FileOutputStream fos = new FileOutputStream(sessionFile);
            try {
                fos.write(o.toString().getBytes(StandardCharsets.UTF_8));
                fos.getFD().sync();
            } finally {
                fos.close();
            }
            sessionFile.setReadable(false, false);
            sessionFile.setReadable(true, true);
            sessionFile.setWritable(false, false);
            sessionFile.setWritable(true, true);
        } catch (Exception error) {
            Log.w(TAG, "could not write dev_session.json", error);
        }
    }

    private boolean isLoopback(String host) {
        if (host == null || host.isEmpty()) {
            return true;
        }
        return "127.0.0.1".equals(host) || "::1".equals(host) || "0:0:0:0:0:0:0:1".equals(host) || "localhost".equals(host);
    }

    private boolean isAuthorized(TinyHttp.Request req) {
        String given = req.headers.get("x-at2i-token");
        if (given != null && given.equals(sessionToken)) {
            return true;
        }
        String auth = req.headers.get("authorization");
        if (auth != null && auth.startsWith("Bearer ")) {
            return auth.substring(7).trim().equals(sessionToken);
        }
        return false;
    }

    private void startDiscovery() {
        Thread worker = new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    java.net.DatagramSocket udp = new java.net.DatagramSocket(DISCOVERY_PORT);
                    udp.setBroadcast(true);
                    udp.setSoTimeout(1000);
                    while (true) {
                        byte[] buffer = new byte[256];
                        java.net.DatagramPacket packet = new java.net.DatagramPacket(buffer, buffer.length);
                        try {
                            udp.receive(packet);
                        } catch (java.net.SocketTimeoutException timeout) {
                            continue;
                        }
                        String text = new String(packet.getData(), 0, packet.getLength(), StandardCharsets.UTF_8).trim();
                        if (!text.startsWith("at2i?")) {
                            continue;
                        }
                        byte[] reply = ("at2i " + port).getBytes(StandardCharsets.UTF_8);
                        udp.send(new java.net.DatagramPacket(reply, reply.length,
                                packet.getAddress(), packet.getPort()));
                    }
                } catch (Exception error) {
                    Log.e(TAG, "the discovery thread stopped", error);
                }
            }
        });
        worker.setDaemon(true);
        worker.start();
    }

    public void stop() {
        if (server != null) {
            server.stop();
        }
    }

    private TinyHttp.Answer handle(TinyHttp.Request request) {
        if (!store.lanEnabled() && !isLoopback(request.remoteHost)) {
            return TinyHttp.Answer.jsonError(403, "仅允许本机访问");
        }
        String path = request.path;
        int queryAt = path.indexOf('?');
        if (queryAt >= 0) {
            path = path.substring(0, queryAt);
        }
        boolean isDevRoute = path.startsWith("/dev/");
        if ((isDevRoute || ("POST".equals(request.method) && !isLoopback(request.remoteHost))) && !isAuthorized(request)) {
            return TinyHttp.Answer.jsonError(401, "会话令牌无效");
        }
        try {
            if ("POST".equals(request.method) && path.equals("/v1/images/generations")) {
                return generate(request);
            }
            if ("POST".equals(request.method) && path.equals("/save")) {
                return save(request);
            }
            if ("POST".equals(request.method) && path.equals("/settings")) {
                return updateSettings(request);
            }
            if ("POST".equals(request.method) && path.equals("/loras/toggle")) {
                return toggleLora(request);
            }
            if ("POST".equals(request.method) && path.equals("/loras/strength")) {
                return updateLoraStrength(request);
            }
            if ("POST".equals(request.method) && path.equals("/loras/delete")) {
                return deleteLora(request);
            }
            if ("POST".equals(request.method) && path.equals("/loras/trigger")) {
                return updateLoraTrigger(request);
            }
            if ("POST".equals(request.method) && path.equals("/models/import/confirm")) {
                return confirmModelImport(request);
            }
            if ("POST".equals(request.method) && path.equals("/models/import/cancel")) {
                return cancelModelImport(request);
            }
            if ("POST".equals(request.method) && path.equals("/models/delete")) {
                return deleteModel(request);
            }
            if ("POST".equals(request.method) && path.equals("/models/download")) {
                return handleVkDownloadOfficial();
            }
            if ("POST".equals(request.method) && path.equals("/models/compile")) {
                return handleVkCompile(request);
            }
            if ("POST".equals(request.method) && path.equals("/models/compile/cancel")) {
                vkCompileCancel.set(true);
                NativeCompiler.nativeCancel();
                return TinyHttp.Answer.json("{\"ok\":true,\"cancelled\":true}");
            }
            if ("POST".equals(request.method) && path.equals("/models/clear-cache")) {
                long freed = vkStore.clearRawCache();
                JSONObject out = vkStore.modelsStatusJson();
                out.put("freed_bytes", freed);
                return TinyHttp.Answer.json(out.toString());
            }
            if ("POST".equals(request.method) && path.equals("/models/cleanup")) {
                long freed = vkStore.cleanupOtherQuants(vkStore.currentQuant());
                JSONObject out = vkStore.modelsStatusJson();
                out.put("freed_bytes", freed);
                return TinyHttp.Answer.json(out.toString());
            }
            if ("POST".equals(request.method) && path.equals("/dev/runtime/action")) {
                return handleDevAction(request);
            }
            if ("POST".equals(request.method) && path.equals("/prepare")) {
                return triggerPrepare();
            }
            if ("POST".equals(request.method) && path.equals("/dismiss-job")) {
                store.clearJobAlert();
                vkStore.dismissLastJob();
                return TinyHttp.Answer.json(settingsJson());
            }
            if ("POST".equals(request.method) && path.equals("/cancel")) {
                return cancelActive();
            }
            if (path.equals("/dev/runs")) {
                return handleDevRunsList();
            }
            if (path.startsWith("/dev/runs/")) {
                return handleDevRunGet(path.substring("/dev/runs/".length()));
            }
            if (path.equals("/dev/logs")) {
                return handleDevLogs();
            }
            if (path.equals("/models")) {
                return TinyHttp.Answer.json(vkStore.modelsStatusJson().toString());
            }
            if (path.equals("/models/official")) {
                return TinyHttp.Answer.json(vkStore.officialEntriesJson().toString());
            }
            if (path.equals("/logs")) {
                return TinyHttp.Answer.json(logsJson());
            }
            if (path.equals("/devices")) {
                return TinyHttp.Answer.json(devices());
            }
            if (path.equals("/telemetry")) {
                long rss = activeRuntimePid > 0 ? currentRssKb : Math.max(0L, VkPipeline.readProcKb("/proc/self/status", "VmRSS:"));
                long peak = activeRuntimePid > 0 ? peakRssKb : Math.max(0L, VkPipeline.readProcKb("/proc/self/status", "VmHWM:"));
                boolean isRun = running || vkGenerating.get();
                String ph = vkGenerating.get() ? vkPhase : activePhase;
                String bkd = "vulkan".equals(store.effectiveEngine()) ? ("vulkan:" + vkStore.currentQuant()) : actualBackend;
                return TinyHttp.Answer.json(SystemTelemetry.sampleJson(
                        context, activeRuntimePid, rss, peak, bkd, segmentsUsed, isRun, ph));
            }
            if (path.equals("/settings")) {
                return TinyHttp.Answer.json(settingsJson());
            }
            if (path.equals("/gallery")) {
                return TinyHttp.Answer.json(gallery());
            }
            if (path.startsWith("/gallery/")) {
                return picture(path.substring("/gallery/".length()));
            }
            if (path.equals("/health")) {
                return handleHealth();
            }
            if (path.equals("/progress")) {
                return TinyHttp.Answer.json(progress());
            }
            if (path.equals("/") || path.equals("/index.html")) {
                return page();
            }
            TinyHttp.Answer missing = TinyHttp.Answer.json("{\"error\":\"not found\"}");
            missing.code = 404;
            return missing;
        } catch (Exception error) {
            Log.e(TAG, "request failed", error);
            TinyHttp.Answer broken = TinyHttp.Answer.json("{\"error\":\"" + escape(String.valueOf(error.getMessage())) + "\"}");
            broken.code = 500;
            return broken;
        }
    }

    private TinyHttp.Answer handleHealth() {
        try {
            String eng = store.effectiveEngine();
            boolean isVk = "vulkan".equals(eng);
            JSONObject o = new JSONObject();
            o.put("ok", true);
            o.put("ctx", "app");
            o.put("package", "com.at2i.node");
            o.put("version", "3.2.0");
            o.put("port", port);
            o.put("engine_mode", store.engineMode());
            o.put("effective_engine", eng);
            o.put("npu_available", SystemTelemetry.hasUsableNpu(context));
            o.put("soc_model", Build.VERSION.SDK_INT >= 31 ? Build.SOC_MODEL : Build.HARDWARE);
            o.put("device_model", Build.MODEL);
            o.put("cpu_allowed", CPU_ALLOWED);
            o.put("ready", isVk ? vkStore.isReady() : store.ready());
            o.put("npu_ready", store.ready());
            o.put("vk_ready", vkStore.isReady());
            o.put("vk_needs_compile", vkStore.needsCompile());
            o.put("quant", vkStore.currentQuant());
            o.put("tier", isVk ? vkStore.currentTier() : store.tier());
            o.put("missing", store.missing());
            boolean vkPrepActive = vkJobActive.get() && !vkGenerating.get();
            o.put("downloading", NodeService.downloading || vkPrepActive);
            o.put("download_text", vkPrepActive ? vkDetail : NodeService.downloadText);
            o.put("download_percent", vkPrepActive ? vkPercent : NodeService.downloadPercent);
            o.put("running", running || vkGenerating.get());
            o.put("lan_enabled", store.lanEnabled());
            o.put("mem_avail_kb", VkPipeline.readProcKb("/proc/meminfo", "MemAvailable:"));
            o.put("vm_hwm_kb", VkPipeline.readProcKb("/proc/self/status", "VmHWM:"));
            return TinyHttp.Answer.json(o.toString());
        } catch (Exception e) {
            return TinyHttp.Answer.jsonError(500, e.getMessage());
        }
    }

    private List<CompiledStore.LoraItem> activeLoraItemsForCache() {
        List<CompiledStore.LoraItem> items = new ArrayList<CompiledStore.LoraItem>();
        List<String> enabled = store.activeLoras();
        for (int i = 0; i < enabled.size(); i++) {
            String nm = enabled.get(i);
            File lf = store.loraFile(nm);
            if (lf != null && lf.isFile()) {
                items.add(new CompiledStore.LoraItem(lf, nm, (float) store.loraStrength(nm)));
            }
        }
        return items;
    }

    private void scheduleW8CompileIfNeeded() {
        w8CacheDirty = true;
        if (!w8WorkerRunning.compareAndSet(false, true)) {
            return;
        }
        Thread worker = new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    while (w8CacheDirty) {
                        w8CacheDirty = false;
                        if (!NativeFastDit.isAvailable()) {
                            break;
                        }
                        String ckpt = vkStore.activeCheckpointId();
                        if (ckpt == null || ckpt.isEmpty()) {
                            continue;
                        }
                        if (vkStore.rawDitFile(ckpt) == null) {
                            continue;
                        }
                        final List<CompiledStore.LoraItem> loras = activeLoraItemsForCache();
                        if (vkStore.isDitW8CacheCurrent(ckpt, loras)) {
                            continue;
                        }
                        if (!vkJobActive.compareAndSet(false, true)) {
                            w8CacheDirty = true;
                            Thread.sleep(500L);
                            continue;
                        }
                        PowerManager.WakeLock wl = acquireWakeLock("at2i:w8lora", 40L * 60L * 1000L);
                        try {
                            vkCompileCancel.set(false);
                            vkLastError = "";
                            vkMode = "lora_w8";
                            vkPhase = "lora_merge";
                            vkPercent = 0;
                            vkDetail = "正在后台合并 LoRA 并构建 NPU W8 缓存";
                            vkEtaSec = 0L;
                            vkStore.ensureDitW8Cache(ckpt, loras, new CompiledStore.ProgressCb() {
                                @Override
                                public void onProgress(String m, String ph, int pct, String dt, long eta) {
                                    vkMode = m;
                                    vkPhase = ph;
                                    vkPercent = pct;
                                    vkDetail = dt;
                                    vkEtaSec = eta;
                                }
                            }, vkCompileCancel);
                            vkMode = "idle";
                            vkPhase = "done";
                            vkPercent = 100;
                            vkDetail = "NPU W8 加速缓存就绪";
                        } catch (InterruptedException ie) {
                            vkLastError = "已取消加速缓存构建";
                            vkMode = "idle";
                            vkPhase = "cancelled";
                            vkDetail = vkLastError;
                            w8CacheDirty = false;
                        } catch (Throwable ex) {
                            vkLastError = String.valueOf(ex.getMessage());
                            vkMode = "idle";
                            vkPhase = "error";
                            vkDetail = "加速缓存构建失败：" + vkLastError;
                            w8CacheDirty = false;
                            Log.e(TAG, "proactive w8 cache build failed", ex);
                        } finally {
                            releaseWakeLock(wl);
                            vkJobActive.set(false);
                        }
                    }
                } catch (Throwable ex) {
                    Log.e(TAG, "proactive w8 worker failed", ex);
                } finally {
                    w8WorkerRunning.set(false);
                    if (w8CacheDirty) {
                        scheduleW8CompileIfNeeded();
                    }
                }
            }
        });
        worker.setDaemon(true);
        worker.start();
    }

    private TinyHttp.Answer toggleLora(TinyHttp.Request incoming) {
        String text = new String(incoming.body, StandardCharsets.UTF_8);
        String name = ModelStore.stripSafetensors(field(text, "name").trim());
        boolean enabled = !text.contains("\"enabled\":false") && !text.contains("\"enabled\": false");
        store.toggleLora(name, enabled);
        scheduleW8CompileIfNeeded();
        return TinyHttp.Answer.json(settingsJson());
    }

    private TinyHttp.Answer updateLoraStrength(TinyHttp.Request incoming) {
        String text = new String(incoming.body, StandardCharsets.UTF_8);
        String name = ModelStore.stripSafetensors(field(text, "name").trim());
        double strength = decimal(text, "strength", -1.0);
        if (!name.isEmpty() && strength > 0.0) {
            store.setLoraStrength(name, strength);
            scheduleW8CompileIfNeeded();
        }
        return TinyHttp.Answer.json(settingsJson());
    }

    private TinyHttp.Answer handleDevRunsList() {
        try {
            File[] files = tracesDir.listFiles();
            JSONArray arr = new JSONArray();
            if (files != null) {
                Arrays.sort(files, new Comparator<File>() {
                    @Override
                    public int compare(File a, File b) {
                        return Long.compare(b.lastModified(), a.lastModified());
                    }
                });
                for (File f : files) {
                    if (f.isFile() && f.getName().endsWith(".json")) {
                        arr.put(f.getName().substring(0, f.getName().length() - 5));
                    }
                }
            }
            JSONObject out = new JSONObject();
            out.put("runs", arr);
            out.put("last_job_id", vkLastJobId);
            return TinyHttp.Answer.json(out.toString());
        } catch (Exception e) {
            return TinyHttp.Answer.jsonError(500, e.getMessage());
        }
    }

    private TinyHttp.Answer handleDevRunGet(String jobId) {
        String clean = CompiledStore.safeName(jobId);
        if (clean.isEmpty()) {
            return TinyHttp.Answer.jsonError(400, "bad job id");
        }
        File f = new File(tracesDir, clean + ".json");
        if (!f.isFile()) {
            return TinyHttp.Answer.jsonError(404, "trace not found");
        }
        try {
            return TinyHttp.Answer.json(CompiledStore.readUtf8(f));
        } catch (Exception e) {
            return TinyHttp.Answer.jsonError(500, e.getMessage());
        }
    }

    private TinyHttp.Answer handleDevLogs() {
        try {
            JSONObject o = new JSONObject();
            o.put("ctx", "app");
            o.put("engine", store.effectiveEngine());
            o.put("vk_logs", vkLastLogs);
            o.put("vk_error", vkLastError);
            o.put("npu_runtime", lastRuntimeOutput);
            o.put("kill_reason", killReason);
            o.put("vm_hwm_kb", VkPipeline.readProcKb("/proc/self/status", "VmHWM:"));
            o.put("mem_avail_kb", VkPipeline.readProcKb("/proc/meminfo", "MemAvailable:"));
            return TinyHttp.Answer.json(o.toString());
        } catch (Exception e) {
            return TinyHttp.Answer.jsonError(500, e.getMessage());
        }
    }

    private TinyHttp.Answer handleDevAction(TinyHttp.Request incoming) {
        try {
            JSONObject body = new JSONObject(new String(incoming.body, StandardCharsets.UTF_8));
            String action = body.optString("action", "");
            if ("gc".equals(action) || "unload_cache".equals(action)) {
                vkPipeline.releaseTokenizer();
                System.gc();
                return TinyHttp.Answer.json("{\"ok\":true,\"action\":\"" + escape(action) + "\"}");
            }
            if ("cancel".equals(action)) {
                return cancelActive();
            }
            if ("compile".equals(action)) {
                return handleVkCompile(incoming);
            }
            if ("download".equals(action)) {
                return handleVkDownloadOfficial();
            }
            if ("cleanup".equals(action)) {
                long freed = vkStore.cleanupOtherQuants(vkStore.currentQuant()) + vkStore.clearRawCache();
                return TinyHttp.Answer.json("{\"ok\":true,\"freed_bytes\":" + freed + "}");
            }
            if ("repack_quant".equals(action)) {
                String dstQuant = CompiledStore.normalizeQuant(body.optString("quant", vkStore.currentQuant()));
                String srcQuant = CompiledStore.TURBO_QUANT.equals(dstQuant) ? CompiledStore.DEFAULT_QUANT : CompiledStore.TURBO_QUANT;
                String ckpt = body.optString("checkpoint", vkStore.activeCheckpointId());
                boolean ok = vkStore.tryRepackDitQuant(ckpt, srcQuant, dstQuant, null, vkCompileCancel);
                return TinyHttp.Answer.json("{\"ok\":" + (ok ? "true" : "false") + ",\"dst_quant\":\"" + escape(dstQuant) + "\"}");
            }
            return TinyHttp.Answer.jsonError(400, "unknown dev action: " + action);
        } catch (Exception e) {
            return TinyHttp.Answer.jsonError(500, String.valueOf(e.getMessage()));
        }
    }

    private void saveTraceJson(String jobId, String jsonText) {
        if (jobId == null || jobId.isEmpty() || jsonText == null || jsonText.isEmpty()) {
            return;
        }
        try {
            File out = new File(tracesDir, CompiledStore.safeName(jobId) + ".json");
            FileOutputStream fos = new FileOutputStream(out);
            try {
                fos.write(jsonText.getBytes(StandardCharsets.UTF_8));
                fos.getFD().sync();
            } finally {
                fos.close();
            }
            File[] all = tracesDir.listFiles();
            if (all != null && all.length > 10) {
                Arrays.sort(all, new Comparator<File>() {
                    @Override
                    public int compare(File a, File b) {
                        return Long.compare(b.lastModified(), a.lastModified());
                    }
                });
                for (int i = 10; i < all.length; i++) {
                    all[i].delete();
                }
            }
        } catch (Exception ignored) {
        }
    }

    private TinyHttp.Answer handleVkDownloadOfficial() {
        if (!vkJobActive.compareAndSet(false, true)) {
            return TinyHttp.Answer.jsonError(409, "当前有正在进行的任务");
        }
        vkCompileCancel.set(false);
        vkLastError = "";
        vkMode = "download";
        vkPhase = "starting";
        vkPercent = 1;
        vkDetail = "正在准备下载缺失的官方组件…";
        final String quant = vkStore.currentQuant();
        final String tier = vkStore.currentTier();
        Thread t = new Thread(new Runnable() {
            @Override
            public void run() {
                PowerManager.WakeLock wl = acquireWakeLock("at2i:vkdl", 60L * 60L * 1000L);
                try {
                    vkStore.downloadMissingOfficial(quant, tier, new CompiledStore.ProgressCb() {
                        @Override
                        public void onProgress(String m, String ph, int pct, String dt, long eta) {
                            vkMode = m;
                            vkPhase = ph;
                            vkPercent = pct;
                            vkDetail = dt;
                            vkEtaSec = eta;
                        }
                    }, vkCompileCancel);
                    vkStore.cleanupOtherQuants(quant);
                    vkMode = "idle";
                    vkPhase = "done";
                    vkPercent = 100;
                    vkDetail = "模型准备与本地预编译完成";
                } catch (InterruptedException e) {
                    vkLastError = "已取消";
                    vkMode = "idle";
                    vkPhase = "cancelled";
                    vkDetail = vkLastError;
                } catch (Throwable ex) {
                    vkLastError = String.valueOf(ex.getMessage());
                    vkMode = "idle";
                    vkPhase = "error";
                    vkDetail = "失败：" + vkLastError;
                    Log.e(TAG, "vk download/compile failed", ex);
                } finally {
                    releaseWakeLock(wl);
                    vkJobActive.set(false);
                }
            }
        });
        t.setDaemon(true);
        t.start();
        return TinyHttp.Answer.json("{\"ok\":true,\"status\":\"started\"}");
    }

    private TinyHttp.Answer handleVkCompile(TinyHttp.Request req) {
        if (!vkJobActive.compareAndSet(false, true)) {
            return TinyHttp.Answer.jsonError(409, "当前有正在进行的任务");
        }
        vkCompileCancel.set(false);
        vkLastError = "";
        String quant = vkStore.currentQuant();
        try {
            JSONObject body = new JSONObject(new String(req.body, StandardCharsets.UTF_8));
            if (body.has("quant")) {
                vkStore.adoptQuant(body.optString("quant", quant));
                quant = vkStore.currentQuant();
            }
        } catch (Exception ignored) {
        }
        final String finalQuant = quant;
        vkMode = "compile";
        vkPhase = "starting";
        vkPercent = 1;
        vkDetail = "正在准备本地预编译…";
        Thread t = new Thread(new Runnable() {
            @Override
            public void run() {
                PowerManager.WakeLock wl = acquireWakeLock("at2i:vkcmp", 40L * 60L * 1000L);
                try {
                    vkStore.compileMissingOrDirty(finalQuant, vkStore.currentTier(), new CompiledStore.ProgressCb() {
                        @Override
                        public void onProgress(String m, String ph, int pct, String dt, long eta) {
                            vkMode = m;
                            vkPhase = ph;
                            vkPercent = pct;
                            vkDetail = dt;
                            vkEtaSec = eta;
                        }
                    }, vkCompileCancel, true);
                    vkStore.cleanupOtherQuants(finalQuant);
                    vkMode = "idle";
                    vkPhase = "done";
                    vkPercent = 100;
                    vkDetail = "本地预编译完成";
                } catch (InterruptedException e) {
                    vkLastError = "已取消预编译";
                    vkMode = "idle";
                    vkPhase = "cancelled";
                    vkDetail = vkLastError;
                } catch (Throwable ex) {
                    vkLastError = String.valueOf(ex.getMessage());
                    vkMode = "idle";
                    vkPhase = "error";
                    vkDetail = "预编译失败：" + vkLastError;
                    Log.e(TAG, "vk compile failed", ex);
                } finally {
                    releaseWakeLock(wl);
                    vkJobActive.set(false);
                }
            }
        });
        t.setDaemon(true);
        t.start();
        return TinyHttp.Answer.json("{\"ok\":true,\"status\":\"started\"}");
    }

    private PowerManager.WakeLock acquireWakeLock(String tag, long timeoutMs) {
        try {
            PowerManager pm = (PowerManager) context.getSystemService(Context.POWER_SERVICE);
            if (pm != null) {
                PowerManager.WakeLock wl = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, tag);
                wl.acquire(timeoutMs);
                return wl;
            }
        } catch (Exception ignored) {
        }
        return null;
    }

    private static void releaseWakeLock(PowerManager.WakeLock wl) {
        if (wl != null && wl.isHeld()) {
            try {
                wl.release();
            } catch (Exception ignored) {
            }
        }
    }

    private TinyHttp.Answer cancelActive() {
        cancelRequested = true;
        vkCancelFlag.set(true);
        vkCompileCancel.set(true);
        NativeCompiler.nativeCancel();
        Process proc = activeProcess;
        boolean killed = false;
        if (proc != null && proc.isAlive()) {
            proc.destroyForcibly();
            killed = true;
        }
        return TinyHttp.Answer.json("{\"ok\":true,\"cancelled\":true,\"killed\":" + (killed ? "true" : "false") + "}");
    }

    private String logsJson() {
        return "{\"actual_backend\":\"" + escape(actualBackend) + "\""
                + ",\"fell_back\":" + (fellBackToCpu ? "true" : "false")
                + ",\"segments\":" + segmentsUsed
                + ",\"rss_mb\":" + (currentRssKb / 1024)
                + ",\"peak_rss_mb\":" + (peakRssKb / 1024)
                + ",\"free_mb\":" + memAvailableMb()
                + ",\"head\":\"" + escapeTail(firstRuntimeOutput, 4000) + "\""
                + ",\"vk_lines\":\"" + escapeTail(vkDiagOutput, 6000) + "\""
                + ",\"gpu_output\":\"" + escapeTail(lastGpuOutput, 3500) + "\""
                + ",\"runtime\":\"" + escapeTail(lastRuntimeOutput, 12000) + "\""
                + ",\"kill_reason\":\"" + escapeTail(killReason, 200) + "\""
                + ",\"exit_code\":" + lastExitCode
                + "}";
    }

    private TinyHttp.Answer deleteLora(TinyHttp.Request incoming) {
        String text = new String(incoming.body, StandardCharsets.UTF_8);
        String name = ModelStore.stripSafetensors(field(text, "name").trim());
        File file = store.loraFile(name);
        if (file == null || !file.isFile()) {
            TinyHttp.Answer missing = TinyHttp.Answer.json("{\"error\":\"找不到指定的风格模型\"}");
            missing.code = 404;
            return missing;
        }
        if (name.equals(store.lora())) {
            store.setLora("");
        }
        store.removeLoraTrigger(name);
        store.removeLoraStrength(name);
        file.delete();
        scheduleW8CompileIfNeeded();
        return TinyHttp.Answer.json(settingsJson());
    }

    private TinyHttp.Answer updateLoraTrigger(TinyHttp.Request incoming) {
        String text = new String(incoming.body, StandardCharsets.UTF_8);
        String name = ModelStore.stripSafetensors(field(text, "name").trim());
        File file = store.loraFile(name);
        if (file == null || !file.isFile()) {
            TinyHttp.Answer missing = TinyHttp.Answer.json("{\"error\":\"找不到指定的风格模型\"}");
            missing.code = 404;
            return missing;
        }
        String trigger = field(text, "trigger");
        store.setLoraTrigger(name, trigger);
        return TinyHttp.Answer.json(settingsJson());
    }

    private TinyHttp.Answer confirmModelImport(TinyHttp.Request incoming) {
        String text = new String(incoming.body, StandardCharsets.UTF_8);
        if (text.contains("\"force_convrot\"")) {
            try {
                JSONObject body = new JSONObject(text);
                boolean force = body.optBoolean("force_convrot", false);
                int gs = body.optInt("convrot_gs", 256);
                JSONObject res = vkStore.confirmPendingImport(force, gs);
                res.put("models", vkStore.modelsStatusJson());
                return TinyHttp.Answer.json(res.toString());
            } catch (Exception e) {
                return TinyHttp.Answer.jsonError(400, e.getMessage());
            }
        }
        String fileName = field(text, "file").trim();
        if (fileName.isEmpty() || fileName.contains("/") || fileName.contains("\\") || fileName.contains("..")) {
            TinyHttp.Answer bad = TinyHttp.Answer.json("{\"error\":\"无效的模型文件名\"}");
            bad.code = 400;
            return bad;
        }
        File pending = new File(store.pendingCheckpoints(), fileName);
        if (!pending.isFile()) {
            TinyHttp.Answer missing = TinyHttp.Answer.json("{\"error\":\"暂存模型文件不存在\"}");
            missing.code = 404;
            return missing;
        }
        File dst = new File(store.checkpoints(), fileName);
        if (dst.isFile()) {
            dst.delete();
        }
        if (!pending.renameTo(dst)) {
            TinyHttp.Answer err = TinyHttp.Answer.json("{\"error\":\"保存模型文件失败\"}");
            err.code = 500;
            return err;
        }
        store.setCustomModel(ModelStore.stripGguf(fileName));
        scheduleW8CompileIfNeeded();
        return TinyHttp.Answer.json(settingsJson());
    }

    private TinyHttp.Answer cancelModelImport(TinyHttp.Request incoming) {
        String text = new String(incoming.body, StandardCharsets.UTF_8);
        vkStore.cancelPendingImport();
        String fileName = field(text, "file").trim();
        if (!fileName.isEmpty() && !fileName.contains("/") && !fileName.contains("\\") && !fileName.contains("..")) {
            File pending = new File(store.pendingCheckpoints(), fileName);
            if (pending.isFile()) {
                pending.delete();
            }
        }
        return TinyHttp.Answer.json(settingsJson());
    }

    private TinyHttp.Answer deleteModel(TinyHttp.Request incoming) {
        String text = new String(incoming.body, StandardCharsets.UTF_8);
        String vkId = field(text, "id").trim();
        if (!vkId.isEmpty()) {
            boolean ok = vkStore.deleteCheckpoint(vkId);
            JSONObject out = vkStore.modelsStatusJson();
            try {
                out.put("deleted", ok);
            } catch (Exception ignored) {
            }
            return TinyHttp.Answer.json(out.toString());
        }
        String name = ModelStore.stripGguf(field(text, "name").trim());
        File file = store.checkpointFile(name);
        if (file == null || !file.isFile()) {
            TinyHttp.Answer missing = TinyHttp.Answer.json("{\"error\":\"找不到指定的自定义底座模型\"}");
            missing.code = 404;
            return missing;
        }
        if (name.equals(store.customModel())) {
            store.setCustomModel("");
        }
        file.delete();
        scheduleW8CompileIfNeeded();
        return TinyHttp.Answer.json(settingsJson());
    }

    private TinyHttp.Answer triggerPrepare() {
        Intent intent = new Intent(context, NodeService.class);
        intent.setAction("prepare");
        context.startService(intent);
        return TinyHttp.Answer.json(settingsJson());
    }

    private TinyHttp.Answer updateSettings(TinyHttp.Request incoming) {
        String text = new String(incoming.body, StandardCharsets.UTF_8);
        JSONObject patch = null;
        try {
            patch = new JSONObject(text);
        } catch (Exception ignored) {
        }
        if (patch != null) {
            if (patch.has("tier") && !isKnownTier(patch.optString("tier"))) {
                return TinyHttp.Answer.jsonError(400, "未知的像素档位: " + patch.optString("tier"));
            }
            if (patch.has("vk_tier") && !isKnownTier(patch.optString("vk_tier"))) {
                return TinyHttp.Answer.jsonError(400, "未知的像素档位: " + patch.optString("vk_tier"));
            }
        }
        String backend = field(text, "backend");
        if (!backend.isEmpty()) {
            store.setBackend(backend);
        }
        String engineMode = field(text, "engine_mode");
        if (!engineMode.isEmpty()) {
            store.setEngineMode(engineMode);
        }
        String aspect = field(text, "aspect");
        if (!aspect.isEmpty()) {
            store.setAspect(aspect);
        }
        String tier = field(text, "tier");
        if (!tier.isEmpty()) {
            if ("hd".equals(tier) || "fhd".equals(tier)) {
                store.setTier(tier);
            }
        }
        int steps = number(text, "steps", -1);
        if (steps > 0) {
            store.setSteps(steps);
        }
        String accel = field(text, "accel");
        if (!accel.isEmpty()) {
            store.setAccel(accel);
        }
        if (text.contains("\"custom_model\"")) {
            store.setCustomModel(field(text, "custom_model"));
        }
        if (text.contains("\"lora\"")) {
            store.setLora(field(text, "lora"));
        }
        double strength = decimal(text, "lora_strength", -1.0);
        if (strength > 0.0) {
            store.setLoraStrength(strength);
        }
        if (text.contains("\"lan_enabled\"")) {
            boolean lan = text.contains("\"lan_enabled\":true") || text.contains("\"lan_enabled\": true");
            store.setLanEnabled(lan);
        }
        try {
            if (patch != null && (patch.has("quant") || patch.has("auto_quant") || patch.has("vk_tier")
                    || patch.has("tier") || patch.has("active_checkpoint") || patch.has("seed")
                    || patch.has("aspect") || patch.has("steps") || patch.has("accel") || patch.has("lan_enabled"))) {
                JSONObject vkPatch = new JSONObject();
                if (patch.has("quant")) vkPatch.put("quant", patch.optString("quant"));
                if (patch.has("auto_quant")) vkPatch.put("auto_quant", patch.optBoolean("auto_quant"));
                if (patch.has("vk_tier")) vkPatch.put("tier", patch.optString("vk_tier"));
                else if (patch.has("tier") && ("512".equals(patch.optString("tier"))
                        || "768".equals(patch.optString("tier"))
                        || "1024".equals(patch.optString("tier"))
                        || "fhd".equals(patch.optString("tier"))
                        || "2k".equals(patch.optString("tier")))) {
                    vkPatch.put("tier", patch.optString("tier"));
                }
                if (patch.has("active_checkpoint")) vkPatch.put("active_checkpoint", patch.optString("active_checkpoint"));
                if (patch.has("seed")) vkPatch.put("seed", patch.optLong("seed", -1L));
                if (patch.has("aspect")) vkPatch.put("aspect", patch.optString("aspect"));
                if (patch.has("steps")) vkPatch.put("steps", patch.optInt("steps"));
                if (patch.has("accel")) vkPatch.put("accel", patch.optString("accel"));
                if (patch.has("lan_enabled")) vkPatch.put("lan_enabled", patch.optBoolean("lan_enabled"));
                vkStore.updateSettings(vkPatch);
            }
        } catch (Exception ignored) {
        }
        scheduleW8CompileIfNeeded();
        return TinyHttp.Answer.json(settingsJson());
    }

    private static boolean isKnownTier(String tier) {
        return "hd".equals(tier) || "fhd".equals(tier) || "512".equals(tier)
                || "768".equals(tier) || "1024".equals(tier) || "2k".equals(tier);
    }

    private String effectiveTier() {
        return "vulkan".equals(store.effectiveEngine()) ? vkStore.currentTier() : store.tier();
    }

    private String settingsJson() {
        long freeMb = memAvailableMb();
        long totalMb = memTotalMb();
        int steps = store.steps();
        int w = store.width();
        int h = store.height();
        int estSec = store.secondsFor(store.model(), steps, w, h);
        int loraExtraSec = NpuPlan.loraSeconds(steps, w, h);
        String eng = store.effectiveEngine();
        boolean isVk = "vulkan".equals(eng);
        boolean vkPrepActive = vkJobActive.get() && !vkGenerating.get();
        return "{\"model\":\"" + store.model() + "\""
                + ",\"model_name\":\"" + store.modelName() + "\""
                + ",\"engine_mode\":\"" + escape(store.engineMode()) + "\""
                + ",\"effective_engine\":\"" + escape(eng) + "\""
                + ",\"npu_available\":" + (SystemTelemetry.hasUsableNpu(context) ? "true" : "false")
                + ",\"lan_enabled\":" + (store.lanEnabled() ? "true" : "false")
                + ",\"custom_model\":\"" + escape(store.customModel()) + "\""
                + ",\"checkpoints\":" + store.checkpointListJson()
                + ",\"backend\":\"" + store.backend() + "\""
                + ",\"backend_label\":\"" + escape(isVk ? "Vulkan GPU (ExecuTorch)" : store.backendLabel()) + "\""
                + ",\"qnn_vae\":" + (store.hasQnnVae() ? "true" : "false")
                + ",\"aspect\":\"" + store.aspect() + "\""
                + ",\"tier\":\"" + effectiveTier() + "\""
                + ",\"tier_label\":\"" + escape(store.tierLabel()) + "\""
                + ",\"accel\":\"" + store.accel() + "\""
                + ",\"accel_label\":\"" + escape(store.accelLabel()) + "\""
                + ",\"lora\":\"" + escape(store.lora()) + "\""
                + ",\"active_loras\":" + store.activeLorasJson()
                + ",\"lora_strength\":" + String.format(java.util.Locale.US, "%.2f", store.loraStrength())
                + ",\"lora_step_s\":" + String.format(java.util.Locale.US, "%.2f", NpuPlan.LORA_SECONDS_PER_STEP_1K)
                + ",\"lora_extra_s\":" + loraExtraSec
                + ",\"loras\":" + store.loraListJson()
                + ",\"width\":" + w
                + ",\"height\":" + h
                + ",\"steps\":" + steps
                + ",\"eta_seconds\":" + estSec
                + ",\"quality_label\":\"" + escape(store.qualityName()) + "\""
                + ",\"ready\":" + ((isVk ? vkStore.isReady() : store.ready()) ? "true" : "false")
                + ",\"npu_ready\":" + (store.ready() ? "true" : "false")
                + ",\"vk_ready\":" + (vkStore.isReady() ? "true" : "false")
                + ",\"vk\":" + vkStore.settingsSnapshot().toString()
                + ",\"missing\":\"" + escape(store.missing()) + "\""
                + ",\"free_mb\":" + freeMb
                + ",\"total_mb\":" + totalMb
                + ",\"downloading\":" + ((NodeService.downloading || vkPrepActive) ? "true" : "false")
                + ",\"download_text\":\"" + escape(vkPrepActive ? vkDetail : NodeService.downloadText) + "\""
                + ",\"download_percent\":" + (vkPrepActive ? vkPercent : NodeService.downloadPercent)
                + ",\"last_job\":" + store.lastJobJson()
                + "}";
    }

    private String activeComponentFor(String phase, boolean isVkRun) {
        if (phase == null || phase.isEmpty() || "idle".equals(phase)) {
            return "";
        }
        if ("tokenize".equals(phase)) {
            return "CPU · 词元化";
        }
        if ("repack".equals(phase) || "lora_merge".equals(phase)) {
            return "CPU · 编译加速缓存";
        }
        if ("text_encoder".equals(phase) || "text_encode".equals(phase)) {
            return isVkRun ? "Vulkan GPU · 文本编码" : "Hexagon NPU · 文本编码";
        }
        if ("dit_load".equals(phase) || "denoise".equals(phase) || "diffusion".equals(phase)) {
            if (!isVkRun) {
                return "Hexagon NPU · DiT";
            }
            return vkUsingFastDit ? "NNAPI NPU · Fast DiT" : "Vulkan GPU · DiT";
        }
        if ("vae".equals(phase) || "vae_decode".equals(phase)) {
            if (isVkRun) {
                return "Vulkan GPU · VAE 解码";
            }
            return store.hasQnnVae() ? "QNN NPU · VAE 解码" : "CPU · VAE 解码";
        }
        if ("loading".equals(phase) || "starting".equals(phase)) {
            if (!isVkRun) {
                return "Hexagon NPU · 初始化";
            }
            return vkUsingFastDit ? "NNAPI NPU / Vulkan GPU · 初始化" : "Vulkan GPU · 初始化";
        }
        return isVkRun ? "Vulkan GPU" : "Hexagon NPU";
    }

    private static int parseVkDenoiseStep(String detail) {
        if (detail == null || !detail.startsWith("去噪步 ")) {
            return 0;
        }
        int slash = detail.indexOf('/');
        if (slash <= 4) {
            return 0;
        }
        try {
            return Integer.parseInt(detail.substring(4, slash).trim());
        } catch (NumberFormatException ignored) {
            return 0;
        }
    }

    private String progress() {
        int steps = activeSteps > 0 ? activeSteps : store.steps();
        int w = activeWidth > 0 ? activeWidth : store.width();
        int h = activeHeight > 0 ? activeHeight : store.height();
        long now = System.currentTimeMillis();
        long elapsed = startedAt > 0 ? Math.max(0L, (now - startedAt) / 1000L) : 0L;
        long phaseElapsed = phaseStartedAt > 0 ? Math.max(0L, (now - phaseStartedAt) / 1000L) : elapsed;
        long estTotal = store.secondsFor(store.model(), steps, w, h);
        double vaeEst = NpuPlan.VAE_SECONDS_1K * Math.pow((double) w * (double) h / 1048576.0, 1.2)
                * (NpuPlan.needsTiling(w, h) ? NpuPlan.VAE_TILED_FACTOR : 1.0);
        long etaRemaining;
        if (unetDone >= 1 && unetDone < steps && avgStepSec > 0.0) {
            double sinceLast = Math.max(0.0, (now - lastStepAt) / 1000.0);
            double remaining = (steps - unetDone) * avgStepSec - sinceLast + vaeEst;
            etaRemaining = Math.max(2L, Math.round(remaining));
        } else if (unetDone >= steps && running) {
            double sinceLast = lastStepAt > 0 ? Math.max(0.0, (now - lastStepAt) / 1000.0) : 0.0;
            etaRemaining = Math.max(5L, Math.round(vaeEst - sinceLast));
        } else {
            etaRemaining = Math.max(5L, estTotal - phaseElapsed);
        }
        long freeMb = memAvailableMb();
        long totalMb = memTotalMb();
        boolean isVkRun = vkGenerating.get();
        boolean isRun = running || isVkRun;
        boolean vkPrepActive = vkJobActive.get() && !isVkRun;
        String ph = isVkRun ? vkPhase : activePhase;
        String activeComponent = isRun ? activeComponentFor(ph, isVkRun) : "";
        long rssKb = currentRssKb;
        long peakKb = peakRssKb;
        if (isVkRun) {
            long selfRss = Math.max(0L, VkPipeline.readProcKb("/proc/self/status", "VmRSS:"));
            long selfHwm = Math.max(0L, VkPipeline.readProcKb("/proc/self/status", "VmHWM:"));
            if (selfRss > 0) {
                currentRssKb = selfRss;
                rssKb = selfRss;
            }
            if (selfHwm > peakRssKb) {
                peakRssKb = selfHwm;
            }
            if (rssKb > peakRssKb) {
                peakRssKb = rssKb;
            }
            peakKb = peakRssKb;
        }
        long reportedEta = etaRemaining;
        if (isVkRun) {
            reportedEta = vkEtaSec;
            if (reportedEta > 0 && vkEtaUpdatedAt > 0) {
                long sinceEta = Math.max(0L, (now - vkEtaUpdatedAt) / 1000L);
                reportedEta = Math.max(1L, reportedEta - sinceEta);
            }
        }
        return "{\"model\":\"" + store.modelName() + "\""
                + ",\"backend\":\"" + store.backend() + "\""
                + ",\"effective_engine\":\"" + escape(store.effectiveEngine()) + "\""
                + ",\"backend_label\":\"" + escape(store.backendLabel()) + "\""
                + ",\"aspect\":\"" + store.aspect() + "\""
                + ",\"tier\":\"" + effectiveTier() + "\""
                + ",\"accel\":\"" + store.accel() + "\""
                + ",\"lora\":\"" + escape(store.lora()) + "\""
                + ",\"active_loras\":" + store.activeLorasJson()
                + ",\"lora_strength\":" + String.format(java.util.Locale.US, "%.2f", store.loraStrength())
                + ",\"lora_dropped\":" + (loraDropped ? "true" : "false")
                + ",\"lora_notice\":\"" + escape(loraNotice) + "\""
                + ",\"label\":\"" + escape(store.qualityName()) + "\""
                + ",\"phase\":\"" + escape(ph) + "\""
                + ",\"active_component\":\"" + escape(activeComponent) + "\""
                + ",\"steps\":" + steps
                + ",\"width\":" + w
                + ",\"height\":" + h
                + ",\"done\":" + unetDone
                + ",\"elapsed\":" + elapsed
                + ",\"started_at\":" + startedAt
                + ",\"eta_seconds\":" + reportedEta
                + ",\"step_avg_s\":" + String.format(java.util.Locale.US, "%.1f", avgStepSec)
                + ",\"free_mb\":" + freeMb
                + ",\"total_mb\":" + totalMb
                + ",\"running\":" + (isRun ? "true" : "false")
                + ",\"vk_busy\":" + (vkJobActive.get() ? "true" : "false")
                + ",\"vk_mode\":\"" + escape(vkMode) + "\""
                + ",\"vk_percent\":" + vkPercent
                + ",\"vk_detail\":\"" + escape(vkDetail) + "\""
                + ",\"vk_error\":\"" + escape(vkLastError) + "\""
                + ",\"vk_image\":\"" + escape(vkLastImageName) + "\""
                + ",\"vk_job_id\":\"" + escape(vkLastJobId) + "\""
                + ",\"actual_backend\":\"" + escape(actualBackend) + "\""
                + ",\"fell_back\":" + (fellBackToCpu ? "true" : "false")
                + ",\"segments\":" + segmentsUsed
                + ",\"rss_mb\":" + (rssKb / 1024)
                + ",\"peak_rss_mb\":" + (peakKb / 1024)
                + ",\"ready\":" + (("vulkan".equals(store.effectiveEngine()) ? vkStore.isReady() : store.ready()) ? "true" : "false")
                + ",\"downloading\":" + ((NodeService.downloading || vkPrepActive) ? "true" : "false")
                + ",\"download_text\":\"" + escape(vkPrepActive ? vkDetail : NodeService.downloadText) + "\""
                + ",\"download_percent\":" + (vkPrepActive ? vkPercent : NodeService.downloadPercent)
                + ",\"last_job\":" + store.lastJobJson()
                + "}";
    }

    private TinyHttp.Answer page() throws IOException {
        InputStream input = context.getAssets().open("index.html");
        return TinyHttp.Answer.html(readAll(input));
    }

    private TinyHttp.Answer picture(String name) throws IOException {
        if (name.isEmpty() || name.contains("/") || name.contains("..")) {
            TinyHttp.Answer missing = TinyHttp.Answer.json("{\"error\":\"not found\"}");
            missing.code = 404;
            return missing;
        }
        File file = new File(store.out(), name);
        if (!file.isFile()) {
            TinyHttp.Answer missing = TinyHttp.Answer.json("{\"error\":\"not found\"}");
            missing.code = 404;
            return missing;
        }
        return TinyHttp.Answer.image(readAll(new java.io.FileInputStream(file)));
    }

    private String gallery() {
        StringBuilder items = new StringBuilder("{\"items\":[");
        File[] files = store.out().listFiles();
        if (files != null) {
            java.util.Arrays.sort(files);
            int count = 0;
            for (int i = files.length - 1; i >= 0 && count < 24; i--) {
                File file = files[i];
                if (!file.getName().endsWith(".png")) {
                    continue;
                }
                if (count > 0) {
                    items.append(',');
                }
                items.append("{\"name\":\"").append(file.getName()).append("\"}");
                count++;
            }
        }
        return items.append("]}").toString();
    }

    private TinyHttp.Answer generate(TinyHttp.Request incoming) throws Exception {
        if (!BUSY.compareAndSet(false, true)) {
            TinyHttp.Answer busy = TinyHttp.Answer.json("{\"error\":\"another generation is already running\"}");
            busy.code = 503;
            return busy;
        }
        try {
            return generateLocked(incoming);
        } finally {
            BUSY.set(false);
        }
    }

    private static int align64(int value) {
        int aligned = ((int) Math.round(value / 64.0)) * 64;
        return Math.max(256, Math.min(2560, aligned));
    }

    private TinyHttp.Answer generateLocked(TinyHttp.Request incoming) throws Exception {
        String text = new String(incoming.body, StandardCharsets.UTF_8);
        String prompt = field(text, "prompt");
        String wantedModel = field(text, "model");
        if ("moss".equals(wantedModel)) {
            store.setModel(wantedModel);
        }
        String chosen = store.model();
        String backend = field(text, "backend");
        if (!CPU_ALLOWED && ("cpu".equals(backend) || "hybrid".equals(backend) || "mixed".equals(backend))) {
            TinyHttp.Answer blocked = TinyHttp.Answer.json(
                    "{\"error\":\"cpu is disabled: a cpu run costs hours, so it is treated as a failure\",\"backend\":\"" + escape(backend) + "\"}");
            blocked.code = 400;
            return blocked;
        }
        String reqEngine = field(text, "engine").trim().toLowerCase(Locale.US);
        String resolvedEngine = !reqEngine.isEmpty() ? reqEngine
                : ("vulkan".equalsIgnoreCase(backend) ? "vulkan"
                : ("htp".equalsIgnoreCase(backend) ? "htp" : store.effectiveEngine()));
        if ("vulkan".equals(resolvedEngine)) {
            return generateVulkan(text);
        }
        if (!SystemTelemetry.hasUsableNpu(context)) {
            return TinyHttp.Answer.jsonError(400, "当前设备无可用 Hexagon NPU，请切换至 Vulkan GPU 引擎");
        }
        boolean backendAsked = false;
        for (int i = 0; i < ModelStore.BACKENDS.length; i++) {
            if (ModelStore.BACKENDS[i].equals(backend)) {
                backendAsked = true;
            }
        }
        if (!backendAsked) {
            backend = store.backend();
        }
        if (!store.ready()) {
            TinyHttp.Answer waiting = TinyHttp.Answer.json(
                    "{\"error\":\"the model is not on the device yet\",\"missing\":\""
                            + escape(store.missing()) + "\"}");
            waiting.code = 503;
            return waiting;
        }
        long needMb = 2500;
        long availableMb = memAvailableMb();
        if (availableMb >= 0 && availableMb < needMb) {
            TinyHttp.Answer low = TinyHttp.Answer.json(
                    "{\"error\":\"not enough free memory to generate\",\"available_mb\":"
                            + availableMb + ",\"need_mb\":" + needMb + "}");
            low.code = 503;
            return low;
        }
        int steps = number(text, "steps", store.steps());
        int seed = number(text, "seed", 42);
        int width = align64(number(text, "width", store.width()));
        int height = align64(number(text, "height", store.height()));
        if (prompt.isEmpty()) {
            prompt = "a lovely cat";
        }
        String accel = field(text, "accel");
        if (accel.isEmpty()) {
            accel = store.accel();
        }
        String loraName = text.contains("\"lora\"") ? ModelStore.stripSafetensors(field(text, "lora").trim()) : store.lora();
        double loraStrength = decimal(text, "lora_strength", store.loraStrength(loraName));
        if (loraStrength < 0.1 || loraStrength > 1.5) {
            loraStrength = 1.0;
        }
        if (!loraName.isEmpty()) {
            File loraFile = store.loraFile(loraName);
            LoraCheck.Verdict verdict = store.checkLora(loraFile);
            if (!verdict.ok) {
                TinyHttp.Answer badLora = TinyHttp.Answer.json(
                        "{\"error\":\"" + escape(verdict.reason) + "\",\"lora\":\"" + escape(loraName) + "\",\"lora_rejected\":true}");
                badLora.code = 400;
                return badLora;
            }
        }
        String stamp = new java.text.SimpleDateFormat("yyyyMMdd-HHmmss").format(new java.util.Date());
        boolean benchmark = text.contains("\"benchmark\":true") || text.contains("\"benchmark\": true");
        boolean wantB64 = text.contains("\"b64_json\"") || text.contains("\"include_b64\":true") || text.contains("\"include_b64\": true");
        boolean useQnnVae = store.hasQnnVae();
        File picture = benchmark ? new File(store.root(), "bench-tmp.png") : new File(store.out(), "at2i-" + stamp + ".png");
        if (benchmark && picture.isFile()) {
            picture.delete();
        }
        File latentFile = new File(store.root(), "tmp-latent-" + stamp + ".bin");
        extraEnv = parseEnv(field(text, "hex_env"));
        if (useQnnVae) {
            extraEnv.add(new String[]{"AT2I_DUMP_LATENT", latentFile.getAbsolutePath()});
            extraEnv.add(new String[]{"AT2I_SKIP_VAE", "1"});
        }
        List<String> command = buildNpuCommand(prompt, width, height, steps, seed, accel, loraName, loraStrength, availableMb, picture, useQnnVae);
        long budgetSeconds = 1800 + 2L * store.secondsFor(accel, steps, width, height, prompt.length(), !loraName.isEmpty());
        long totalMb = memTotalMb();
        long capKb = totalMb > 2048 ? Math.max(7000L, totalMb - 1024L) * 1024 : 7000L * 1024;
        long freeFloorKb = 512L * 1024;
        residencyKillKb = 0;
        cpuFallbackKilled = false;
        killReason = "";
        lastExitCode = -999;
        currentRssKb = 0;
        peakRssKb = 0;
        segmentsUsed = 0;
        fellBackToCpu = false;
        loraDropped = false;
        loraNotice = "";
        cancelRequested = false;
        lastGpuOutput = "";
        actualBackend = "htp";
        unetPeak = 0.0;
        unetDone = 0;
        firstStepAt = 0;
        lastStepAt = 0;
        avgStepSec = 0.0;
        activeSteps = steps;
        activeWidth = width;
        activeHeight = height;
        startedAt = System.currentTimeMillis();
        phaseStartedAt = startedAt;
        running = true;
        store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend, "running", "");
        try {
            run(command, backend, "", budgetSeconds, capKb, freeFloorKb);
            if (cancelRequested) {
                store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend, "cancelled", "已由用户手动停止");
                TinyHttp.Answer stopped = TinyHttp.Answer.json("{\"error\":\"generation cancelled by user\",\"cancelled\":true}");
                stopped.code = 499;
                return stopped;
            }
            if (residencyKillKb > 0) {
                store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend,
                        "oom_guard", "已触发防崩溃内存保护，建议关闭后台应用或降低分辨率（1K 高清）后重试");
                TinyHttp.Answer guarded = TinyHttp.Answer.json(
                        "{\"error\":\"memory guard stopped the runtime to prevent reboot\",\"residency_kill_kb\":" + residencyKillKb + "}");
                guarded.code = 503;
                return guarded;
            }
            if (cpuFallbackKilled) {
                store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend,
                        "cpu_fallback", "检测到算子回退至 CPU，已自动终止以避免长时间卡死");
                TinyHttp.Answer fallback = TinyHttp.Answer.json(
                        "{\"error\":\"cpu fallback detected during diffusion; aborted\",\"cpu_fallback\":true,\"kill_reason\":\"" + escape(killReason) + "\"}");
                fallback.code = 503;
                return fallback;
            }
            boolean badPicture;
            if (useQnnVae) {
                badPicture = !runQnnVae(latentFile, picture);
            } else {
                badPicture = !picture.isFile() || PictureCheck.looksWrong(picture);
            }
            if (badPicture && !loraName.isEmpty()) {
                if (picture.isFile()) {
                    picture.delete();
                }
                if (latentFile.isFile()) {
                    latentFile.delete();
                }
                lastGpuOutput = lastRuntimeOutput;
                if (steps <= 8) {
                    Log.w(TAG, "the npu run with lora failed and the step budget depends on the lora");
                    store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend, "failed",
                            "风格模型未能加载，本次步数与它绑定，已中止以避免产出劣质图片");
                    TinyHttp.Answer needLora = TinyHttp.Answer.json(
                            "{\"error\":\"lora required for this step budget\",\"lora_required\":true,\"steps\":" + steps
                                    + ",\"runtime\":\"" + escapeTail(lastRuntimeOutput, 900) + "\"}");
                    needLora.code = 503;
                    return needLora;
                }
                Log.w(TAG, "the npu run with lora failed, retrying on npu without lora");
                List<String> retryCommand = buildNpuCommand(prompt, width, height, steps, seed, accel, "", 1.0, memAvailableMb(), picture, useQnnVae);
                unetDone = 0;
                unetPeak = 0.0;
                firstStepAt = 0;
                lastStepAt = 0;
                avgStepSec = 0.0;
                loraDropped = true;
                loraNotice = "LoRA 运行失败，已去掉 LoRA 在 NPU 上重试完成，本次成图未使用 LoRA";
                phaseStartedAt = System.currentTimeMillis();
                run(retryCommand, backend, "", budgetSeconds, capKb, freeFloorKb);
                if (cancelRequested) {
                    store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend, "cancelled", "已由用户手动停止");
                    TinyHttp.Answer stopped = TinyHttp.Answer.json("{\"error\":\"generation cancelled by user\",\"cancelled\":true}");
                    stopped.code = 499;
                    return stopped;
                }
                if (residencyKillKb > 0) {
                    store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend,
                            "oom_guard", "已触发防崩溃内存保护，建议关闭后台应用或降低分辨率（1K 高清）后重试");
                    TinyHttp.Answer guarded = TinyHttp.Answer.json(
                            "{\"error\":\"memory guard stopped the runtime to prevent reboot\",\"residency_kill_kb\":" + residencyKillKb + "}");
                    guarded.code = 503;
                    return guarded;
                }
                if (cpuFallbackKilled) {
                    store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend,
                            "cpu_fallback", "检测到算子回退至 CPU，已自动终止以避免长时间卡死");
                    TinyHttp.Answer fallback = TinyHttp.Answer.json(
                            "{\"error\":\"cpu fallback detected during diffusion; aborted\",\"cpu_fallback\":true,\"kill_reason\":\"" + escape(killReason) + "\"}");
                    fallback.code = 503;
                    return fallback;
                }
                if (useQnnVae) {
                    badPicture = !runQnnVae(latentFile, picture);
                } else {
                    badPicture = !picture.isFile() || PictureCheck.looksWrong(picture);
                }
            }
            if (badPicture) {
                store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend,
                        residencyKillKb > 0 ? "oom_guard" : "failed", "NPU 渲染未产出有效图片");
                TinyHttp.Answer broken = TinyHttp.Answer.json(
                        "{\"error\":\"npu runtime produced no valid picture\",\"cpu_allowed\":" + (CPU_ALLOWED ? "true" : "false")
                                + ",\"lora_dropped\":" + (loraDropped ? "true" : "false")
                                + ",\"residency_kill_kb\":" + residencyKillKb + ",\"runtime\":\""
                                + escape(lastRuntimeOutput) + "\"}");
                broken.code = 500;
                return broken;
            }
            store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend, "done", loraNotice);
            if (!benchmark) {
                saveToAlbumAsync(picture);
            }
            String imageUrl = "/gallery/" + picture.getName();
            StringBuilder item = new StringBuilder("{\"url\":\"").append(escape(imageUrl)).append("\"");
            if (wantB64) {
                item.append(",\"b64_json\":\"").append(base64(picture)).append("\"");
            }
            item.append("}");
            String usedLora = loraDropped ? "" : loraName;
            return TinyHttp.Answer.json("{\"created\":0,\"backend\":\"" + escape(actualBackend)
                    + "\",\"qnn_vae\":" + (useQnnVae ? "true" : "false")
                    + ",\"fell_back\":false"
                    + ",\"lora\":\"" + escape(usedLora) + "\""
                    + ",\"lora_dropped\":" + (loraDropped ? "true" : "false")
                    + ",\"lora_notice\":\"" + escape(loraNotice) + "\""
                    + ",\"segments\":" + segmentsUsed
                    + ",\"peak_rss_mb\":" + (peakRssKb / 1024)
                    + ",\"width\":" + width + ",\"height\":" + height
                    + ",\"url\":\"" + escape(imageUrl) + "\""
                    + ",\"filename\":\"" + escape(picture.getName()) + "\""
                    + ",\"data\":[" + item.toString() + "]}");
        } finally {
            if (latentFile.isFile()) {
                latentFile.delete();
            }
            running = false;
            startedAt = 0;
            phaseStartedAt = 0;
            activePhase = "idle";
        }
    }

    private List<String> buildNpuCommand(
            String prompt, int width, int height, int steps, int seed,
            String accel, String loraName, double loraStrength, long availableMb, File picture, boolean useQnnVae) {
        List<String> command = new ArrayList<String>();
        command.add(hexBinary().getAbsolutePath());
        command.add("--mmap");
        command.add("--diffusion-model");
        command.add(store.activeMoss().getAbsolutePath());
        command.add("--llm");
        command.add(store.textEncoder().getAbsolutePath());
        command.add("--vae");
        command.add(store.mossVae().getAbsolutePath());
        if (store.mossTokenizer().isFile()) {
            command.add("--tokenizer");
            command.add(store.mossTokenizer().getAbsolutePath());
        }
        int cores = Math.max(4, Math.min(8, Runtime.getRuntime().availableProcessors()));
        command.add("-t");
        command.add(String.valueOf(cores));
        command.add("--backend");
        command.add("diffusion=HTP0,te=HTP0,vae=cpu");
        command.add("--flash-attn");
        command.add("off,diffusion=on");
        command.add("--tensor-type-rules");
        command.add("^vae\\.=f16");
        if ("turbo".equals(accel)) {
            command.add("--cfg-scale");
            command.add("1.0");
        } else {
            command.add("--cfg-scale");
            command.add("3.0");
            String schedule = NpuPlan.guidanceSchedule(accel, steps);
            if (!schedule.isEmpty()) {
                command.add("--extra-sample-args");
                command.add("guidance_schedule=" + schedule);
            }
        }
        if (steps <= 8) {
            command.add("--flow-shift");
            command.add("3.0");
        }
        if (!useQnnVae && (NpuPlan.needsTiling(width, height) || (availableMb > 0 && availableMb < 3500))) {
            command.add("--vae-tiling");
            command.add("--vae-tile-size");
            command.add("512");
        }
        String effectivePrompt = prompt;
        List<String> enabledLoras = new ArrayList<String>();
        if (loraName != null && !loraName.isEmpty()) {
            enabledLoras.add(loraName);
        }
        List<String> storedActive = store.activeLoras();
        for (int i = 0; i < storedActive.size(); i++) {
            String nm = storedActive.get(i);
            if (!enabledLoras.contains(nm)) {
                enabledLoras.add(nm);
            }
        }
        if (!enabledLoras.isEmpty()) {
            command.add("--lora-model-dir");
            command.add(store.loras().getAbsolutePath());
            for (int i = 0; i < enabledLoras.size(); i++) {
                String nm = enabledLoras.get(i);
                double st = (i == 0 && nm.equals(loraName)) ? loraStrength : store.loraStrength(nm);
                String trigger = store.loraTrigger(nm);
                if (!trigger.isEmpty() && !effectivePrompt.toLowerCase(Locale.US).contains(trigger.toLowerCase(Locale.US))) {
                    effectivePrompt = trigger + ", " + effectivePrompt;
                }
                effectivePrompt = effectivePrompt + " <lora:" + nm + ":"
                        + String.format(Locale.US, "%.2f", st) + ">";
            }
        }
        command.add("-H");
        command.add(String.valueOf(height));
        command.add("-W");
        command.add(String.valueOf(width));
        command.add("-p");
        command.add(effectivePrompt);
        command.add("--steps");
        command.add(String.valueOf(steps));
        command.add("-s");
        command.add(String.valueOf(seed));
        command.add("-o");
        command.add(picture.getAbsolutePath());
        command.add("--log-level");
        command.add("info");
        return command;
    }

    private TinyHttp.Answer generateVulkan(String text) {
        try {
            JSONObject body = new JSONObject(text);
            JSONObject snap = vkStore.settingsSnapshot();
            String reqQuant = CompiledStore.normalizeQuant(body.optString("quant", snap.optString("quant", CompiledStore.DEFAULT_QUANT)));
            String reqCheckpoint = body.optString("checkpoint", snap.optString("active_checkpoint", ""));
            if (!vkStore.isReadyFor(reqQuant, reqCheckpoint)) {
                return TinyHttp.Answer.jsonError(503, "Vulkan 模型尚未预编译就绪，请先下载或预编译模型");
            }
            if (!vkJobActive.compareAndSet(false, true)) {
                return TinyHttp.Answer.jsonError(409, "已有任务正在运行");
            }
            vkGenerating.set(true);
            vkCancelFlag.set(false);
            vkLastError = "";
            vkLastLogs = "";

            final VkPipeline.Request job = new VkPipeline.Request();
            job.jobId = "vk-" + System.currentTimeMillis();
            job.prompt = body.optString("prompt", "");
            if (job.prompt.isEmpty()) {
                job.prompt = "a lovely cat";
            }
            job.negativePrompt = body.optString("negative_prompt", "");
            String reqTier = body.optString("tier", snap.optString("tier", "512"));
            if ("hd".equals(reqTier)) {
                reqTier = "1024";
            }
            if (!isKnownTier(reqTier)) {
                throw new IllegalArgumentException("未知的像素档位: " + reqTier);
            }
            job.tier = CompiledStore.normalizeTier(reqTier);
            String aspect = body.optString("aspect", store.aspect());
            int[] dims = computeVkTierDims(aspect, job.tier);
            job.width = body.optInt("width", dims[0]);
            job.height = body.optInt("height", dims[1]);
            final boolean useLoras = body.optBoolean("use_loras", true);
            boolean hasAccelLora = false;
            boolean hasFourStepAccelLora = false;
            if (useLoras) {
                List<String> enabledLoras = store.activeLoras();
                for (int i = 0; i < enabledLoras.size(); i++) {
                    String nm = enabledLoras.get(i);
                    File lf = store.loraFile(nm);
                    if (lf != null && lf.isFile()) {
                        float st = (float) store.loraStrength(nm);
                        job.loras.add(new CompiledStore.LoraItem(lf, nm, st));
                        if (ModelStore.isAccelLoraName(nm)) {
                            hasAccelLora = true;
                        }
                        if (ModelStore.isFourStepAccelLoraName(nm)) {
                            hasFourStepAccelLora = true;
                        }
                        String trig = store.loraTrigger(nm);
                        if (!trig.isEmpty() && !job.prompt.toLowerCase(Locale.US).contains(trig.toLowerCase(Locale.US))) {
                            job.prompt = trig + ", " + job.prompt;
                        }
                    }
                }
            }
            String resolvedAccel = body.has("accel")
                    ? body.optString("accel", store.accel())
                    : (hasAccelLora && "full".equals(store.accel()) ? "turbo" : store.accel());
            job.accel = resolvedAccel;
            int defaultSteps = "turbo".equals(resolvedAccel)
                    ? (hasFourStepAccelLora ? 4 : 8)
                    : ("hybrid".equals(resolvedAccel) ? 8 : ("guided".equals(resolvedAccel) ? 12 : snap.optInt("steps", 25)));
            job.steps = body.has("steps") ? body.optInt("steps", defaultSteps) : defaultSteps;
            float defaultCfg = "turbo".equals(resolvedAccel) ? 1.0f : 3.0f;
            job.cfg = body.has("cfg") ? (float) body.optDouble("cfg", defaultCfg) : defaultCfg;
            long reqSeed = body.optLong("seed", snap.optLong("seed", -1L));
            job.seed = reqSeed >= 0 ? reqSeed : Math.abs(new SecureRandom().nextLong() % 1000000000L);
            job.quant = reqQuant;
            job.checkpointId = reqCheckpoint;
            job.keepDitResident = body.optBoolean("keep_dit_resident", true);
            job.trace = body.optBoolean("trace", true);
            final boolean saveGallery = body.optBoolean("save_gallery", true);
            final boolean async = body.optBoolean("async", false);
            final boolean wantB64 = body.optBoolean("include_b64", false) || text.contains("\"b64_json\"");

            String resolvedCkpt = (reqCheckpoint == null || reqCheckpoint.isEmpty()) ? vkStore.activeCheckpointId() : reqCheckpoint;
            vkUsingFastDit = NativeFastDit.isAvailable() && vkStore.rawDitFile(resolvedCkpt) != null;
            vkLastJobId = job.jobId;
            vkMode = "generate";
            vkPhase = "starting";
            vkPercent = 1;
            vkDetail = "正在启动 Vulkan 生成任务";
            vkEtaSec = 0L;
            vkEtaUpdatedAt = 0L;
            startedAt = System.currentTimeMillis();
            phaseStartedAt = startedAt;
            activeSteps = job.steps;
            activeWidth = job.width;
            activeHeight = job.height;
            unetDone = 0;
            firstStepAt = 0;
            lastStepAt = 0;
            avgStepSec = 0.0;
            actualBackend = vkUsingFastDit ? "nnapi_fast_dit" : ("vulkan:" + job.quant);
            long initRss = Math.max(0L, VkPipeline.readProcKb("/proc/self/status", "VmRSS:"));
            long initHwm = Math.max(0L, VkPipeline.readProcKb("/proc/self/status", "VmHWM:"));
            currentRssKb = initRss;
            peakRssKb = Math.max(initRss, initHwm);
            store.saveJob(job.prompt, aspect, job.tier, job.width, job.height, job.steps, (int) (job.seed & 0x7FFFFFFFL), "vulkan", "running", "");

            if (async) {
                final String finalAspect = aspect;
                Thread worker = new Thread(new Runnable() {
                    @Override
                    public void run() {
                        runVkJob(job, finalAspect, saveGallery);
                    }
                });
                worker.setDaemon(true);
                worker.start();
                return TinyHttp.Answer.json("{\"ok\":true,\"status\":\"started\",\"job_id\":\"" + escape(job.jobId) + "\",\"seed\":" + job.seed + "}");
            }

            VkPipeline.Result res = runVkJob(job, aspect, saveGallery);
            if (res == null) {
                return TinyHttp.Answer.jsonError(500, vkLastError);
            }
            JSONObject resp = new JSONObject();
            JSONArray data = new JSONArray();
            JSONObject item = new JSONObject();
            if (!vkLastImageName.isEmpty()) {
                item.put("url", "/gallery/" + vkLastImageName);
                resp.put("url", "/gallery/" + vkLastImageName);
                resp.put("filename", vkLastImageName);
            }
            if (wantB64 || !saveGallery) {
                item.put("b64_json", Base64.encodeToString(res.png, Base64.NO_WRAP));
            }
            data.put(item);
            resp.put("data", data);
            resp.put("job_id", res.jobId);
            resp.put("backend", "vulkan");
            resp.put("quant", job.quant);
            resp.put("width", res.width);
            resp.put("height", res.height);
            resp.put("elapsed_ms", res.elapsedMs);
            resp.put("te_ms", res.teMs);
            resp.put("dit_ms", res.ditMs);
            resp.put("vae_ms", res.vaeMs);
            resp.put("vm_hwm_kb", res.vmHwmKb);
            resp.put("healthy", res.pixelHealthy);
            return TinyHttp.Answer.json(resp.toString());
        } catch (Exception e) {
            startedAt = 0;
            phaseStartedAt = 0;
            activeSteps = 0;
            activeWidth = 0;
            activeHeight = 0;
            unetDone = 0;
            avgStepSec = 0.0;
            vkEtaSec = 0L;
            vkEtaUpdatedAt = 0L;
            vkUsingFastDit = false;
            vkMode = "idle";
            vkJobActive.set(false);
            vkGenerating.set(false);
            return TinyHttp.Answer.jsonError(400, String.valueOf(e.getMessage()));
        }
    }

    private int[] computeVkTierDims(String aspect, String tier) {
        String[] parts = String.valueOf(aspect).split(":");
        int rw = 1;
        int rh = 1;
        if (parts.length == 2) {
            try {
                rw = Math.max(1, Integer.parseInt(parts[0]));
                rh = Math.max(1, Integer.parseInt(parts[1]));
            } catch (NumberFormatException ignored) {
            }
        }
        int hwCap = vkStore.tierHwCap(tier);
        int targetPx = hwCap * 256;
        int w = (int) (Math.round(Math.sqrt((double) targetPx * rw / rh) / 16.0) * 16);
        int h = (int) (Math.round(Math.sqrt((double) targetPx * rh / rw) / 16.0) * 16);
        w = Math.max(256, Math.min(2048, w));
        h = Math.max(256, Math.min(2048, h));
        while ((w / 16) * (h / 16) > hwCap) {
            if (w >= h && w > 256) w -= 16;
            else if (h > 256) h -= 16;
            else break;
        }
        return new int[]{w, h};
    }

    private VkPipeline.Result runVkJob(final VkPipeline.Request job, String aspect, boolean saveGallery) {
        PowerManager.WakeLock wakeLock = acquireWakeLock("at2i:vkgen", 120L * 60L * 1000L);
        try {
            final StringBuilder logAcc = new StringBuilder();
            final long[] denoiseStartedAt = new long[]{0L};
            VkPipeline.Result res = vkPipeline.generate(job, vkCancelFlag, new VkPipeline.Listener() {
                @Override
                public void onProgress(String ph, int pct, String dt, long eta) {
                    long now = System.currentTimeMillis();
                    vkPhase = ph;
                    vkPercent = pct;
                    vkDetail = dt;
                    vkEtaSec = eta;
                    vkEtaUpdatedAt = eta > 0 ? now : 0L;
                    if ("denoise".equals(ph)) {
                        int curStep = parseVkDenoiseStep(dt);
                        if (curStep == 1 && denoiseStartedAt[0] == 0L) {
                            denoiseStartedAt[0] = now;
                        }
                        int completed = Math.max(0, curStep - 1);
                        if (completed > unetDone) {
                            unetDone = completed;
                            if (firstStepAt == 0L) {
                                firstStepAt = now;
                            }
                            lastStepAt = now;
                            long base = denoiseStartedAt[0] > 0L ? denoiseStartedAt[0] : startedAt;
                            if (base > 0L) {
                                avgStepSec = Math.max(0.1, ((now - base) / 1000.0) / completed);
                            }
                        }
                    } else if ("vae".equals(ph) || "done".equals(ph)) {
                        unetDone = job.steps;
                        if (denoiseStartedAt[0] > 0L && job.steps > 0) {
                            avgStepSec = Math.max(0.1, ((now - denoiseStartedAt[0]) / 1000.0) / job.steps);
                        }
                    }
                    long selfRss = Math.max(0L, VkPipeline.readProcKb("/proc/self/status", "VmRSS:"));
                    long selfHwm = Math.max(0L, VkPipeline.readProcKb("/proc/self/status", "VmHWM:"));
                    if (selfRss > 0) {
                        currentRssKb = selfRss;
                    }
                    if (selfHwm > peakRssKb) {
                        peakRssKb = selfHwm;
                    }
                    if (selfRss > peakRssKb) {
                        peakRssKb = selfRss;
                    }
                }

                @Override
                public void onLog(String line) {
                    logAcc.append(line).append("\n");
                    vkLastLogs = logAcc.toString();
                }
            });
            if (saveGallery) {
                String fileName = "at2i-vk-" + System.currentTimeMillis() + ".png";
                File out = new File(store.out(), fileName);
                FileOutputStream fos = new FileOutputStream(out);
                try {
                    fos.write(res.png);
                    fos.getFD().sync();
                } finally {
                    fos.close();
                }
                vkLastImageName = fileName;
                saveToAlbumAsync(out);
            } else {
                vkLastImageName = "";
            }
            vkLastTeMs = res.teMs;
            vkLastDitMs = res.ditMs;
            vkLastVaeMs = res.vaeMs;
            vkLastTotalMs = res.elapsedMs;
            vkLastVmHwmKb = res.vmHwmKb;
            vkLastHealthy = res.pixelHealthy;
            vkLastLogs = res.logs;
            saveTraceJson(res.jobId, res.traceJson);
            store.saveJob(job.prompt, aspect, job.tier, job.width, job.height, job.steps, (int) (job.seed & 0x7FFFFFFFL), "vulkan", "done", "");
            vkMode = "idle";
            vkPhase = "done";
            vkPercent = 100;
            vkDetail = res.pixelHealthy ? "出图完成" : "出图完成（像素异常警告）";
            return res;
        } catch (InterruptedException e) {
            vkLastError = "已取消";
            store.saveJob(job.prompt, aspect, job.tier, job.width, job.height, job.steps, (int) (job.seed & 0x7FFFFFFFL), "vulkan", "cancelled", "已由用户手动停止");
            vkMode = "idle";
            vkPhase = "cancelled";
            vkDetail = "已取消生成";
            return null;
        } catch (Throwable t) {
            vkLastError = String.valueOf(t.getMessage());
            vkLastLogs = vkLastLogs + "\nERROR: " + t.getClass().getSimpleName() + ": " + vkLastError;
            store.saveJob(job.prompt, aspect, job.tier, job.width, job.height, job.steps, (int) (job.seed & 0x7FFFFFFFL), "vulkan", "failed", vkLastError);
            vkMode = "idle";
            vkPhase = "error";
            vkDetail = "生成失败：" + vkLastError;
            Log.e(TAG, "vk generation failed", t);
            return null;
        } finally {
            releaseWakeLock(wakeLock);
            startedAt = 0;
            phaseStartedAt = 0;
            activeSteps = 0;
            activeWidth = 0;
            activeHeight = 0;
            unetDone = 0;
            firstStepAt = 0;
            lastStepAt = 0;
            avgStepSec = 0.0;
            vkEtaSec = 0L;
            vkEtaUpdatedAt = 0L;
            vkUsingFastDit = false;
            vkMode = "idle";
            vkJobActive.set(false);
            vkGenerating.set(false);
        }
    }

    private TinyHttp.Answer save(TinyHttp.Request incoming) throws Exception {
        String text = new String(incoming.body, StandardCharsets.UTF_8);
        String encoded = field(text, "b64");
        byte[] raw = android.util.Base64.decode(encoded, android.util.Base64.DEFAULT);
        if (raw.length == 0) {
            TinyHttp.Answer bad = TinyHttp.Answer.json("{\"error\":\"no image\"}");
            bad.code = 400;
            return bad;
        }
        String stamp = new java.text.SimpleDateFormat("yyyyMMdd-HHmmss").format(new java.util.Date());
        File picture = new File(store.out(), "at2i-" + stamp + ".png");
        java.io.FileOutputStream output = new java.io.FileOutputStream(picture);
        output.write(raw);
        output.close();
        saveToAlbum(picture);
        return TinyHttp.Answer.json("{\"path\":\"" + escape(picture.getAbsolutePath()) + "\"}");
    }

    private void saveToAlbumAsync(final File picture) {
        Thread worker = new Thread(new Runnable() {
            @Override
            public void run() {
                saveToAlbum(picture);
            }
        });
        worker.setDaemon(true);
        worker.start();
    }

    private boolean runQnnVae(File latentFile, File picture) {
        if (!latentFile.isFile() || latentFile.length() < 16) {
            lastRuntimeOutput = lastRuntimeOutput + "\nqnn-vae: latent missing";
            return false;
        }
        File decoder = store.qnnVaeBinary();
        File ctx = store.qnnVaeContext();
        if (!decoder.isFile() || !ctx.isFile()) {
            lastRuntimeOutput = lastRuntimeOutput + "\nqnn-vae: binary or context missing";
            return false;
        }
        activePhase = "vae_decode";
        try {
            List<String> cmd = new ArrayList<String>();
            cmd.add(decoder.getAbsolutePath());
            cmd.add(ctx.getAbsolutePath());
            cmd.add(latentFile.getAbsolutePath());
            cmd.add(picture.getAbsolutePath());
            cmd.add("8");
            ProcessBuilder builder = new ProcessBuilder(cmd);
            builder.redirectErrorStream(true);
            builder.directory(store.root());
            String libDir = context.getApplicationInfo().nativeLibraryDir;
            builder.environment().put("LD_LIBRARY_PATH", libDir + ":/system/lib64");
            builder.environment().put("ADSP_LIBRARY_PATH", libDir + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp");
            Process process = builder.start();
            activeProcess = process;
            BufferedReader reader = new BufferedReader(new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8));
            StringBuilder out = new StringBuilder();
            String line;
            boolean okLine = false;
            int badFp = -1;
            double stdFull = 0.0;
            double stdRatio = 0.0;
            while ((line = reader.readLine()) != null) {
                Log.i(TAG, "qnn-vae: " + line);
                out.append(line).append('\n');
                if (line.startsWith("QNN_VAE_OK")) {
                    okLine = true;
                    badFp = parseIntToken(line, "bad_fp=", 0);
                    stdFull = parseDoubleToken(line, "std_full=", 0.0);
                    stdRatio = parseDoubleToken(line, "std_ratio=", 0.0);
                }
            }
            reader.close();
            boolean finished = process.waitFor(120, TimeUnit.SECONDS);
            if (!finished) {
                process.destroyForcibly();
                lastRuntimeOutput = lastRuntimeOutput + "\nqnn-vae timeout\n" + out.toString();
                return false;
            }
            int code = process.exitValue();
            if (code != 0 || !okLine || !picture.isFile() || picture.length() < 1000) {
                lastRuntimeOutput = lastRuntimeOutput + "\nqnn-vae rc=" + code + "\n" + out.toString();
                return false;
            }
            if (badFp > 0 || stdFull < 1.0 || stdRatio < 0.6) {
                lastRuntimeOutput = lastRuntimeOutput + "\nqnn-vae rgb check failed: " + out.toString();
                return false;
            }
            return true;
        } catch (Exception error) {
            Log.e(TAG, "qnn-vae failed", error);
            lastRuntimeOutput = lastRuntimeOutput + "\nqnn-vae error: " + error.toString();
            return false;
        } finally {
            activeProcess = null;
        }
    }

    private static int parseIntToken(String line, String prefix, int fallback) {
        int idx = line.indexOf(prefix);
        if (idx < 0) {
            return fallback;
        }
        int start = idx + prefix.length();
        int end = start;
        while (end < line.length() && !Character.isWhitespace(line.charAt(end))) {
            end++;
        }
        try {
            return Integer.parseInt(line.substring(start, end));
        } catch (Exception ignored) {
            return fallback;
        }
    }

    private static double parseDoubleToken(String line, String prefix, double fallback) {
        int idx = line.indexOf(prefix);
        if (idx < 0) {
            return fallback;
        }
        int start = idx + prefix.length();
        int end = start;
        while (end < line.length() && !Character.isWhitespace(line.charAt(end))) {
            end++;
        }
        try {
            return Double.parseDouble(line.substring(start, end));
        } catch (Exception ignored) {
            return fallback;
        }
    }

    private void saveToAlbum(File picture) {
        try {
            android.content.ContentValues values = new android.content.ContentValues();
            values.put(android.provider.MediaStore.Images.Media.DISPLAY_NAME, picture.getName());
            values.put(android.provider.MediaStore.Images.Media.MIME_TYPE, "image/png");
            values.put(android.provider.MediaStore.Images.Media.RELATIVE_PATH,
                    android.os.Environment.DIRECTORY_PICTURES + "/at2i");
            android.net.Uri uri = context.getContentResolver().insert(
                    android.provider.MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
            if (uri == null) {
                return;
            }
            java.io.InputStream input = new java.io.FileInputStream(picture);
            java.io.OutputStream output = context.getContentResolver().openOutputStream(uri);
            byte[] buffer = new byte[65536];
            int read;
            while ((read = input.read(buffer)) > 0) {
                output.write(buffer, 0, read);
            }
            output.close();
            input.close();
            Log.i(TAG, "saved into the album: " + uri);
        } catch (Exception error) {
            Log.e(TAG, "could not save into the album", error);
        }
    }

    private static List<String[]> parseEnv(String text) {
        List<String[]> out = new ArrayList<String[]>();
        if (text == null || text.isEmpty()) {
            return out;
        }
        String[] parts = text.split("[;,]");
        for (int i = 0; i < parts.length && out.size() < 8; i++) {
            String item = parts[i].trim();
            int eq = item.indexOf('=');
            if (eq <= 0 || eq == item.length() - 1) {
                continue;
            }
            String key = item.substring(0, eq).trim();
            String value = item.substring(eq + 1).trim();
            if (!key.startsWith("GGML_")) {
                continue;
            }
            if (!key.matches("[A-Z0-9_]+") || value.length() > 32) {
                continue;
            }
            out.add(new String[]{key, value});
        }
        return out;
    }

    private File hexBinary() {
        File library = new File(context.getApplicationInfo().nativeLibraryDir, "libat2ihex.so");
        if (library.isFile()) {
            return library;
        }
        return store.binary();
    }

    private String devices() {
        long now = System.currentTimeMillis();
        if (devicesJson != null && now - devicesAt < 60000L) {
            return devicesJson;
        }
        StringBuilder text = new StringBuilder();
        boolean ok = false;
        try {
            List<String> command = new ArrayList<String>();
            command.add(hexBinary().getAbsolutePath());
            command.add("--list-devices");
            ProcessBuilder builder = new ProcessBuilder(command);
            builder.redirectErrorStream(true);
            builder.directory(store.root());
            builder.environment().put("LD_LIBRARY_PATH", context.getApplicationInfo().nativeLibraryDir + ":/system/lib64");
            builder.environment().put("GGML_HEXAGON_ARCH", "v79");
            builder.environment().put("GGML_HEXAGON_LIBHTP_DIR", context.getApplicationInfo().nativeLibraryDir);
            Process process = builder.start();
            BufferedReader reader = new BufferedReader(new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8));
            String line;
            while ((line = reader.readLine()) != null && text.length() < 3000) {
                text.append(line).append('\n');
            }
            reader.close();
            ok = process.waitFor(45, TimeUnit.SECONDS);
            if (ok) {
                ok = process.exitValue() == 0;
            } else {
                process.destroy();
            }
        } catch (Exception error) {
            text.append(error.toString());
        }
        devicesAt = now;
        devicesJson = "{\"ok\":" + (ok ? "true" : "false") + ",\"text\":\"" + escape(text.toString()) + "\"}";
        return devicesJson;
    }

    private String run(List<String> command, String backend, String gpuFlags, long budgetSeconds, long capKb, long freeFloorKb) throws Exception {
        ProcessBuilder builder = new ProcessBuilder(command);
        builder.redirectErrorStream(true);
        builder.directory(store.root());
        builder.environment().put("LD_LIBRARY_PATH", context.getApplicationInfo().nativeLibraryDir + ":/system/lib64");
        builder.environment().put("GGML_HEXAGON_ARCH", "v79");
        builder.environment().put("GGML_HEXAGON_LIBHTP_DIR", context.getApplicationInfo().nativeLibraryDir);
        builder.environment().put("GGML_HEXAGON_MBUF", "1G,1G");
        builder.environment().put("SD_RAM_HEADROOM_MB", "640");
        if ("htp".equals(backend)) {
            builder.environment().put("GGML_HEXAGON_RT_REPACK", "0");
        }
        for (int i = 0; i < extraEnv.size(); i++) {
            builder.environment().put(extraEnv.get(i)[0], extraEnv.get(i)[1]);
        }
        activePhase = "loading";
        Log.i(TAG, "starting the runtime: " + command);
        Process process = builder.start();
        activeProcess = process;
        Log.i(TAG, "the runtime started");
        final Process watched = process;
        final long rssCapKb = capKb;
        final long minFreeKb = freeFloorKb;
        final String binaryPath = command.get(0);
        Thread guard = new Thread(new Runnable() {
            @Override
            public void run() {
                int strikes = 0;
                int cpuStrikes = 0;
                long prevPid = -1;
                long prevTicks = -1;
                long prevTs = 0;
                while (watched.isAlive()) {
                    long pid = findRuntimePid(binaryPath);
                    if (pid > 0) {
                        activeRuntimePid = pid;
                    }
                    long rssKb = processRssKb(pid);
                    if (rssKb > 0) {
                        currentRssKb = rssKb;
                    }
                    if (rssKb > peakRssKb) {
                        peakRssKb = rssKb;
                    }
                    long freeKb = memAvailableMb() * 1024;
                    if (rssKb > rssCapKb || (freeKb >= 0 && freeKb < minFreeKb)) {
                        strikes++;
                        if (strikes >= 2 || (freeKb >= 0 && freeKb < 256L * 1024)) {
                            residencyKillKb = rssKb > 0 ? rssKb : 1;
                            killReason = "rss=" + rssKb + "k free=" + (freeKb / 1024) + "MB cap=" + (rssCapKb / 1024) + "MB floor=" + (minFreeKb / 1024) + "MB";
                            Log.e(TAG, "the runtime blew its memory budget, rss " + rssKb + " kB free " + freeKb + " kB");
                            watched.destroyForcibly();
                            return;
                        }
                    } else {
                        strikes = 0;
                    }
                    long nowTs = System.currentTimeMillis();
                    long ticks = processCpuTicks(pid);
                    if (pid > 0 && ticks >= 0 && pid == prevPid && prevTicks >= 0 && nowTs > prevTs) {
                        long cpuPct = ((ticks - prevTicks) * 1000L) / (nowTs - prevTs);
                        if ("diffusion".equals(activePhase) && cpuPct >= 350L) {
                            cpuStrikes++;
                            if (cpuStrikes >= 20) {
                                cpuFallbackKilled = true;
                                killReason = "cpu_fallback=" + cpuPct + "% phase=diffusion";
                                Log.e(TAG, "cpu fallback watchdog triggered: " + killReason);
                                watched.destroyForcibly();
                                return;
                            }
                        } else {
                            cpuStrikes = 0;
                        }
                    } else {
                        cpuStrikes = 0;
                    }
                    prevPid = pid;
                    prevTicks = ticks;
                    prevTs = nowTs;
                    try {
                        Thread.sleep(1000);
                    } catch (InterruptedException error) {
                        return;
                    }
                }
            }
        });
        guard.setDaemon(true);
        guard.start();
        BufferedReader reader = new BufferedReader(new InputStreamReader(process.getInputStream()));
        String line;
        StringBuilder head = new StringBuilder();
        StringBuilder vkDiag = new StringBuilder();
        StringBuilder tail = new StringBuilder();
        try {
            while ((line = reader.readLine()) != null) {
            Log.i(TAG, "runtime: " + line);
            if (head.length() < 4000) {
                head.append(line).append('\n');
            }
            if (line.contains("ggml_vulkan") || line.contains("Adreno") || line.contains("GFLOP")
                    || line.contains("MUL_MAT") || line.contains("FLASH_ATTN") || line.contains("CPY")
                    || line.contains("taking ") || line.contains("ms/")) {
                if (vkDiag.length() < 12000) {
                    vkDiag.append(line).append('\n');
                }
            }
            if (line.contains("get_learned_condition") || line.contains("computing condition graph")) {
                activePhase = "text_encode";
            } else if (line.contains("decoding 1 latents") || line.contains("VAE decode") || line.contains("vae decode graph")) {
                activePhase = "vae_decode";
            } else if (line.contains("MOSS-Image using") || line.contains("unet out:") || line.contains("sampling started") || line.contains("sampling") || line.contains("s/it") || line.contains("it/s")) {
                activePhase = "diffusion";
            } else if (line.contains("loading tensors")) {
                activePhase = "loading";
            }
            unetPeak = Math.max(unetPeak, unetPeakIn(line));
            int progressed = stepProgressIn(line, activeSteps);
            if (line.contains("unet out:")) {
                long now = System.currentTimeMillis();
                unetDone++;
                long baseStart = phaseStartedAt > 0 ? phaseStartedAt : startedAt;
                if (unetDone == 1) {
                    firstStepAt = now;
                    lastStepAt = now;
                    avgStepSec = Math.max(1.0, (now - baseStart) / 1000.0);
                } else {
                    lastStepAt = now;
                    avgStepSec = Math.max(1.0, ((now - firstStepAt) / 1000.0) / (unetDone - 1));
                }
            } else if (progressed > unetDone) {
                long now = System.currentTimeMillis();
                unetDone = progressed;
                long baseStart = phaseStartedAt > 0 ? phaseStartedAt : startedAt;
                if (firstStepAt == 0) {
                    firstStepAt = now;
                    lastStepAt = now;
                    avgStepSec = Math.max(1.0, (now - baseStart) / 1000.0 / Math.max(1, unetDone));
                } else {
                    lastStepAt = now;
                    avgStepSec = Math.max(1.0, ((now - firstStepAt) / 1000.0) / Math.max(1, unetDone - 1));
                }
            }
            int segs = segmentsIn(line);
            if (segs > 0) {
                segmentsUsed = segs;
            }
            tail.append(line).append('\n');
            if (tail.length() > 4000) {
                tail.delete(0, tail.length() - 4000);
            }
            }
        } catch (IOException error) {
            if (residencyKillKb == 0 && !cpuFallbackKilled && !cancelRequested) {
                throw error;
            }
        }
        firstRuntimeOutput = head.toString();
        vkDiagOutput = vkDiag.toString();
        lastRuntimeOutput = tail.toString();
        if (!process.waitFor(budgetSeconds, java.util.concurrent.TimeUnit.SECONDS)) {
            process.destroyForcibly();
            Log.e(TAG, "the runtime did not finish in time");
        }
        try {
            lastExitCode = process.exitValue();
        } catch (IllegalThreadStateException still) {
            lastExitCode = -1;
        }
        activeProcess = null;
        activeRuntimePid = -1;
        currentRssKb = 0;
        return "";
    }

    private static long memTotalMb() {
        try {
            java.io.BufferedReader reader = new java.io.BufferedReader(new java.io.FileReader("/proc/meminfo"));
            try {
                String line;
                while ((line = reader.readLine()) != null) {
                    if (!line.startsWith("MemTotal:")) {
                        continue;
                    }
                    return Long.parseLong(line.replaceAll("[^0-9]", "")) / 1024;
                }
            } finally {
                reader.close();
            }
        } catch (Exception error) {
            return -1;
        }
        return -1;
    }

    private static long memAvailableMb() {
        try {
            java.io.BufferedReader reader = new java.io.BufferedReader(new java.io.FileReader("/proc/meminfo"));
            try {
                String line;
                while ((line = reader.readLine()) != null) {
                    if (!line.startsWith("MemAvailable:")) {
                        continue;
                    }
                    return Long.parseLong(line.replaceAll("[^0-9]", "")) / 1024;
                }
            } finally {
                reader.close();
            }
        } catch (Exception error) {
            return -1;
        }
        return -1;
    }

    private static long findRuntimePid(String binaryPath) {
        try {
            String[] entries = new File("/proc").list();
            if (entries == null) {
                return -1;
            }
            for (String entry : entries) {
                if (!entry.matches("[0-9]+")) {
                    continue;
                }
                java.io.BufferedReader reader = new java.io.BufferedReader(new java.io.FileReader("/proc/" + entry + "/cmdline"));
                String line = reader.readLine();
                reader.close();
                if (line != null && line.startsWith(binaryPath)) {
                    return Long.parseLong(entry);
                }
            }
        } catch (Exception error) {
            return -1;
        }
        return -1;
    }

    private static long processRssKb(long pid) {
        if (pid <= 0) {
            return 0;
        }
        try {
            java.io.BufferedReader reader = new java.io.BufferedReader(new java.io.FileReader("/proc/" + pid + "/status"));
            try {
                String line;
                while ((line = reader.readLine()) != null) {
                    if (!line.startsWith("VmRSS:")) {
                        continue;
                    }
                    return Long.parseLong(line.replaceAll("[^0-9]", ""));
                }
            } finally {
                reader.close();
            }
        } catch (Exception error) {
            return 0;
        }
        return 0;
    }

    private static long processCpuTicks(long pid) {
        if (pid <= 0) {
            return -1;
        }
        try {
            java.io.BufferedReader reader = new java.io.BufferedReader(new java.io.FileReader("/proc/" + pid + "/stat"));
            try {
                String line = reader.readLine();
                if (line == null) {
                    return -1;
                }
                int rparen = line.lastIndexOf(')');
                if (rparen < 0 || rparen + 2 >= line.length()) {
                    return -1;
                }
                String[] parts = line.substring(rparen + 2).trim().split("\\s+");
                if (parts.length < 13) {
                    return -1;
                }
                return Long.parseLong(parts[11]) + Long.parseLong(parts[12]);
            } finally {
                reader.close();
            }
        } catch (Exception error) {
            return -1;
        }
    }

    private static String firstRuntimeOutput = "";

    private static String vkDiagOutput = "";

    private static String lastRuntimeOutput = "";

    private static String lastGpuOutput = "";

    private static volatile Process activeProcess = null;

    private static volatile boolean cancelRequested = false;

    private static volatile long currentRssKb = 0;

    private static String escapeTail(String text, int limit) {
        if (text == null) {
            return "";
        }
        String slice = text.length() > limit ? text.substring(text.length() - limit) : text;
        StringBuilder safe = new StringBuilder();
        for (int i = 0; i < slice.length(); i++) {
            char one = slice.charAt(i);
            if (one == '"' || one == '\\') {
                safe.append('\\').append(one);
            } else if (one == '\n' || one == '\r') {
                safe.append(' ');
            } else if (one >= ' ') {
                safe.append(one);
            }
        }
        return safe.toString();
    }

    private static String escape(String text) {
        StringBuilder safe = new StringBuilder();
        for (int i = 0; i < text.length() && i < 2000; i++) {
            char one = text.charAt(i);
            if (one == '"' || one == '\\') {
                safe.append('\\').append(one);
            } else if (one == '\n' || one == '\r') {
                safe.append(' ');
            } else if (one >= ' ') {
                safe.append(one);
            }
        }
        return safe.toString();
    }

    private static double unetPeak = 0.0;

    private static int unetDone = 0;

    private static volatile long firstStepAt = 0;

    private static volatile long lastStepAt = 0;

    private static volatile double avgStepSec = 0.0;

    private static int activeSteps = 0;

    private static int activeWidth = 0;

    private static int activeHeight = 0;

    private static volatile long startedAt = 0;

    private static volatile long phaseStartedAt = 0;

    private static volatile long activeRuntimePid = -1;

    private static volatile boolean running = false;

    private static final AtomicBoolean BUSY = new AtomicBoolean(false);

    private static volatile long residencyKillKb = 0;
    private static volatile boolean cpuFallbackKilled = false;
    private static volatile String killReason = "";
    private static volatile int lastExitCode = -999;
    private static volatile List<String[]> extraEnv = new ArrayList<String[]>();

    private static volatile long peakRssKb = 0;

    private static volatile int segmentsUsed = 0;

    private static volatile boolean fellBackToCpu = false;

    private static volatile boolean loraDropped = false;

    private static volatile String loraNotice = "";

    private static volatile String actualBackend = "";

    private static volatile String activePhase = "idle";

    private static int stepProgressIn(String line, int totalSteps) {
        if (totalSteps <= 0 || !line.contains("s/it")) {
            return 0;
        }
        String suffix = "/" + totalSteps;
        int slash = line.indexOf(suffix);
        if (slash <= 0) {
            return 0;
        }
        int start = slash - 1;
        while (start >= 0 && Character.isDigit(line.charAt(start))) {
            start--;
        }
        start++;
        if (start >= slash) {
            return 0;
        }
        try {
            int step = Integer.parseInt(line.substring(start, slash));
            return step > 0 && step <= totalSteps ? step : 0;
        } catch (NumberFormatException error) {
            return 0;
        }
    }

    private static int segmentsIn(String line) {
        int usingAt = line.indexOf(" using ");
        int segAt = line.indexOf(" segment");
        if (usingAt < 0 || segAt <= usingAt + 7) {
            return 0;
        }
        String raw = line.substring(usingAt + 7, segAt).trim();
        try {
            return Integer.parseInt(raw);
        } catch (NumberFormatException error) {
            return 0;
        }
    }

    private static double unetPeakIn(String line) {
        final String marker = "unet out:";
        int at = line.indexOf(marker);
        if (at < 0) {
            return 0.0;
        }
        String rest = line.substring(at + marker.length());
        int maxAt = rest.indexOf("max ");
        if (maxAt < 0) {
            return 0.0;
        }
        rest = rest.substring(maxAt + 4);
        int end = 0;
        while (end < rest.length()) {
            char c = rest.charAt(end);
            if (c != '-' && c != '.' && (c < '0' || c > '9')) {
                break;
            }
            end++;
        }
        try {
            return Math.abs(Double.parseDouble(rest.substring(0, end)));
        } catch (NumberFormatException error) {
            return 0.0;
        }
    }

    private static String field(String text, String name) {
        String needle = "\"" + name + "\"";
        int at = text.indexOf(needle);
        if (at < 0) {
            return "";
        }
        int colon = text.indexOf(':', at + needle.length());
        if (colon < 0) {
            return "";
        }
        int quote = text.indexOf('"', colon + 1);
        if (quote < 0) {
            return "";
        }
        int end = text.indexOf('"', quote + 1);
        if (end < 0) {
            return "";
        }
        return text.substring(quote + 1, end);
    }

    private static int number(String text, String name, int fallback) {
        String needle = "\"" + name + "\"";
        int at = text.indexOf(needle);
        if (at < 0) {
            return fallback;
        }
        int colon = text.indexOf(':', at + needle.length());
        if (colon < 0) {
            return fallback;
        }
        int start = colon + 1;
        while (start < text.length() && Character.isWhitespace(text.charAt(start))) {
            start++;
        }
        if (start < text.length() && text.charAt(start) == '"') {
            return fallback;
        }
        int end = start;
        while (end < text.length() && (Character.isDigit(text.charAt(end)) || text.charAt(end) == '-')) {
            end++;
        }
        if (end == start) {
            return fallback;
        }
        try {
            return Integer.parseInt(text.substring(start, end));
        } catch (NumberFormatException error) {
            return fallback;
        }
    }

    private static double decimal(String text, String name, double fallback) {
        String needle = "\"" + name + "\"";
        int at = text.indexOf(needle);
        if (at < 0) {
            return fallback;
        }
        int colon = text.indexOf(':', at + needle.length());
        if (colon < 0) {
            return fallback;
        }
        int start = colon + 1;
        while (start < text.length() && (Character.isWhitespace(text.charAt(start)) || text.charAt(start) == '"')) {
            start++;
        }
        int end = start;
        while (end < text.length() && (Character.isDigit(text.charAt(end)) || text.charAt(end) == '.' || text.charAt(end) == '-')) {
            end++;
        }
        if (end == start) {
            return fallback;
        }
        try {
            return Double.parseDouble(text.substring(start, end));
        } catch (NumberFormatException error) {
            return fallback;
        }
    }

    private static String base64(File file) throws IOException {
        InputStream input = new java.io.FileInputStream(file);
        java.io.ByteArrayOutputStream buffer = new java.io.ByteArrayOutputStream();
        byte[] chunk = new byte[65536];
        int read;
        while ((read = input.read(chunk)) > 0) {
            buffer.write(chunk, 0, read);
        }
        input.close();
        return android.util.Base64.encodeToString(buffer.toByteArray(), android.util.Base64.NO_WRAP);
    }

    private static byte[] readAll(InputStream input) throws IOException {
        java.io.ByteArrayOutputStream buffer = new java.io.ByteArrayOutputStream();
        byte[] chunk = new byte[65536];
        int read;
        while ((read = input.read(chunk)) > 0) {
            buffer.write(chunk, 0, read);
        }
        input.close();
        return buffer.toByteArray();
    }
}
