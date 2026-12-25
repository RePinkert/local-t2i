package com.at2i.nodevk;

import android.content.Context;
import android.os.Build;
import android.os.PowerManager;
import android.util.Base64;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.nio.charset.StandardCharsets;
import java.security.SecureRandom;
import java.util.Arrays;
import java.util.Comparator;
import java.util.concurrent.atomic.AtomicBoolean;

public class NodeServer {

    public static final String TAG = "at2i-vk";
    public static final int HTTP_PORT = 8084;
    public static final int HTTP_PORT_END = 8094;
    public static final int DISCOVERY_PORT = 4715;
    private static final boolean CPU_ALLOWED = false;

    public interface StatusListener {
        void onStatus(String title, String text, int percent, boolean active);
    }

    private final Context context;
    private final CompiledStore store;
    private final VkPipeline pipeline;
    private final String sessionToken;
    private TinyHttp server;
    private DatagramSocket discoverySocket;
    private volatile boolean stopped = false;
    private volatile StatusListener statusListener;

    private final AtomicBoolean generating = new AtomicBoolean(false);
    private final AtomicBoolean cancelFlag = new AtomicBoolean(false);
    private final AtomicBoolean jobActive = new AtomicBoolean(false);
    private final AtomicBoolean compileCancel = new AtomicBoolean(false);
    private final AtomicBoolean autoPrepareTried = new AtomicBoolean(false);

    private volatile String mode = "idle";
    private volatile String phase = "idle";
    private volatile int percent = 0;
    private volatile String detail = "";
    private volatile long etaSec = 0L;
    private volatile String lastError = "";
    private volatile String lastLogs = "";
    private volatile long lastTeMs = 0L;
    private volatile long lastDitMs = 0L;
    private volatile long lastVaeMs = 0L;
    private volatile long lastTotalMs = 0L;
    private volatile long lastVmHwmKb = 0L;
    private volatile long lastAvailKb = 0L;
    private volatile boolean lastHealthy = false;
    private volatile String lastImageName = "";

    public NodeServer(Context context) {
        this.context = context.getApplicationContext();
        this.store = new CompiledStore(this.context);
        this.pipeline = new VkPipeline(this.store);
        this.sessionToken = generateToken();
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

    public CompiledStore store() {
        return store;
    }

    public String sessionToken() {
        return sessionToken;
    }

    public void setStatusListener(StatusListener listener) {
        this.statusListener = listener;
    }

    public int port() {
        return server != null ? server.port() : HTTP_PORT;
    }

    public void start(int wantedPort) throws IOException {
        boolean bindAll = store.lanEnabled();
        server = new TinyHttp(wantedPort, HTTP_PORT_END, bindAll, new TinyHttp.Handler() {
            @Override
            public TinyHttp.Answer handle(TinyHttp.Request request) {
                return NodeServer.this.handle(request);
            }
        });
        server.start();
        if (bindAll) {
            startDiscovery();
        }
        Log.i(TAG, "at2i-vk server listening on " + (bindAll ? "0.0.0.0:" : "127.0.0.1:") + server.port());
        maybeAutoPrepare();
    }

    private void maybeAutoPrepare() {
        if (!autoPrepareTried.compareAndSet(false, true)) {
            return;
        }
        Thread t = new Thread(new Runnable() {
            @Override
            public void run() {
                if (stopped || generating.get()) {
                    return;
                }
                startBackgroundCompile("正在后台预编译 " + store.currentQuant() + " 内核…");
            }
        });
        t.setDaemon(true);
        t.start();
    }

    private boolean startBackgroundCompile(String detail) {
        if (jobActive.get() || generating.get()) {
            return false;
        }
        if (store.needsDownload() || !store.needsCompile()) {
            return false;
        }
        if (!jobActive.compareAndSet(false, true)) {
            return false;
        }
        compileCancel.set(false);
        lastError = "";
        resetResultFields();
        startPrepareJob(store.currentQuant(), store.currentTier(), detail);
        return true;
    }

    public void stop() {
        stopped = true;
        cancelFlag.set(true);
        compileCancel.set(true);
        NativeCompiler.nativeCancel();
        pipeline.releaseTokenizer();
        if (discoverySocket != null) {
            discoverySocket.close();
            discoverySocket = null;
        }
        if (server != null) {
            server.stop();
        }
    }

    private void startDiscovery() {
        Thread worker = new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    discoverySocket = new DatagramSocket(DISCOVERY_PORT);
                    discoverySocket.setBroadcast(true);
                    discoverySocket.setSoTimeout(1000);
                    while (!stopped) {
                        byte[] buf = new byte[128];
                        DatagramPacket pkt = new DatagramPacket(buf, buf.length);
                        try {
                            discoverySocket.receive(pkt);
                        } catch (java.net.SocketTimeoutException ignored) {
                            continue;
                        }
                        String msg = new String(pkt.getData(), 0, pkt.getLength(), StandardCharsets.UTF_8).trim();
                        if (!msg.startsWith("at2i-vk?")) {
                            continue;
                        }
                        byte[] reply = ("at2i-vk " + port()).getBytes(StandardCharsets.UTF_8);
                        discoverySocket.send(new DatagramPacket(reply, reply.length, pkt.getAddress(), pkt.getPort()));
                    }
                } catch (Exception ignored) {
                }
            }
        });
        worker.setDaemon(true);
        worker.start();
    }

    private boolean isLoopback(String host) {
        if (host == null) {
            return false;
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

    private TinyHttp.Answer handle(TinyHttp.Request req) {
        if (!store.lanEnabled() && !isLoopback(req.remoteHost)) {
            return TinyHttp.Answer.jsonError(403, "仅允许本机访问");
        }
        String path = req.path;
        int q = path.indexOf('?');
        if (q >= 0) {
            path = path.substring(0, q);
        }
        try {
            if ("POST".equals(req.method)) {
                if (!isAuthorized(req)) {
                    return TinyHttp.Answer.jsonError(401, "会话令牌无效");
                }
                if ("/v1/images/generations".equals(path)) {
                    return handleGenerate(req);
                }
                if ("/cancel".equals(path)) {
                    cancelFlag.set(true);
                    return TinyHttp.Answer.json("{\"ok\":true,\"cancelled\":true}");
                }
                if ("/settings".equals(path)) {
                    JSONObject body = new JSONObject(new String(req.body, StandardCharsets.UTF_8));
                    boolean prevLan = store.lanEnabled();
                    JSONObject snap = store.updateSettings(body);
                    if (body.has("lan_enabled") && body.optBoolean("lan_enabled") != prevLan) {
                        snap.put("restart_hint", "局域网监听开关将在重启应用后生效");
                    }
                    if (body.has("quant") || body.optBoolean("auto_quant", false)) {
                        boolean started = startBackgroundCompile("已切换内核，正在后台预编译 " + store.currentQuant() + " 内核…");
                        snap.put("auto_prepare_started", started);
                    }
                    return TinyHttp.Answer.json(snap.toString());
                }
                if ("/models/download".equals(path)) {
                    return handleDownloadOfficial();
                }
                if ("/models/compile".equals(path)) {
                    return handleCompile(req);
                }
                if ("/models/compile/cancel".equals(path)) {
                    compileCancel.set(true);
                    NativeCompiler.nativeCancel();
                    return TinyHttp.Answer.json("{\"ok\":true,\"cancelled\":true}");
                }
                if ("/models/import/confirm".equals(path)) {
                    JSONObject body = new JSONObject(new String(req.body, StandardCharsets.UTF_8));
                    boolean force = body.optBoolean("force_convrot", false);
                    int gs = body.optInt("convrot_gs", 256);
                    JSONObject res = store.confirmPendingImport(force, gs);
                    res.put("models", store.modelsStatusJson());
                    return TinyHttp.Answer.json(res.toString());
                }
                if ("/models/import/cancel".equals(path)) {
                    store.cancelPendingImport();
                    return TinyHttp.Answer.json(store.modelsStatusJson().toString());
                }
                if ("/models/delete".equals(path)) {
                    JSONObject body = new JSONObject(new String(req.body, StandardCharsets.UTF_8));
                    String id = body.optString("id", "");
                    boolean ok = store.deleteCheckpoint(id);
                    JSONObject out = store.modelsStatusJson();
                    out.put("deleted", ok);
                    return TinyHttp.Answer.json(out.toString());
                }
                if ("/models/clear-cache".equals(path)) {
                    long freed = store.clearRawCache();
                    JSONObject out = store.modelsStatusJson();
                    out.put("freed_bytes", freed);
                    return TinyHttp.Answer.json(out.toString());
                }
                if ("/models/cleanup".equals(path)) {
                    long freed = store.cleanupOtherQuants(store.currentQuant());
                    JSONObject out = store.modelsStatusJson();
                    out.put("freed_bytes", freed);
                    return TinyHttp.Answer.json(out.toString());
                }
                if ("/dismiss-job".equals(path)) {
                    store.dismissLastJob();
                    return TinyHttp.Answer.json("{\"ok\":true}");
                }
                if ("/gallery/delete".equals(path)) {
                    JSONObject body = new JSONObject(new String(req.body, StandardCharsets.UTF_8));
                    String name = body.optString("name", "");
                    File f = store.galleryFile(name);
                    boolean deleted = f.isFile() && f.delete();
                    return TinyHttp.Answer.json("{\"ok\":" + (deleted ? "true" : "false") + "}");
                }
                return TinyHttp.Answer.jsonError(404, "not found");
            }
            if ("/health".equals(path)) {
                return handleHealth();
            }
            if ("/settings".equals(path)) {
                return TinyHttp.Answer.json(store.settingsSnapshot().toString());
            }
            if ("/models".equals(path)) {
                return TinyHttp.Answer.json(store.modelsStatusJson().toString());
            }
            if ("/models/official".equals(path)) {
                return TinyHttp.Answer.json(store.officialEntriesJson().toString());
            }
            if ("/progress".equals(path)) {
                return handleProgress();
            }
            if ("/telemetry".equals(path)) {
                return handleTelemetry();
            }
            if ("/logs".equals(path)) {
                return handleLogs();
            }
            if ("/gallery".equals(path)) {
                return handleGallery();
            }
            if (path.startsWith("/gallery/")) {
                return handlePicture(path.substring("/gallery/".length()));
            }
            if ("/".equals(path) || "/index.html".equals(path)) {
                return TinyHttp.Answer.html(readAssetBytes("ui/index.html"));
            }
            return TinyHttp.Answer.jsonError(404, "not found");
        } catch (Throwable t) {
            Log.e(TAG, "request failed: " + path, t);
            return TinyHttp.Answer.jsonError(500, String.valueOf(t.getMessage()));
        }
    }

    private TinyHttp.Answer handleHealth() {
        try {
            JSONObject o = new JSONObject();
            o.put("ok", true);
            o.put("ctx", "app");
            o.put("package", "com.at2i.node.vk");
            o.put("version", "0.5.3");
            o.put("backend", "vulkan");
            o.put("cpu_allowed", CPU_ALLOWED);
            o.put("ready", store.isReady());
            o.put("needs_compile", store.needsCompile());
            o.put("running", generating.get());
            o.put("busy", jobActive.get());
            o.put("mode", mode);
            o.put("phase", phase);
            o.put("percent", percent);
            o.put("detail", detail);
            o.put("port", port());
            o.put("soc_model", Build.VERSION.SDK_INT >= 31 ? Build.SOC_MODEL : Build.HARDWARE);
            o.put("device_model", Build.MODEL);
            o.put("quant", store.currentQuant());
            o.put("tier", store.currentTier());
            o.put("lan_enabled", store.lanEnabled());
            o.put("mem_avail_kb", VkPipeline.readProcKb("/proc/meminfo", "MemAvailable:"));
            o.put("mem_total_kb", VkPipeline.readProcKb("/proc/meminfo", "MemTotal:"));
            o.put("vm_hwm_kb", VkPipeline.readProcKb("/proc/self/status", "VmHWM:"));
            return TinyHttp.Answer.json(o.toString());
        } catch (Exception e) {
            return TinyHttp.Answer.jsonError(500, e.getMessage());
        }
    }

    private TinyHttp.Answer handleProgress() {
        try {
            JSONObject o = new JSONObject();
            o.put("running", generating.get());
            o.put("busy", jobActive.get());
            o.put("mode", mode);
            o.put("phase", phase);
            o.put("percent", percent);
            o.put("detail", detail);
            o.put("eta_s", etaSec);
            o.put("error", lastError);
            o.put("image", lastImageName);
            o.put("te_ms", lastTeMs);
            o.put("dit_ms", lastDitMs);
            o.put("vae_ms", lastVaeMs);
            o.put("elapsed_ms", lastTotalMs);
            o.put("vm_hwm_kb", lastVmHwmKb);
            o.put("mem_avail_kb", lastAvailKb);
            o.put("healthy", lastHealthy);
            return TinyHttp.Answer.json(o.toString());
        } catch (Exception e) {
            return TinyHttp.Answer.jsonError(500, e.getMessage());
        }
    }

    private TinyHttp.Answer handleTelemetry() {
        long rssKb = VkPipeline.readProcKb("/proc/self/status", "VmRSS:");
        long hwmKb = VkPipeline.readProcKb("/proc/self/status", "VmHWM:");
        if (rssKb < 0) rssKb = 0;
        if (hwmKb < 0) hwmKb = 0;
        String json = SystemTelemetry.sampleJson(
                context, rssKb, hwmKb, store.currentQuant(), generating.get(), phase);
        return TinyHttp.Answer.json(json);
    }

    private TinyHttp.Answer handleLogs() {
        try {
            JSONObject o = new JSONObject();
            o.put("ctx", "app");
            o.put("logs", lastLogs);
            o.put("error", lastError);
            o.put("vm_hwm_kb", VkPipeline.readProcKb("/proc/self/status", "VmHWM:"));
            o.put("mem_avail_kb", VkPipeline.readProcKb("/proc/meminfo", "MemAvailable:"));
            return TinyHttp.Answer.json(o.toString());
        } catch (Exception e) {
            return TinyHttp.Answer.jsonError(500, e.getMessage());
        }
    }

    private void setProgress(String m, String ph, int pct, String dt, long eta, boolean active) {
        mode = m;
        phase = ph;
        percent = pct;
        detail = dt;
        etaSec = eta;
        StatusListener sl = statusListener;
        if (sl != null) {
            String title = "文生图 VK";
            if ("compile".equals(m)) title = "正在本地预编译模型";
            else if ("download".equals(m)) title = "正在下载官方组件";
            else if ("repack".equals(m)) title = "正在适配分辨率分片";
            else if ("generate".equals(m)) title = "正在生成图片 (Vulkan)";
            sl.onStatus(title, dt, active ? pct : -1, active);
        }
    }

    private TinyHttp.Answer handleDownloadOfficial() {
        if (!jobActive.compareAndSet(false, true)) {
            return TinyHttp.Answer.jsonError(409, "当前有正在进行的任务");
        }
        compileCancel.set(false);
        lastError = "";
        resetResultFields();
        startPrepareJob(store.currentQuant(), store.currentTier(), "正在准备下载缺失的官方组件...");
        return TinyHttp.Answer.json("{\"ok\":true,\"status\":\"started\"}");
    }

    private void resetResultFields() {
        lastImageName = "";
        lastHealthy = false;
        lastTeMs = 0L;
        lastDitMs = 0L;
        lastVaeMs = 0L;
        lastTotalMs = 0L;
        lastVmHwmKb = 0L;
        lastAvailKb = 0L;
    }

    private void startPrepareJob(final String quant, final String tier, String startDetail) {
        setProgress("download", "starting", 1, startDetail, 0L, true);
        Thread t = new Thread(new Runnable() {
            @Override
            public void run() {
                PowerManager.WakeLock wl = acquireWakeLock("at2i-vk:dl", 60L * 60L * 1000L);
                try {
                    store.downloadMissingOfficial(quant, tier, new CompiledStore.ProgressCb() {
                        @Override
                        public void onProgress(String m, String ph, int pct, String dt, long eta) {
                            setProgress(m, ph, pct, dt, eta, true);
                        }
                    }, compileCancel);
                    long freed = store.cleanupOtherQuants(quant);
                    setProgress("idle", "done", 100, freed > 0
                            ? ("下载与本地预编译完成，已清理旧内核缓存 " + (freed / (1024L * 1024L)) + " MB")
                            : "下载与本地预编译完成", 0L, false);
                } catch (InterruptedException e) {
                    lastError = "已取消下载/编译";
                    setProgress("idle", "cancelled", 0, lastError, 0L, false);
                } catch (Throwable ex) {
                    lastError = String.valueOf(ex.getMessage());
                    Log.e(TAG, "official download/compile failed", ex);
                    setProgress("idle", "error", 0, "失败：" + lastError, 0L, false);
                } finally {
                    releaseWakeLock(wl);
                    jobActive.set(false);
                    if (!stopped && !quant.equals(store.currentQuant())) {
                        startBackgroundCompile("已切换内核，正在后台预编译 " + store.currentQuant() + " 内核…");
                    }
                }
            }
        });
        t.setDaemon(true);
        t.start();
    }

    private TinyHttp.Answer handleCompile(TinyHttp.Request req) {
        if (!jobActive.compareAndSet(false, true)) {
            return TinyHttp.Answer.jsonError(409, "当前有正在进行的任务");
        }
        compileCancel.set(false);
        lastError = "";
        resetResultFields();
        String quant = store.currentQuant();
        try {
            JSONObject body = new JSONObject(new String(req.body, StandardCharsets.UTF_8));
            if (body.has("quant")) {
                JSONObject patch = new JSONObject();
                patch.put("quant", CompiledStore.normalizeQuant(body.optString("quant", quant)));
                store.updateSettings(patch);
                quant = store.currentQuant();
            }
        } catch (Exception ignored) {
        }
        final String finalQuant = quant;
        setProgress("compile", "starting", 1, "正在准备本地预编译...", 0L, true);
        Thread t = new Thread(new Runnable() {
            @Override
            public void run() {
                PowerManager.WakeLock wl = acquireWakeLock("at2i-vk:compile", 40L * 60L * 1000L);
                try {
                    store.compileMissingOrDirty(finalQuant, store.currentTier(), new CompiledStore.ProgressCb() {
                        @Override
                        public void onProgress(String m, String ph, int pct, String dt, long eta) {
                            setProgress(m, ph, pct, dt, eta, true);
                        }
                    }, compileCancel, true);
                    long freed = store.cleanupOtherQuants(finalQuant);
                    setProgress("idle", "done", 100, freed > 0
                            ? ("本地预编译完成，已清理旧内核缓存 " + (freed / (1024L * 1024L)) + " MB")
                            : "本地预编译完成，可以开始出图", 0L, false);
                } catch (InterruptedException e) {
                    lastError = "已取消预编译";
                    setProgress("idle", "cancelled", 0, lastError, 0L, false);
                } catch (Throwable ex) {
                    lastError = String.valueOf(ex.getMessage());
                    Log.e(TAG, "compile failed", ex);
                    setProgress("idle", "error", 0, "预编译失败：" + lastError, 0L, false);
                } finally {
                    releaseWakeLock(wl);
                    jobActive.set(false);
                    if (!stopped && !finalQuant.equals(store.currentQuant())) {
                        startBackgroundCompile("已切换内核，正在后台预编译 " + store.currentQuant() + " 内核…");
                    }
                }
            }
        });
        t.setDaemon(true);
        t.start();
        return TinyHttp.Answer.json("{\"ok\":true,\"status\":\"started\"}");
    }

    private TinyHttp.Answer handleGenerate(TinyHttp.Request req) {
        try {
            JSONObject body = new JSONObject(new String(req.body, StandardCharsets.UTF_8));
            String backend = body.optString("backend", "vulkan").trim().toLowerCase();
            if (backend.equals("cpu") || backend.contains("hybrid") || backend.contains("mixed")) {
                return TinyHttp.Answer.jsonError(400, "CPU/混合后端已被禁用，只允许 Vulkan GPU");
            }
            JSONObject snap = store.settingsSnapshot();
            String reqQuant = CompiledStore.normalizeQuant(body.optString("quant", snap.optString("quant", CompiledStore.DEFAULT_QUANT)));
            String reqCheckpoint = body.optString("checkpoint", snap.optString("active_checkpoint", ""));
            if (!store.isReadyFor(reqQuant, reqCheckpoint)) {
                if (!jobActive.compareAndSet(false, true)) {
                    return TinyHttp.Answer.jsonError(409, "已有任务正在运行");
                }
                compileCancel.set(false);
                lastError = "";
                lastLogs = "";
                resetResultFields();
                try {
                    startPrepareJob(reqQuant, store.currentTier(), "模型未就绪，正在自动下载缺失项并预编译…");
                } catch (Throwable t) {
                    jobActive.set(false);
                    return TinyHttp.Answer.jsonError(500, "无法启动自动准备：" + String.valueOf(t.getMessage()));
                }
                JSONObject out = new JSONObject();
                out.put("ok", true);
                out.put("status", "preparing");
                out.put("auto_prepare", true);
                out.put("quant", reqQuant);
                return TinyHttp.Answer.json(out.toString());
            }
            if (!jobActive.compareAndSet(false, true)) {
                return TinyHttp.Answer.jsonError(409, "已有任务正在运行");
            }
            generating.set(true);
            cancelFlag.set(false);
            lastError = "";
            lastLogs = "";
            resetResultFields();

            final VkPipeline.Request job = new VkPipeline.Request();
            job.prompt = body.optString("prompt", "");
            job.negativePrompt = body.optString("negative_prompt", "");
            job.tier = CompiledStore.normalizeTier(body.optString("tier", snap.optString("tier", "512")));
            String aspect = body.optString("aspect", snap.optString("aspect", "1:1"));
            int[] dims = computeTierDims(aspect, job.tier);
            job.width = body.optInt("width", dims[0]);
            job.height = body.optInt("height", dims[1]);
            job.steps = body.optInt("steps", snap.optInt("steps", 12));
            job.accel = body.optString("accel", snap.optString("accel", "guided"));
            job.cfg = (float) body.optDouble("cfg", 3.0);
            long reqSeed = body.optLong("seed", snap.optLong("seed", -1L));
            job.seed = reqSeed >= 0 ? reqSeed : Math.abs(new SecureRandom().nextLong() % 1000000000L);
            job.quant = reqQuant;
            job.checkpointId = reqCheckpoint;
            job.keepDitResident = body.optBoolean("keep_dit_resident", true);
            final boolean async = body.optBoolean("async", true);

            store.recordLastJob("running", job.prompt, job.tier, aspect, job.steps, "");
            setProgress("generate", "starting", 1, "正在启动生成任务", 0L, true);

            if (async) {
                final String finalAspect = aspect;
                Thread worker = new Thread(new Runnable() {
                    @Override
                    public void run() {
                        runJob(job, finalAspect);
                    }
                });
                worker.setDaemon(true);
                worker.start();
                return TinyHttp.Answer.json("{\"ok\":true,\"status\":\"started\",\"seed\":" + job.seed + "}");
            }

            VkPipeline.Result res = runJob(job, aspect);
            if (res == null) {
                return TinyHttp.Answer.jsonError(500, lastError);
            }
            JSONObject resp = new JSONObject();
            JSONArray data = new JSONArray();
            JSONObject item = new JSONObject();
            item.put("b64_json", Base64.encodeToString(res.png, Base64.NO_WRAP));
            data.put(item);
            resp.put("data", data);
            resp.put("image", lastImageName);
            resp.put("backend", "vulkan");
            resp.put("elapsed_ms", res.elapsedMs);
            resp.put("te_ms", res.teMs);
            resp.put("dit_ms", res.ditMs);
            resp.put("vae_ms", res.vaeMs);
            resp.put("vm_hwm_kb", res.vmHwmKb);
            resp.put("healthy", res.pixelHealthy);
            return TinyHttp.Answer.json(resp.toString());
        } catch (Exception e) {
            generating.set(false);
            jobActive.set(false);
            return TinyHttp.Answer.jsonError(400, e.getMessage());
        }
    }

    private int[] computeTierDims(String aspect, String tier) {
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
        int hwCap = store.tierHwCap(tier);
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

    private VkPipeline.Result runJob(VkPipeline.Request job, String aspect) {
        PowerManager.WakeLock wakeLock = acquireWakeLock("at2i-vk:gen", 20L * 60L * 1000L);
        try {
            final StringBuilder logAcc = new StringBuilder();
            VkPipeline.Result res = pipeline.generate(job, cancelFlag, new VkPipeline.Listener() {
                @Override
                public void onProgress(String ph, int pct, String dt, long eta) {
                    setProgress("generate", ph, pct, dt, eta, true);
                }

                @Override
                public void onLog(String line) {
                    logAcc.append(line).append("\n");
                    lastLogs = logAcc.toString();
                }
            });
            String fileName = "vk-" + System.currentTimeMillis() + ".png";
            File out = store.galleryFile(fileName);
            FileOutputStream fos = new FileOutputStream(out);
            try {
                fos.write(res.png);
                fos.getFD().sync();
            } finally {
                fos.close();
            }
            lastImageName = fileName;
            lastTeMs = res.teMs;
            lastDitMs = res.ditMs;
            lastVaeMs = res.vaeMs;
            lastTotalMs = res.elapsedMs;
            lastVmHwmKb = res.vmHwmKb;
            lastAvailKb = res.memAvailAfterKb;
            lastHealthy = res.pixelHealthy;
            lastLogs = res.logs;
            store.dismissLastJob();
            setProgress("idle", "done", 100, res.pixelHealthy ? "出图完成" : "出图完成（像素异常警告）", 0L, false);
            return res;
        } catch (InterruptedException e) {
            lastError = "已取消";
            store.dismissLastJob();
            setProgress("idle", "cancelled", 0, "已取消生成", 0L, false);
            return null;
        } catch (Throwable t) {
            lastError = String.valueOf(t.getMessage());
            lastLogs = lastLogs + "\nERROR: " + t.getClass().getSimpleName() + ": " + lastError;
            store.recordLastJob("interrupted", job.prompt, job.tier, aspect, job.steps, lastError);
            setProgress("idle", "error", 0, "生成失败：" + lastError, 0L, false);
            Log.e(TAG, "generation failed", t);
            return null;
        } finally {
            releaseWakeLock(wakeLock);
            generating.set(false);
            jobActive.set(false);
        }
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

    private TinyHttp.Answer handleGallery() {
        try {
            File[] files = store.galleryDir().listFiles();
            JSONArray arr = new JSONArray();
            if (files != null) {
                Arrays.sort(files, new Comparator<File>() {
                    @Override
                    public int compare(File a, File b) {
                        return Long.compare(b.lastModified(), a.lastModified());
                    }
                });
                for (File f : files) {
                    if (f.isFile() && f.getName().endsWith(".png")) {
                        arr.put(f.getName());
                    }
                }
            }
            return TinyHttp.Answer.json(arr.toString());
        } catch (Exception e) {
            return TinyHttp.Answer.jsonError(500, e.getMessage());
        }
    }

    private TinyHttp.Answer handlePicture(String name) {
        try {
            File f = store.galleryFile(name);
            if (!f.isFile()) {
                return TinyHttp.Answer.jsonError(404, "missing image");
            }
            return TinyHttp.Answer.image(CompiledStore.readBytes(f));
        } catch (IOException e) {
            return TinyHttp.Answer.jsonError(400, e.getMessage());
        }
    }

    private byte[] readAssetBytes(String path) throws IOException {
        InputStream in = context.getAssets().open(path);
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[16384];
        try {
            int n;
            while ((n = in.read(buf)) >= 0) {
                out.write(buf, 0, n);
            }
        } finally {
            in.close();
        }
        return out.toByteArray();
    }
}
