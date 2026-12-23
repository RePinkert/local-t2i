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
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

public class NodeServer {

    public static final String TAG = "at2i-vk";
    public static final int HTTP_PORT = 8084;
    public static final int DISCOVERY_PORT = 4715;
    private static final boolean CPU_ALLOWED = false;

    private final Context context;
    private final ModelPack pack;
    private final VkPipeline pipeline;
    private TinyHttp server;
    private DatagramSocket discoverySocket;
    private volatile boolean stopped = false;

    private final AtomicBoolean generating = new AtomicBoolean(false);
    private final AtomicBoolean cancelFlag = new AtomicBoolean(false);
    private final AtomicBoolean downloading = new AtomicBoolean(false);

    private volatile String phase = "idle";
    private volatile int percent = 0;
    private volatile String detail = "";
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
    private volatile String downloadText = "";
    private volatile int downloadPercent = 0;

    public NodeServer(Context context) {
        this.context = context;
        this.pack = new ModelPack(context);
        this.pipeline = new VkPipeline(pack);
    }

    public int port() {
        return server != null ? server.port() : HTTP_PORT;
    }

    public void start(int wantedPort) throws IOException {
        server = new TinyHttp(wantedPort, new TinyHttp.Handler() {
            @Override
            public TinyHttp.Answer handle(TinyHttp.Request request) {
                return NodeServer.this.handle(request);
            }
        });
        server.start();
        startDiscovery();
        Log.i(TAG, "at2i-vk server listening on " + server.port());
    }

    public void stop() {
        stopped = true;
        cancelFlag.set(true);
        pipeline.releaseTokenizer();
        if (discoverySocket != null) {
            discoverySocket.close();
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

    private TinyHttp.Answer handle(TinyHttp.Request req) {
        String path = req.path;
        int q = path.indexOf('?');
        if (q >= 0) {
            path = path.substring(0, q);
        }
        try {
            if ("POST".equals(req.method) && "/v1/images/generations".equals(path)) {
                return handleGenerate(req);
            }
            if ("POST".equals(req.method) && "/cancel".equals(path)) {
                cancelFlag.set(true);
                return TinyHttp.Answer.json("{\"ok\":true,\"cancelled\":true}");
            }
            if ("POST".equals(req.method) && "/models/manifest".equals(path)) {
                String body = new String(req.body, StandardCharsets.UTF_8);
                pack.saveManifestText(body);
                return handleModelsStatus();
            }
            if ("POST".equals(req.method) && "/models/verify".equals(path)) {
                ModelPack.Manifest m = pack.loadManifest();
                boolean ok = pack.verifyAllSha256(m);
                return TinyHttp.Answer.json("{\"ok\":" + (ok ? "true" : "false") + "}");
            }
            if ("POST".equals(req.method) && "/models/download".equals(path)) {
                return handleDownload();
            }
            if ("/health".equals(path)) {
                return handleHealth();
            }
            if ("/progress".equals(path)) {
                return handleProgress();
            }
            if ("/models".equals(path)) {
                return handleModelsStatus();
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
            ModelPack.Manifest m = pack.loadManifest();
            List<String> miss = pack.missingFiles(m);
            JSONObject o = new JSONObject();
            o.put("ok", true);
            o.put("ctx", "app");
            o.put("package", "com.at2i.node.vk");
            o.put("backend", "vulkan");
            o.put("cpu_allowed", CPU_ALLOWED);
            o.put("ready", m != null && miss.isEmpty());
            o.put("missing_count", miss.size());
            o.put("missing_first", miss.isEmpty() ? "" : miss.get(0));
            o.put("running", generating.get());
            o.put("downloading", downloading.get());
            o.put("download_text", downloadText);
            o.put("download_percent", downloadPercent);
            o.put("models_dir", pack.rootDir().getAbsolutePath());
            o.put("soc_model", Build.VERSION.SDK_INT >= 31 ? Build.SOC_MODEL : Build.HARDWARE);
            o.put("device_model", Build.MODEL);
            o.put("mem_avail_kb", VkPipeline.readProcKb("/proc/meminfo", "MemAvailable:"));
            o.put("mem_total_kb", VkPipeline.readProcKb("/proc/meminfo", "MemTotal:"));
            o.put("vm_hwm_kb", VkPipeline.readProcKb("/proc/self/status", "VmHWM:"));
            if (m != null) {
                o.put("pack_id", m.id);
                o.put("pack_name", m.name);
                o.put("width", m.width);
                o.put("height", m.height);
                o.put("default_steps", m.defaultSteps);
                o.put("default_cfg", m.defaultCfg);
                o.put("quant", m.quant);
            }
            return TinyHttp.Answer.json(o.toString());
        } catch (Exception e) {
            return TinyHttp.Answer.jsonError(500, e.getMessage());
        }
    }

    private TinyHttp.Answer handleProgress() {
        try {
            JSONObject o = new JSONObject();
            o.put("running", generating.get());
            o.put("phase", phase);
            o.put("percent", percent);
            o.put("detail", detail);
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

    private TinyHttp.Answer handleModelsStatus() {
        try {
            ModelPack.Manifest m = pack.loadManifest();
            JSONObject o = new JSONObject();
            o.put("models_dir", pack.rootDir().getAbsolutePath());
            o.put("has_manifest", m != null);
            JSONArray files = new JSONArray();
            long totalBytes = 0L;
            long presentBytes = 0L;
            if (m != null) {
                o.put("id", m.id);
                o.put("name", m.name);
                o.put("quant", m.quant);
                o.put("width", m.width);
                o.put("height", m.height);
                o.put("text_len", m.textLen);
                for (ModelPack.FileEntry e : m.allFiles) {
                    File f = pack.fileFor(e);
                    boolean exists = f.isFile();
                    long len = exists ? f.length() : 0L;
                    boolean ok = exists && (e.bytes <= 0 || len == e.bytes);
                    totalBytes += e.bytes > 0 ? e.bytes : len;
                    if (ok) {
                        presentBytes += len;
                    }
                    JSONObject fo = new JSONObject();
                    fo.put("name", e.name);
                    fo.put("file", e.file);
                    fo.put("expected_bytes", e.bytes);
                    fo.put("actual_bytes", len);
                    fo.put("ok", ok);
                    fo.put("has_url", !e.url.isEmpty());
                    files.put(fo);
                }
            }
            o.put("total_bytes", totalBytes);
            o.put("present_bytes", presentBytes);
            o.put("files", files);
            return TinyHttp.Answer.json(o.toString());
        } catch (Exception e) {
            return TinyHttp.Answer.jsonError(500, e.getMessage());
        }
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

    private TinyHttp.Answer handleDownload() {
        if (!downloading.compareAndSet(false, true)) {
            return TinyHttp.Answer.json("{\"ok\":true,\"status\":\"already_downloading\"}");
        }
        downloadText = "准备下载...";
        downloadPercent = 0;
        Thread t = new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    ModelPack.Manifest m = pack.loadManifest();
                    if (m == null) {
                        throw new IOException("请先导入 vk_manifest.json");
                    }
                    pack.downloadAll(m, new ModelPack.Progress() {
                        private long lastUpdate = 0L;

                        @Override
                        public void onFile(int index, int total, String name, long done, long expected) {
                            long now = System.currentTimeMillis();
                            if (now - lastUpdate < 300 && done < expected) {
                                return;
                            }
                            lastUpdate = now;
                            int pct = expected > 0 ? (int) (done * 100L / expected) : 0;
                            downloadPercent = ((index * 100) + pct) / Math.max(1, total);
                            long doneMb = done / (1024L * 1024L);
                            long expMb = expected / (1024L * 1024L);
                            downloadText = "(" + (index + 1) + "/" + total + ") " + name + " " + doneMb + "/" + expMb + " MB";
                        }
                    });
                    downloadPercent = 100;
                    downloadText = "全部下载并校验完成";
                } catch (Exception e) {
                    downloadText = "下载失败：" + e.getMessage();
                    Log.e(TAG, "download failed", e);
                } finally {
                    downloading.set(false);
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
            if (!generating.compareAndSet(false, true)) {
                return TinyHttp.Answer.jsonError(409, "已有生成任务正在运行");
            }
            cancelFlag.set(false);
            lastError = "";
            lastLogs = "";
            lastImageName = "";
            phase = "starting";
            percent = 1;
            detail = "启动任务";

            final VkPipeline.Request job = new VkPipeline.Request();
            job.prompt = body.optString("prompt", "");
            job.negativePrompt = body.optString("negative_prompt", "");
            job.steps = body.optInt("steps", 0);
            job.cfg = (float) body.optDouble("cfg", 0.0);
            job.seed = body.optLong("seed", 42L);
            job.keepDitResident = body.optBoolean("keep_dit_resident", true);
            final boolean async = body.optBoolean("async", true);

            if (async) {
                Thread worker = new Thread(new Runnable() {
                    @Override
                    public void run() {
                        runJob(job);
                    }
                });
                worker.setDaemon(true);
                worker.start();
                return TinyHttp.Answer.json("{\"ok\":true,\"status\":\"started\"}");
            }

            VkPipeline.Result res = runJob(job);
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
            return TinyHttp.Answer.jsonError(400, e.getMessage());
        }
    }

    private VkPipeline.Result runJob(VkPipeline.Request job) {
        PowerManager.WakeLock wakeLock = null;
        try {
            PowerManager pm = (PowerManager) context.getSystemService(Context.POWER_SERVICE);
            if (pm != null) {
                wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "at2i-vk:gen");
                wakeLock.acquire(20L * 60L * 1000L);
            }
            final StringBuilder logAcc = new StringBuilder();
            VkPipeline.Result res = pipeline.generate(job, cancelFlag, new VkPipeline.Listener() {
                @Override
                public void onProgress(String ph, int pct, String dt) {
                    phase = ph;
                    percent = pct;
                    detail = dt;
                }

                @Override
                public void onLog(String line) {
                    logAcc.append(line).append("\n");
                    lastLogs = logAcc.toString();
                }
            });
            String fileName = "vk-" + System.currentTimeMillis() + ".png";
            File out = new File(pack.galleryDir(), fileName);
            FileOutputStream fos = new FileOutputStream(out);
            fos.write(res.png);
            fos.close();
            lastImageName = fileName;
            lastTeMs = res.teMs;
            lastDitMs = res.ditMs;
            lastVaeMs = res.vaeMs;
            lastTotalMs = res.elapsedMs;
            lastVmHwmKb = res.vmHwmKb;
            lastAvailKb = res.memAvailAfterKb;
            lastHealthy = res.pixelHealthy;
            lastLogs = res.logs;
            return res;
        } catch (InterruptedException e) {
            phase = "cancelled";
            detail = "已取消";
            lastError = "已取消";
            return null;
        } catch (Throwable t) {
            phase = "error";
            lastError = t.getClass().getSimpleName() + ": " + String.valueOf(t.getMessage());
            detail = lastError;
            lastLogs = lastLogs + "\nERROR: " + lastError;
            Log.e(TAG, "generation failed", t);
            return null;
        } finally {
            if (wakeLock != null && wakeLock.isHeld()) {
                wakeLock.release();
            }
            generating.set(false);
        }
    }

    private TinyHttp.Answer handleGallery() {
        try {
            File[] files = pack.galleryDir().listFiles();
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
        if (name.contains("/") || name.contains("..") || !name.endsWith(".png")) {
            return TinyHttp.Answer.jsonError(400, "invalid filename");
        }
        File f = new File(pack.galleryDir(), name);
        if (!f.isFile()) {
            return TinyHttp.Answer.jsonError(404, "missing image");
        }
        try {
            return TinyHttp.Answer.image(ModelPack.readBytes(f));
        } catch (IOException e) {
            return TinyHttp.Answer.jsonError(500, e.getMessage());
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
