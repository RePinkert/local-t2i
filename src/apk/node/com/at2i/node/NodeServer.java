package com.at2i.node;

import android.content.Context;
import android.content.Intent;
import android.util.Log;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

public class NodeServer {

    public static final String TAG = "at2i";
    private static final boolean CPU_ALLOWED = false;

    public static final int DISCOVERY_PORT = 4711;

    private final Context context;
    private final ModelStore store;
    private TinyHttp server;
    private int port;
    private static String devicesJson = null;
    private static long devicesAt = 0L;

    public NodeServer(Context context) {
        this.context = context;
        this.store = new ModelStore(context);
    }

    public int port() {
        return port;
    }

    public void start(int wanted) throws IOException {
        server = new TinyHttp(wanted, new TinyHttp.Handler() {
            @Override
            public TinyHttp.Answer handle(TinyHttp.Request request) {
                return NodeServer.this.handle(request);
            }
        });
        port = server.port();
        server.start();
        startDiscovery();
        Log.i(TAG, "node server on " + port);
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
        String path = request.path;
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
            if ("POST".equals(request.method) && path.equals("/prepare")) {
                return triggerPrepare();
            }
            if ("POST".equals(request.method) && path.equals("/dismiss-job")) {
                store.clearJobAlert();
                return TinyHttp.Answer.json(settingsJson());
            }
            if ("POST".equals(request.method) && path.equals("/cancel")) {
                return cancelActive();
            }
            if (path.equals("/logs")) {
                return TinyHttp.Answer.json(logsJson());
            }
            if (path.equals("/devices")) {
                return TinyHttp.Answer.json(devices());
            }
            if (path.equals("/telemetry")) {
                return TinyHttp.Answer.json(SystemTelemetry.sampleJson(
                        context, activeRuntimePid, currentRssKb, peakRssKb,
                        actualBackend, segmentsUsed, running, activePhase));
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
                return TinyHttp.Answer.json("{\"ok\":true,\"ready\":" + store.ready()
                        + ",\"missing\":\"" + escape(store.missing())
                        + "\",\"downloading\":" + (NodeService.downloading ? "true" : "false")
                        + ",\"download_text\":\"" + escape(NodeService.downloadText)
                        + "\",\"download_percent\":" + NodeService.downloadPercent + "}");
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

    private TinyHttp.Answer cancelActive() {
        cancelRequested = true;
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

    private TinyHttp.Answer triggerPrepare() {
        Intent intent = new Intent(context, NodeService.class);
        intent.setAction("prepare");
        context.startService(intent);
        return TinyHttp.Answer.json(settingsJson());
    }

    private TinyHttp.Answer updateSettings(TinyHttp.Request incoming) {
        String text = new String(incoming.body, StandardCharsets.UTF_8);
        String backend = field(text, "backend");
        if (!backend.isEmpty()) {
            store.setBackend(backend);
        }
        String aspect = field(text, "aspect");
        if (!aspect.isEmpty()) {
            store.setAspect(aspect);
        }
        String tier = field(text, "tier");
        if (!tier.isEmpty()) {
            store.setTier(tier);
        }
        int steps = number(text, "steps", -1);
        if (steps > 0) {
            store.setSteps(steps);
        }
        String vram = field(text, "vram_gib");
        if (!vram.isEmpty()) {
            store.setVramBudgetGib(vram);
        }
        String accel = field(text, "accel");
        if (!accel.isEmpty()) {
            store.setAccel(accel);
        }
        return TinyHttp.Answer.json(settingsJson());
    }

    private String settingsJson() {
        long freeMb = memAvailableMb();
        long totalMb = memTotalMb();
        int estSec = store.secondsFor(store.model(), store.steps(), store.width(), store.height());
        return "{\"model\":\"" + store.model() + "\""
                + ",\"model_name\":\"" + store.modelName() + "\""
                + ",\"backend\":\"" + store.backend() + "\""
                + ",\"backend_label\":\"" + escape(store.backendLabel()) + "\""
                + ",\"aspect\":\"" + store.aspect() + "\""
                + ",\"tier\":\"" + store.tier() + "\""
                + ",\"tier_label\":\"" + escape(store.tierLabel()) + "\""
                + ",\"accel\":\"" + store.accel() + "\""
                + ",\"accel_label\":\"" + escape(store.accelLabel()) + "\""
                + ",\"turbo_lora\":\"" + escape(store.turboLoraName()) + "\""
                + ",\"width\":" + store.width()
                + ",\"height\":" + store.height()
                + ",\"steps\":" + store.steps()
                + ",\"eta_seconds\":" + estSec
                + ",\"quality_label\":\"" + escape(store.qualityName()) + "\""
                + ",\"vram_mode\":\"" + escape(store.vramBudgetMode()) + "\""
                + ",\"vram_gib\":\"" + escape(store.vramBudgetGib(freeMb)) + "\""
                + ",\"ready\":" + (store.ready() ? "true" : "false")
                + ",\"missing\":\"" + escape(store.missing()) + "\""
                + ",\"free_mb\":" + freeMb
                + ",\"total_mb\":" + totalMb
                + ",\"downloading\":" + (NodeService.downloading ? "true" : "false")
                + ",\"download_text\":\"" + escape(NodeService.downloadText)
                + "\",\"download_percent\":" + NodeService.downloadPercent
                + ",\"last_job\":" + store.lastJobJson()
                + "}";
    }

    private String progress() {
        int steps = activeSteps > 0 ? activeSteps : store.steps();
        int w = activeWidth > 0 ? activeWidth : store.width();
        int h = activeHeight > 0 ? activeHeight : store.height();
        long now = System.currentTimeMillis();
        long elapsed = startedAt > 0 ? Math.max(0L, (now - startedAt) / 1000L) : 0L;
        long phaseElapsed = phaseStartedAt > 0 ? Math.max(0L, (now - phaseStartedAt) / 1000L) : elapsed;
        long estTotal = store.secondsFor(store.model(), steps, w, h);
        long etaRemaining;
        if (unetDone >= 1 && unetDone < steps && avgStepSec > 0.0) {
            double sinceLast = Math.max(0.0, (now - lastStepAt) / 1000.0);
            double remaining = (steps - unetDone) * avgStepSec - sinceLast + 6.0;
            etaRemaining = Math.max(2L, Math.round(remaining));
        } else if (unetDone >= steps && running) {
            etaRemaining = 6L;
        } else {
            etaRemaining = Math.max(5L, estTotal - phaseElapsed);
        }
        long freeMb = memAvailableMb();
        long totalMb = memTotalMb();
        return "{\"model\":\"" + store.modelName() + "\""
                + ",\"backend\":\"" + store.backend() + "\""
                + ",\"backend_label\":\"" + escape(store.backendLabel()) + "\""
                + ",\"aspect\":\"" + store.aspect() + "\""
                + ",\"tier\":\"" + store.tier() + "\""
                + ",\"accel\":\"" + store.accel() + "\""
                + ",\"label\":\"" + escape(store.qualityName()) + "\""
                + ",\"vram_mode\":\"" + escape(store.vramBudgetMode()) + "\""
                + ",\"vram_gib\":\"" + escape(store.vramBudgetGib(freeMb)) + "\""
                + ",\"steps\":" + steps
                + ",\"width\":" + w
                + ",\"height\":" + h
                + ",\"done\":" + unetDone
                + ",\"elapsed\":" + elapsed
                + ",\"started_at\":" + startedAt
                + ",\"eta_seconds\":" + etaRemaining
                + ",\"step_avg_s\":" + String.format(java.util.Locale.US, "%.1f", avgStepSec)
                + ",\"free_mb\":" + freeMb
                + ",\"total_mb\":" + totalMb
                + ",\"running\":" + (running ? "true" : "false")
                + ",\"actual_backend\":\"" + escape(actualBackend) + "\""
                + ",\"fell_back\":" + (fellBackToCpu ? "true" : "false")
                + ",\"segments\":" + segmentsUsed
                + ",\"rss_mb\":" + (currentRssKb / 1024)
                + ",\"peak_rss_mb\":" + (peakRssKb / 1024)
                + ",\"ready\":" + (store.ready() ? "true" : "false")
                + ",\"downloading\":" + (NodeService.downloading ? "true" : "false")
                + ",\"download_text\":\"" + escape(NodeService.downloadText) + "\""
                + ",\"download_percent\":" + NodeService.downloadPercent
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
        boolean backendAsked = false;
        for (int i = 0; i < ModelStore.BACKENDS.length; i++) {
            if (ModelStore.BACKENDS[i].equals(backend)) {
                backendAsked = true;
            }
        }
        if (!backendAsked) {
            backend = store.backend();
        }
        if (!CPU_ALLOWED && ("cpu".equals(backend) || "hybrid".equals(backend))) {
            TinyHttp.Answer blocked = TinyHttp.Answer.json(
                    "{\"error\":\"cpu is disabled: a cpu run costs hours, so it is treated as a failure\",\"backend\":\"" + escape(backend) + "\"}");
            blocked.code = 400;
            return blocked;
        }
        if (!store.ready()) {
            TinyHttp.Answer waiting = TinyHttp.Answer.json(
                    "{\"error\":\"the model is not on the device yet\",\"missing\":\""
                            + escape(store.missing()) + "\"}");
            waiting.code = 503;
            return waiting;
        }
        boolean sharded = "Vulkan0-sharded".equals(backend);
        long needMb = sharded ? 1800 : 2500;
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
        String stamp = new java.text.SimpleDateFormat("yyyyMMdd-HHmmss").format(new java.util.Date());
        boolean benchmark = text.contains("\"benchmark\":true") || text.contains("\"benchmark\": true");
        File picture = benchmark ? new File(store.root(), "bench-tmp.png") : new File(store.out(), "at2i-" + stamp + ".png");
        if (benchmark && picture.isFile()) {
            picture.delete();
        }
        boolean onNpu = "htp".equals(backend);
        extraEnv = parseEnv(field(text, "hex_env"));
        List<String> command = new ArrayList<>();
        command.add((onNpu ? hexBinary() : store.binary()).getAbsolutePath());
        command.add("--mmap");
        command.add("--diffusion-model");
        command.add(store.moss().getAbsolutePath());
        command.add("--llm");
        command.add(store.textEncoder().getAbsolutePath());
        command.add("--vae");
        command.add(store.mossVae().getAbsolutePath());
        if (store.mossTokenizer().isFile()) {
            command.add("--tokenizer");
            command.add(store.mossTokenizer().getAbsolutePath());
        }
        String accel = field(text, "accel");
        if (accel.isEmpty()) {
            accel = store.accel();
        }
        int cores = Math.max(4, Math.min(6, Runtime.getRuntime().availableProcessors()));
        command.add("-t");
        command.add(String.valueOf(cores));
        if ("turbo".equals(accel)) {
            command.add("--cfg-scale");
            command.add("1.0");
            if (steps >= 6) {
                command.add("--cache-mode");
                command.add("easycache");
                if (steps >= 10) {
                    command.add("--cache-option");
                    command.add("threshold=0.25,start=0.10,end=0.95");
                }
            }
            String loraName = store.turboLoraName();
            if (!loraName.isEmpty()) {
                command.add("--lora-model-dir");
                command.add(store.loras().getAbsolutePath());
                prompt = prompt + " <lora:" + loraName + ":1>";
            }
        } else {
            command.add("--cfg-scale");
            command.add("3.0");
            if ("taylorseer".equals(accel) && steps >= 6) {
                command.add("--cache-mode");
                command.add("taylorseer");
                command.add("--cache-option");
                command.add("Fn=2,Bn=1,threshold=0.25,warmup=2");
            } else if ("easycache".equals(accel) && steps >= 6) {
                command.add("--cache-mode");
                command.add("easycache");
                command.add("--cache-option");
                command.add("threshold=0.25,start=0.15,end=0.95");
            }
        }
        if (steps <= 8) {
            command.add("--flow-shift");
            command.add("3.0");
        }
        String gpuFlags = field(text, "gpu_flags");
        boolean useFlashAttn = gpuFlags.contains("fa");
        String vaeDev = gpuFlags.contains("vae_cpu") ? "cpu" : "Vulkan0";
        String teDev = gpuFlags.contains("te_gpu") ? "Vulkan0" : "cpu";
        if ((long) width * (long) height >= 512L * 512L) {
            command.add("--vae-tiling");
            if (!"cpu".equals(backend) && "Vulkan0".equals(vaeDev)) {
                command.add("--vae-tile-size");
                command.add("256");
                command.add("--vae-tile-overlap");
                command.add("0.125");
            }
        }
        command.add("-H");
        command.add(String.valueOf(height));
        command.add("-W");
        command.add(String.valueOf(width));
        command.add("-p");
        command.add(prompt);
        command.add("--steps");
        command.add(String.valueOf(steps));
        if (onNpu) {
            command.add("--backend");
            command.add("diffusion=HTP0,te=cpu,vae=cpu");
            command.add("--params-backend");
            command.add("diffusion=cpu");
            command.add("--flash-attn");
            command.add("on");
            String budget = field(text, "htp_budget");
            command.add("--max-vram");
            command.add("HTP0=" + (budget.isEmpty() ? "3" : budget));
        } else if ("cpu".equals(backend)) {
            command.add("--offload-to-cpu");
            command.add("--backend");
            command.add("cpu");
        } else if ("hybrid".equals(backend)) {
            command.add("--offload-to-cpu");
            command.add("--backend");
            command.add("diffusion=cpu,te=cpu,vae=" + vaeDev);
        } else if (sharded) {
            command.add("--flash-attn");
            command.add(useFlashAttn ? "on" : "off");
            command.add("--backend");
            command.add("diffusion=Vulkan0,te=" + teDev + ",vae=" + vaeDev);
            command.add("--params-backend");
            command.add("diffusion=disk,te=" + ("Vulkan0".equals(teDev) ? "disk" : "cpu") + ",vae=cpu");
            command.add("--max-vram");
            command.add("Vulkan0=" + store.vramBudgetGib(availableMb));
            long prefetchFloor = store.isMaxVramMode() ? 2500L : 4500L;
            if (availableMb > 0 && availableMb < prefetchFloor) {
                command.add("--disable-prefetch");
            }
        } else {
            command.add("--flash-attn");
            command.add(useFlashAttn ? "on" : "off");
            command.add("--backend");
            command.add("diffusion=" + backend + ",te=" + teDev + ",vae=" + vaeDev);
            if ("Vulkan0".equals(teDev) && availableMb < 7500) {
                command.add("--params-backend");
                command.add("te=disk");
            }
        }
        command.add("-s");
        command.add(String.valueOf(seed));
        command.add("-o");
        command.add(picture.getAbsolutePath());
        command.add("-v");
        long budgetSeconds = 1800 + 2L * store.secondsFor(chosen, steps, width, height);
        long totalMb = memTotalMb();
        long capKb = (store.isMaxVramMode() && totalMb > 2048) ? Math.max(7000L, totalMb - 1024L) * 1024 : 7000L * 1024;
        long freeFloorKb = store.isMaxVramMode() ? 900L * 1024 : 1500L * 1024;
        residencyKillKb = 0;
        killReason = "";
        lastExitCode = -999;
        currentRssKb = 0;
        peakRssKb = 0;
        segmentsUsed = 0;
        fellBackToCpu = false;
        cancelRequested = false;
        lastGpuOutput = "";
        actualBackend = backend;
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
            run(command, backend, gpuFlags, budgetSeconds, capKb, freeFloorKb);
            if (cancelRequested) {
                store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend, "cancelled", "已由用户手动停止");
                TinyHttp.Answer stopped = TinyHttp.Answer.json("{\"error\":\"generation cancelled by user\",\"cancelled\":true}");
                stopped.code = 499;
                return stopped;
            }
            if (residencyKillKb > 0) {
                store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend,
                        "oom_guard", "已触发防崩溃内存保护，建议降低分片显存预算或像素规模后重试");
                TinyHttp.Answer guarded = TinyHttp.Answer.json(
                        "{\"error\":\"memory guard stopped the runtime to prevent reboot\",\"residency_kill_kb\":" + residencyKillKb + "}");
                guarded.code = 503;
                return guarded;
            }
            boolean wrongNumbers = unetPeak > 0.0 && (unetPeak < 2.0 || unetPeak > 20.0);
            boolean noise = picture.isFile() && !"cpu".equals(backend) && !onNpu
                    && (PictureCheck.looksWrong(picture) || wrongNumbers);
            if (wrongNumbers) {
                Log.w(TAG, "the gpu produced numbers outside the sane range: " + unetPeak);
            }
            if (!picture.isFile() || noise) {
                if (!"cpu".equals(backend) && !onNpu && CPU_ALLOWED) {
                    lastGpuOutput = lastRuntimeOutput;
                    Log.w(TAG, noise ? "the gpu result looks like noise, falling back to the cpu"
                                     : "the gpu run produced no picture, falling back to the cpu");
                    List<String> fallback = new ArrayList<>();
                    boolean hasOffload = false;
                    int at = 0;
                    while (at < command.size()) {
                        String item = command.get(at);
                        if ("--backend".equals(item)) {
                            fallback.add(item);
                            fallback.add("cpu");
                            at += 2;
                            continue;
                        }
                        if ("--params-backend".equals(item) || "--max-vram".equals(item)) {
                            at += 2;
                            continue;
                        }
                        if ("--disable-prefetch".equals(item)) {
                            at += 1;
                            continue;
                        }
                        if ("--conv-direct".equals(item) || "--flash-attn".equals(item)
                                || "--lora-apply-mode".equals(item) || "--type".equals(item)) {
                            at += 2;
                            continue;
                        }
                        if ("--offload-to-cpu".equals(item)) {
                            hasOffload = true;
                        }
                        fallback.add(item);
                        at += 1;
                    }
                    if (!hasOffload) {
                        fallback.add("--offload-to-cpu");
                    }
                    unetDone = 0;
                    firstStepAt = 0;
                    lastStepAt = 0;
                    avgStepSec = 0.0;
                    fellBackToCpu = true;
                    actualBackend = "cpu (fallback)";
                    phaseStartedAt = System.currentTimeMillis();
                    run(fallback, "cpu", "", budgetSeconds, capKb, freeFloorKb);
                    if (cancelRequested) {
                        store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, "cpu", "cancelled", "已由用户手动停止");
                        TinyHttp.Answer stopped = TinyHttp.Answer.json("{\"error\":\"generation cancelled by user\",\"cancelled\":true}");
                        stopped.code = 499;
                        return stopped;
                    }
                }
                if (!picture.isFile()) {
                    store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend,
                            residencyKillKb > 0 ? "oom_guard" : "failed", "渲染未产出图片");
                    TinyHttp.Answer broken = TinyHttp.Answer.json(
                            "{\"error\":\"the runtime produced no picture\",\"cpu_allowed\":" + (CPU_ALLOWED ? "true" : "false")
                                    + ",\"residency_kill_kb\":" + residencyKillKb + ",\"runtime\":\""
                                    + escape(lastRuntimeOutput) + "\"}");
                    broken.code = 500;
                    return broken;
                }
            }
            store.saveJob(prompt, store.aspect(), store.tier(), width, height, steps, seed, backend, "done", "");
            if (!benchmark) {
                saveToAlbum(picture);
            }
            String encoded = base64(picture);
            return TinyHttp.Answer.json("{\"created\":0,\"backend\":\"" + escape(actualBackend)
                    + "\",\"fell_back\":" + (fellBackToCpu ? "true" : "false")
                    + ",\"segments\":" + segmentsUsed
                    + ",\"peak_rss_mb\":" + (peakRssKb / 1024)
                    + ",\"width\":" + width + ",\"height\":" + height
                    + ",\"data\":[{\"b64_json\":\"" + encoded + "\"}]}");
        } finally {
            running = false;
            startedAt = 0;
            phaseStartedAt = 0;
            activePhase = "idle";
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
        if ("htp".equals(backend)) {
            builder.environment().put("GGML_HEXAGON_RT_REPACK", "0");
        }
        for (int i = 0; i < extraEnv.size(); i++) {
            builder.environment().put(extraEnv.get(i)[0], extraEnv.get(i)[1]);
        }
        if (!"cpu".equals(backend) && !"htp".equals(backend)) {
            if (!gpuFlags.contains("no_dequant")) {
                builder.environment().put("GGML_VK_FORCE_DEQUANT_MMQ", "1");
                if (gpuFlags.contains("dcache")) {
                    long avail = memAvailableMb();
                    if (avail >= 5000) {
                        builder.environment().put("GGML_VK_DEQUANT_CACHE_MB", "1024");
                    } else if (avail >= 3500) {
                        builder.environment().put("GGML_VK_DEQUANT_CACHE_MB", "512");
                    }
                }
            }
            if (!gpuFlags.contains("no_im2col_f32")) {
                builder.environment().put("GGML_IM2COL_F32", "1");
            }
            if (!gpuFlags.contains("no_f16_b")) {
                builder.environment().put("GGML_VK_ADRENO_F16_B", "1");
            }
            if (gpuFlags.contains("large_tile")) {
                builder.environment().put("GGML_VK_ADRENO_LARGE_TILE", "1");
            }
            if (gpuFlags.contains("split_submit")) {
                builder.environment().put("GGML_VK_MAX_NODES_PER_SUBMIT", "4");
            } else if (!gpuFlags.contains("no_split_submit")) {
                builder.environment().put("GGML_VK_MAX_NODES_PER_SUBMIT", "8");
            }
            if (!gpuFlags.contains("no_serialize")) {
                builder.environment().put("GGML_VK_SERIALIZE_SUBMISSIONS", "1");
            }
            if (gpuFlags.contains("op_timing")) {
                builder.environment().put("GGML_VK_OP_TIMING", "1");
            }
            if (gpuFlags.contains("perf_log")) {
                builder.environment().put("GGML_VK_PERF_LOGGER", "1");
            }
            if (gpuFlags.contains("no_coopmat")) {
                builder.environment().put("GGML_VK_DISABLE_COOPMAT", "1");
            }
            if (gpuFlags.contains("no_fusion")) {
                builder.environment().put("GGML_VK_DISABLE_FUSION", "1");
            }
            if (gpuFlags.contains("prefer_host")) {
                builder.environment().put("GGML_VK_PREFER_HOST_MEMORY", "1");
            }
            if (gpuFlags.contains("reuse_buf")) {
                builder.environment().put("GGML_VK_REUSE_BUFFERS", "1");
            }
            if (gpuFlags.contains("no_split_k")) {
                builder.environment().put("GGML_VK_DISABLE_SPLIT_K", "1");
            }
            if (gpuFlags.contains("sd_no_f16")) {
                builder.environment().put("SD_NO_F16", "1");
            }
            if (gpuFlags.contains("no_f16acc")) {
                builder.environment().put("GGML_VK_NO_F16ACC", "1");
            }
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
                        residencyKillKb = rssKb > 0 ? rssKb : 1;
                        killReason = "rss=" + rssKb + "k free=" + (freeKb / 1024) + "MB cap=" + (rssCapKb / 1024) + "MB floor=" + (minFreeKb / 1024) + "MB";
                        Log.e(TAG, "the runtime blew its memory budget, rss " + rssKb + " kB free " + freeKb + " kB");
                        watched.destroyForcibly();
                        return;
                    }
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
            if (line.contains("get_learned_condition")) {
                activePhase = "text_encode";
            } else if (line.contains("decoding 1 latents") || line.contains("VAE decode")) {
                activePhase = "vae_decode";
            } else if (line.contains("MOSS-Image using") || line.contains("unet out:") || line.contains("sampling")) {
                activePhase = "diffusion";
            } else if (line.contains("loading tensors")) {
                activePhase = "loading";
            }
            unetPeak = Math.max(unetPeak, unetPeakIn(line));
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
    private static volatile String killReason = "";
    private static volatile int lastExitCode = -999;
    private static volatile List<String[]> extraEnv = new ArrayList<String[]>();

    private static volatile long peakRssKb = 0;

    private static volatile int segmentsUsed = 0;

    private static volatile boolean fellBackToCpu = false;

    private static volatile String actualBackend = "";

    private static volatile String activePhase = "idle";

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
