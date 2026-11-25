package com.at2i.node;

import android.content.Context;
import android.util.Log;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;


public class NodeServer {

    public static final String TAG = "at2i";

    public static final int DISCOVERY_PORT = 4711;

    private final Context context;
    private final ModelStore store;
    private TinyHttp server;
    private int port;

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
                    java.net.DatagramSocket udp = new java.net.DatagramSocket();
                    udp.setBroadcast(true);
                    udp.setSoTimeout(1000);
                    byte[] ping = "at2i?".getBytes(StandardCharsets.UTF_8);
                    udp.send(new java.net.DatagramPacket(ping, ping.length,
                            java.net.InetAddress.getByName("255.255.255.255"), DISCOVERY_PORT));
                    while (true) {
                        byte[] buffer = new byte[256];
                        java.net.DatagramPacket packet = new java.net.DatagramPacket(buffer, buffer.length);
                        try {
                            udp.receive(packet);
                        } catch (java.net.SocketTimeoutException timeout) {
                            continue;
                        }
                        String text = new String(packet.getData(), StandardCharsets.UTF_8).trim();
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
            if (path.equals("/gallery")) {
                return TinyHttp.Answer.json(gallery());
            }
            if (path.startsWith("/gallery/")) {
                return picture(path.substring("/gallery/".length()));
            }
            if (path.equals("/health")) {
                return TinyHttp.Answer.json("{\"ok\":true,\"ready\":" + store.ready()
                        + ",\"missing\":\"" + store.missing() + "\"}");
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
            TinyHttp.Answer broken = TinyHttp.Answer.json("{\"error\":\"" + error.getMessage() + "\"}");
            broken.code = 500;
            return broken;
        }
    }

    private String progress() {
        String model = store.model();
        int steps = store.stepsFor(model);
        int size = store.sideFor(model);
        long elapsed = startedAt > 0 ? (System.currentTimeMillis() - startedAt) / 1000 : 0;
        return "{\"model\":\"" + store.modelName() + "\""
                + ",\"label\":\"" + store.qualityName() + "\""
                + ",\"steps\":" + steps
                + ",\"size\":" + size
                + ",\"done\":" + unetDone
                + ",\"elapsed\":" + elapsed
                + ",\"running\":" + (running ? "true" : "false")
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
        StringBuilder items = new StringBuilder("[");
        File[] files = store.out().listFiles();
        if (files != null) {
            java.util.Arrays.sort(files);
            for (File file : files) {
                if (!file.getName().endsWith(".png")) {
                    continue;
                }
                if (items.length() > 1) {
                    items.append(',');
                }
                items.append("{\"name\":\"").append(file.getName()).append("\"}");
            }
        }
        return items.append(']').toString();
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

    private TinyHttp.Answer generateLocked(TinyHttp.Request incoming) throws Exception {
        String text = new String(incoming.body, StandardCharsets.UTF_8);
        String prompt = field(text, "prompt");
        String wantedModel = field(text, "model");
        for (int i = 0; i < ModelStore.MODELS.length; i++) {
            if (ModelStore.MODELS[i].equals(wantedModel)) {
                store.setModel(wantedModel);
            }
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
        if ("moss".equals(store.model()) && !backendAsked) {
            backend = "cpu";
            Log.w(TAG, "the moss model runs on the cpu");
        }
        if (!store.ready()) {
            TinyHttp.Answer waiting = TinyHttp.Answer.json(
                    "{\"error\":\"the model is not on the device yet\",\"missing\":\""
                            + escape(store.missing()) + "\"}");
            waiting.code = 503;
            return waiting;
        }
        long needMb = "moss".equals(store.model()) ? 2500 : 1500;
        long availableMb = memAvailableMb();
        if (availableMb >= 0 && availableMb < needMb) {
            TinyHttp.Answer low = TinyHttp.Answer.json(
                    "{\"error\":\"not enough free memory to generate\",\"available_mb\":"
                            + availableMb + ",\"need_mb\":" + needMb + "}");
            low.code = 503;
            return low;
        }
        int steps = number(text, "steps", store.stepsFor(chosen));
        int seed = number(text, "seed", 42);
        int width = number(text, "width", store.sideFor(chosen));
        int height = number(text, "height", store.sideFor(chosen));
        if (prompt.isEmpty()) {
            prompt = "a lovely cat";
        }
        String stamp = new java.text.SimpleDateFormat("yyyyMMdd-HHmmss").format(new java.util.Date());
        File picture = new File(store.out(), "at2i-" + stamp + ".png");
        List<String> command = new ArrayList<>();
        command.add(store.binary().getAbsolutePath());
        command.add("--mmap");
        if ("moss".equals(store.model()) && store.mossReady()) {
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
            command.add("--cfg-scale");
            command.add("3.0");
            if ("cpu".equals(backend)) {
                command.add("--offload-to-cpu");
            }
            command.add("--steps");
            command.add(String.valueOf(steps));
            int side = Math.max(256, Math.min(1024, Math.max(width, height)));
            command.add("-H");
            command.add(String.valueOf(side));
            command.add("-W");
            command.add(String.valueOf(side));
        } else {
            command.add("-m");
            command.add(store.checkpoint().getAbsolutePath());
            command.add("--taesd");
            command.add(store.vae().getAbsolutePath());
            command.add("--lora-model-dir");
            command.add(store.lora().getParentFile().getAbsolutePath());
            command.add("--cfg-scale");
            command.add("1");
            if (!"cpu".equals(backend)) {
                command.add("--flash-attn");
                command.add("off");
                command.add("--conv-direct");
                command.add("on");
                command.add("--lora-apply-mode");
                command.add("immediately");
                command.add("--type");
                command.add("q4_0");
            }
            command.add("-H");
            command.add(String.valueOf(height));
            command.add("-W");
            command.add(String.valueOf(width));
        }
        command.add("-p");
        if ("moss".equals(store.model())) {
            command.add(prompt);
        } else {
            command.add(prompt + "<lora:lcm-lora-sdv1-5:1>");
        }
        command.add("--steps");
        command.add(String.valueOf(steps));
        if ("cpu".equals(backend)) {
            command.add("--backend");
            command.add("cpu");
        } else if ("moss".equals(store.model())) {
            command.add("--flash-attn");
            command.add("off");
            String te = availableMb >= 7500 ? backend : "cpu";
            command.add("--backend");
            command.add("diffusion=" + backend + ",te=" + te + ",vae=cpu");
        } else {
            command.add("--backend");
            command.add("diffusion=" + backend + ",te=cpu,vae=cpu");
            command.add("--params-backend");
            command.add("cpu");
        }
        command.add("-s");
        command.add(String.valueOf(seed));
        command.add("-o");
        command.add(picture.getAbsolutePath());
        command.add("-v");
        long budgetSeconds = 1800 + 2L * store.secondsFor(chosen, steps, Math.max(width, height));
        long capKb = "moss".equals(store.model()) ? 7000L * 1024 : 3500L * 1024;
        residencyKillKb = 0;
        unetPeak = 0.0;
        unetDone = 0;
        startedAt = System.currentTimeMillis();
        running = true;
        run(command, budgetSeconds, capKb);
        running = false;
        startedAt = 0;
        boolean wrongNumbers = unetPeak > 0.0 && (unetPeak < 2.0 || unetPeak > 20.0);
        boolean noise = picture.isFile() && !"cpu".equals(backend)
                && (PictureCheck.looksWrong(picture) || wrongNumbers);
        if (wrongNumbers) {
            Log.w(TAG, "the gpu produced numbers outside the sane range: " + unetPeak);
        }
        if (!picture.isFile() || noise) {
            if (!"cpu".equals(backend)) {
                Log.w(TAG, noise ? "the gpu result looks like noise, falling back to the cpu"
                                 : "the gpu run produced no picture, falling back to the cpu");
                List<String> fallback = new ArrayList<>();
                int at = 0;
                while (at < command.size()) {
                    String item = command.get(at);
                    if ("--backend".equals(item)) {
                        fallback.add(item);
                        fallback.add("cpu");
                        at += 2;
                        continue;
                    }
                    if ("--params-backend".equals(item)) {
                        at += 2;
                        continue;
                    }
                    if ("--conv-direct".equals(item) || "--flash-attn".equals(item)
                            || "--lora-apply-mode".equals(item) || "--type".equals(item)) {
                        at += 2;
                        continue;
                    }
                    fallback.add(item);
                    at += 1;
                }
                run(fallback, budgetSeconds, capKb);
            }
            if (!picture.isFile()) {
                TinyHttp.Answer broken = TinyHttp.Answer.json(
                        "{\"error\":\"the runtime produced no picture\",\"residency_kill_kb\":" + residencyKillKb + ",\"runtime\":\""
                                + escape(lastRuntimeOutput) + "\"}");
                broken.code = 500;
                return broken;
            }
        }
        saveToAlbum(picture);
        String encoded = base64(picture);
        return TinyHttp.Answer.json("{\"created\":0,\"data\":[{\"b64_json\":\"" + encoded + "\"}]}");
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

    private String run(List<String> command, long budgetSeconds, long capKb) throws Exception {
        ProcessBuilder builder = new ProcessBuilder(command);
        builder.redirectErrorStream(true);
        builder.directory(store.root());
        store.ensureOpenclDriver();
        builder.environment().put("LD_LIBRARY_PATH",
                store.openclVendors().getAbsolutePath() + ":/system/lib64");
        builder.environment().put("OCL_ICD_VENDORS", store.openclVendors().getAbsolutePath());
        builder.environment().put("OCL_ICD_FILENAMES", "libOpenCL_adreno.so");
        builder.environment().put("OCL_ICD_ENABLE_TRACE", "1");
        store.writeOpenclRegistry();
        Log.i(TAG, "env OCL_ICD_VENDORS=" + store.openclVendors().getAbsolutePath()
            + " exists=" + new File(store.openclVendors(), "adreno.icd").isFile()
            + " LD_LIBRARY_PATH=" + builder.environment().get("LD_LIBRARY_PATH"));
        if (!"cpu".equals(store.backend())) {
            builder.environment().put("GGML_IM2COL_F32", "1");
            builder.environment().put("SD_NO_F16", "1");
            builder.environment().put("GGML_VK_NO_F16ACC", "1");
        }
        Log.i(TAG, "starting the runtime: " + command);
        Process process = builder.start();
        Log.i(TAG, "the runtime started");
        final Process watched = process;
        final long rssCapKb = capKb;
        final String binaryPath = command.get(0);
        Thread guard = new Thread(new Runnable() {
            @Override
            public void run() {
                while (watched.isAlive()) {
                    long rssKb = processRssKb(findRuntimePid(binaryPath));
                    long freeKb = memAvailableMb() * 1024;
                    if (rssKb > rssCapKb || (freeKb >= 0 && freeKb < 1200L * 1024)) {
                        residencyKillKb = rssKb;
                        Log.e(TAG, "the runtime blew its memory budget, rss " + rssKb + " kB free " + freeKb + " kB");
                        watched.destroyForcibly();
                        return;
                    }
                    try {
                        Thread.sleep(3000);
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
        StringBuilder tail = new StringBuilder();
        while ((line = reader.readLine()) != null) {
            Log.i(TAG, "runtime: " + line);
            unetPeak = Math.max(unetPeak, unetPeakIn(line));
            if (line.contains("unet out:")) {
                unetDone++;
            }
            tail.append(line).append('\n');
            if (tail.length() > 4000) {
                tail.delete(0, tail.length() - 4000);
            }
        }
        lastRuntimeOutput = tail.toString();
        if (!process.waitFor(budgetSeconds, java.util.concurrent.TimeUnit.SECONDS)) {
            process.destroyForcibly();
            Log.e(TAG, "the runtime did not finish in time");
        }
        return "";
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

    private static String lastRuntimeOutput = "";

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

    private static long startedAt = 0;

    private static boolean running = false;

    private static final AtomicBoolean BUSY = new AtomicBoolean(false);

    private static volatile long residencyKillKb = 0;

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
