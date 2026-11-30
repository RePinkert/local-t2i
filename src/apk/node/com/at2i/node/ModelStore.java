package com.at2i.node;

import android.content.Context;
import android.content.SharedPreferences;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.security.MessageDigest;

public class ModelStore {

    public static final String TAG = "at2i";

    public static final String[] MODELS = {"moss"};

    public static final String[] BACKENDS = {"Vulkan0-sharded", "hybrid", "Vulkan0", "htp", "cpu"};

    public static final String[] ASPECTS = {"1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3"};

    public static final String[] TIERS = {"hd", "fhd", "qhd"};

    public static final String[] ACCELS = {"taylorseer", "easycache", "standard", "turbo"};

    public static final int[] STEP_CHOICES = {4, 8, 16, 25};

    private final Context context;

    public ModelStore(Context context) {
        this.context = context;
    }

    public File root() {
        File dir = new File(context.getFilesDir(), "at2i");
        if (!dir.isDirectory() && !dir.mkdirs()) {
            Log.e(TAG, "could not make " + dir);
        }
        return dir;
    }

    public File models() {
        File dir = new File(root(), "models");
        if (!dir.isDirectory() && !dir.mkdirs()) {
            Log.e(TAG, "could not make " + dir);
        }
        return dir;
    }

    public File loras() {
        File dir = new File(models(), "loras");
        if (!dir.isDirectory() && !dir.mkdirs()) {
            Log.e(TAG, "could not make " + dir);
        }
        return dir;
    }

    public File out() {
        File dir = new File(root(), "out");
        if (!dir.isDirectory() && !dir.mkdirs()) {
            Log.e(TAG, "could not make " + dir);
        }
        return dir;
    }

    public File binary() {
        File library = new File(context.getApplicationInfo().nativeLibraryDir, "libat2isd.so");
        if (library.isFile()) {
            return library;
        }
        return new File(root(), "sd");
    }

    public void makeBinaryRunnable() {
        File library = binary();
        if (!library.isFile()) {
            throw new IllegalStateException("the runtime is not installed");
        }
        library.setExecutable(true, false);
        library.setReadable(true, false);
    }

    public String model() {
        return "moss";
    }

    public void setModel(String model) {
        getPreferences().edit().putString("model", "moss").apply();
    }

    public String modelName() {
        return "MOSS-Image";
    }

    public String aspect() {
        String value = getPreferences().getString("aspect", "16:9");
        for (int i = 0; i < ASPECTS.length; i++) {
            if (ASPECTS[i].equals(value)) {
                return value;
            }
        }
        return "16:9";
    }

    public void setAspect(String value) {
        for (int i = 0; i < ASPECTS.length; i++) {
            if (ASPECTS[i].equals(value)) {
                getPreferences().edit().putString("aspect", value).apply();
                return;
            }
        }
    }

    public String tier() {
        String value = getPreferences().getString("tier", "hd");
        for (int i = 0; i < TIERS.length; i++) {
            if (TIERS[i].equals(value)) {
                return value;
            }
        }
        return "hd";
    }

    public void setTier(String value) {
        for (int i = 0; i < TIERS.length; i++) {
            if (TIERS[i].equals(value)) {
                getPreferences().edit().putString("tier", value).apply();
                return;
            }
        }
    }

    public String tierLabel() {
        String t = tier();
        if ("hd".equals(t)) {
            return "1K 高清";
        }
        if ("qhd".equals(t)) {
            return "2K 超清";
        }
        return "FHD 全高清";
    }

    public long targetPixelsFor(String t) {
        if ("hd".equals(t)) {
            return 1048576L;
        }
        if ("qhd".equals(t)) {
            return 3686400L;
        }
        return 2073600L;
    }

    private int[] ratioParts(String ratio) {
        String[] parts = ratio.split(":");
        if (parts.length == 2) {
            try {
                int rw = Integer.parseInt(parts[0]);
                int rh = Integer.parseInt(parts[1]);
                if (rw > 0 && rh > 0) {
                    return new int[]{rw, rh};
                }
            } catch (NumberFormatException ignored) {
            }
        }
        return new int[]{1, 1};
    }

    public int widthFor(String ratio, String t) {
        int[] parts = ratioParts(ratio);
        long pixels = targetPixelsFor(t);
        double raw = Math.sqrt(pixels * ((double) parts[0] / (double) parts[1]));
        int aligned = ((int) Math.round(raw / 64.0)) * 64;
        return Math.max(256, Math.min(2560, aligned));
    }

    public int heightFor(String ratio, String t) {
        int[] parts = ratioParts(ratio);
        long pixels = targetPixelsFor(t);
        double raw = Math.sqrt(pixels * ((double) parts[1] / (double) parts[0]));
        int aligned = ((int) Math.round(raw / 64.0)) * 64;
        return Math.max(256, Math.min(2560, aligned));
    }

    public int width() {
        return widthFor(aspect(), tier());
    }

    public int height() {
        return heightFor(aspect(), tier());
    }

    public int steps() {
        int value = getPreferences().getInt("steps", 4);
        if (value < 1 || value > 50) {
            return 4;
        }
        return value;
    }

    public void setSteps(int value) {
        if (value >= 1 && value <= 50) {
            getPreferences().edit().putInt("steps", value).apply();
        }
    }

    public String accel() {
        String value = getPreferences().getString("accel", "taylorseer");
        for (int i = 0; i < ACCELS.length; i++) {
            if (ACCELS[i].equals(value)) {
                return value;
            }
        }
        return "taylorseer";
    }

    public void setAccel(String value) {
        for (int i = 0; i < ACCELS.length; i++) {
            if (ACCELS[i].equals(value)) {
                getPreferences().edit().putString("accel", value).apply();
                return;
            }
        }
    }

    public String accelLabel() {
        String a = accel();
        if ("taylorseer".equals(a)) {
            return "TaylorSeer 预测加速";
        }
        if ("turbo".equals(a)) {
            return "极速单路 (CFG 1.0)";
        }
        if ("standard".equals(a)) {
            return "标准质量 (CFG 3.0)";
        }
        return "DiT 缓存加速 (EasyCache)";
    }

    public String qualityName() {
        int w = width();
        int h = height();
        int s = steps();
        return aspect() + " · " + w + "×" + h + " px · " + s + " 步";
    }

    public int secondsFor(String model, int stepCount, int w, int h) {
        double pixelScale = Math.max(1.0, ((double) w * (double) h) / (512.0 * 512.0));
        double perStep = ("hybrid".equals(backend()) || "cpu".equals(backend())) ? 155.0 : 182.0;
        perStep *= Math.pow(pixelScale, 1.05);
        String a = accel();
        if ("turbo".equals(a)) {
            perStep *= 0.50;
        } else if ("taylorseer".equals(a) && stepCount >= 6) {
            perStep *= 0.52;
        } else if ("easycache".equals(a) && stepCount >= 6) {
            perStep *= 0.65;
        }
        double overhead = 42.0 + 30.0 * Math.pow(pixelScale, 0.9);
        return (int) Math.max(60.0, Math.min(28800.0, overhead + perStep * Math.max(1, stepCount)));
    }

    public String backend() {
        String value = getPreferences().getString("backend", "Vulkan0-sharded");
        for (int i = 0; i < BACKENDS.length; i++) {
            if (BACKENDS[i].equals(value)) {
                return value;
            }
        }
        return "Vulkan0-sharded";
    }

    public void setBackend(String backend) {
        for (int i = 0; i < BACKENDS.length; i++) {
            if (BACKENDS[i].equals(backend)) {
                getPreferences().edit().putString("backend", backend).apply();
                return;
            }
        }
    }

    public String backendLabel() {
        String value = backend();
        if ("htp".equals(value)) {
            return "NPU (HTP0)";
        }
        if ("hybrid".equals(value)) {
            return "混合加速 (CPU+GPU)";
        }
        if ("Vulkan0-sharded".equals(value)) {
            return "GPU 分片";
        }
        if ("Vulkan0".equals(value)) {
            return "GPU 全量";
        }
        return "CPU 多核";
    }

    public boolean isMaxVramMode() {
        return "max".equals(getPreferences().getString("vram_gib", ""));
    }

    public String vramBudgetMode() {
        String custom = getPreferences().getString("vram_gib", "");
        if ("max".equals(custom) || "1.5".equals(custom) || "2.0".equals(custom) || "3.0".equals(custom)) {
            return custom;
        }
        return custom.isEmpty() ? "max" : custom;
    }

    public String vramBudgetGib(long availableMb) {
        String custom = getPreferences().getString("vram_gib", "");
        double wanted;
        if ("max".equals(custom) || custom.isEmpty()) {
            if (availableMb > 0) {
                wanted = Math.max(1.5, Math.min(12.0, (availableMb - 1024.0) / 1024.0));
            } else {
                wanted = 3.0;
            }
            return String.format(java.util.Locale.US, "%.1f", wanted);
        }
        try {
            wanted = Double.parseDouble(custom);
        } catch (NumberFormatException ignored) {
            wanted = 2.0;
        }
        if (availableMb > 0 && availableMb < 3200 && wanted > 1.5) {
            wanted = 1.5;
        }
        return String.format(java.util.Locale.US, "%.1f", wanted);
    }

    public void setVramBudgetGib(String gib) {
        getPreferences().edit().putString("vram_gib", gib == null ? "" : gib.trim()).apply();
    }

    public void saveJob(String prompt, String aspect, String tier, int w, int h, int steps, int seed, String backend, String status, String note) {
        getPreferences().edit()
                .putString("job_prompt", prompt == null ? "" : prompt)
                .putString("job_aspect", aspect == null ? "16:9" : aspect)
                .putString("job_tier", tier == null ? "fhd" : tier)
                .putInt("job_width", w)
                .putInt("job_height", h)
                .putInt("job_steps", steps)
                .putInt("job_seed", seed)
                .putString("job_backend", backend == null ? "Vulkan0-sharded" : backend)
                .putString("job_status", status == null ? "idle" : status)
                .putString("job_note", note == null ? "" : note)
                .putLong("job_updated", System.currentTimeMillis())
                .apply();
    }

    public void markRunningJobInterrupted() {
        SharedPreferences prefs = getPreferences();
        if ("running".equals(prefs.getString("job_status", ""))) {
            prefs.edit()
                    .putString("job_status", "interrupted")
                    .putString("job_note", "上次渲染因进程中断或设备重启未完成，可一键降档重试")
                    .putLong("job_updated", System.currentTimeMillis())
                    .apply();
        }
    }

    public void clearJobAlert() {
        SharedPreferences prefs = getPreferences();
        String status = prefs.getString("job_status", "");
        if ("interrupted".equals(status) || "oom_guard".equals(status)) {
            prefs.edit().putString("job_status", "dismissed").apply();
        }
    }

    public String lastJobJson() {
        SharedPreferences prefs = getPreferences();
        String status = prefs.getString("job_status", "idle");
        String prompt = prefs.getString("job_prompt", "");
        String note = prefs.getString("job_note", "");
        return "{\"status\":\"" + escapeJson(status) + "\""
                + ",\"prompt\":\"" + escapeJson(prompt) + "\""
                + ",\"aspect\":\"" + escapeJson(prefs.getString("job_aspect", aspect())) + "\""
                + ",\"tier\":\"" + escapeJson(prefs.getString("job_tier", tier())) + "\""
                + ",\"width\":" + prefs.getInt("job_width", width())
                + ",\"height\":" + prefs.getInt("job_height", height())
                + ",\"steps\":" + prefs.getInt("job_steps", steps())
                + ",\"backend\":\"" + escapeJson(prefs.getString("job_backend", backend())) + "\""
                + ",\"note\":\"" + escapeJson(note) + "\""
                + "}";
    }

    private static String escapeJson(String text) {
        if (text == null) {
            return "";
        }
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < text.length() && i < 500; i++) {
            char c = text.charAt(i);
            if (c == '"' || c == '\\') {
                out.append('\\').append(c);
            } else if (c == '\n' || c == '\r') {
                out.append(' ');
            } else if (c >= ' ') {
                out.append(c);
            }
        }
        return out.toString();
    }

    private SharedPreferences getPreferences() {
        return context.getSharedPreferences("at2i", Context.MODE_PRIVATE);
    }

    public File moss() {
        return new File(models(), "MOSS-Image-SFT-Q4_K.gguf");
    }

    public File textEncoder() {
        return new File(models(), "Qwen3.5-9B-UD-IQ2_XXS.gguf");
    }

    public File mossVae() {
        return new File(models(), "flux2-vae_small.safetensors");
    }

    public File mossTokenizer() {
        return new File(models(), "tokenizer.json");
    }

    public String turboLoraName() {
        File[] files = loras().listFiles();
        if (files == null) {
            return "";
        }
        for (File f : files) {
            if (f.isFile() && f.getName().endsWith(".safetensors")) {
                String name = f.getName();
                return name.substring(0, name.length() - ".safetensors".length());
            }
        }
        return "";
    }

    public boolean ready() {
        return mossReady() && binary().isFile();
    }

    public boolean mossReady() {
        return moss().isFile() && textEncoder().isFile() && mossVae().isFile() && mossTokenizer().isFile();
    }

    public String missing() {
        StringBuilder gaps = new StringBuilder();
        if (!moss().isFile()) {
            gaps.append(moss().getName()).append(' ');
        }
        if (!textEncoder().isFile()) {
            gaps.append(textEncoder().getName()).append(' ');
        }
        if (!mossVae().isFile()) {
            gaps.append(mossVae().getName()).append(' ');
        }
        if (!mossTokenizer().isFile()) {
            gaps.append(mossTokenizer().getName()).append(' ');
        }
        if (!binary().isFile()) {
            gaps.append("the runtime ");
        }
        return gaps.toString().trim();
    }

    public void unpackBinary() throws Exception {
        File library = new File(context.getApplicationInfo().nativeLibraryDir, "libat2isd.so");
        if (library.isFile()) {
            makeBinaryRunnable();
            return;
        }
        File target = new File(root(), "sd");
        InputStream input = context.getAssets().open("sd");
        OutputStream output = new FileOutputStream(target);
        byte[] buffer = new byte[65536];
        int read;
        while ((read = input.read(buffer)) > 0) {
            output.write(buffer, 0, read);
        }
        output.close();
        input.close();
        makeBinaryRunnable();
    }

    public void download(String url, File target, String sha256, Progress progress) throws Exception {
        if (target.isFile() && target.length() > 0 && sha256 != null && sha256(target, sha256)) {
            progress.done(target.getName());
            return;
        }
        File part = new File(target.getParentFile(), target.getName() + ".part");
        long existing = part.isFile() ? part.length() : 0;
        HttpURLConnection connection = (HttpURLConnection) new URL(url).openConnection();
        connection.setConnectTimeout(30000);
        connection.setReadTimeout(60000);
        connection.setInstanceFollowRedirects(true);
        if (existing > 0) {
            connection.setRequestProperty("Range", "bytes=" + existing + "-");
        }
        int code = connection.getResponseCode();
        boolean resumed = code == 206 && existing > 0;
        long contentLength = connection.getContentLengthLong();
        long total = contentLength > 0 ? (resumed ? existing + contentLength : contentLength) : -1;
        long done = resumed ? existing : 0;
        InputStream input = connection.getInputStream();
        OutputStream output = new FileOutputStream(part, resumed);
        byte[] buffer = new byte[65536];
        int read;
        while ((read = input.read(buffer)) > 0) {
            output.write(buffer, 0, read);
            done += read;
            if (total > 0) {
                progress.running(target.getName(), done, total);
            }
        }
        output.close();
        input.close();
        connection.disconnect();
        if (sha256 != null && !sha256(part, sha256)) {
            part.delete();
            throw new IllegalStateException("checksum mismatch for " + target.getName());
        }
        if (target.isFile()) {
            target.delete();
        }
        part.renameTo(target);
        progress.done(target.getName());
    }

    private boolean sha256(File file, String wanted) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        InputStream input = new java.io.FileInputStream(file);
        byte[] buffer = new byte[65536];
        int read;
        while ((read = input.read(buffer)) > 0) {
            digest.update(buffer, 0, read);
        }
        input.close();
        StringBuilder hex = new StringBuilder();
        for (byte value : digest.digest()) {
            hex.append(String.format("%02x", value));
        }
        return hex.toString().equalsIgnoreCase(wanted);
    }

    public interface Progress {
        void running(String name, long done, long total);

        void done(String name);
    }
}
