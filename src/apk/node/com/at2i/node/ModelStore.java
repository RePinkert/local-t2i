package com.at2i.node;

import android.content.Context;
import android.content.SharedPreferences;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;

public class ModelStore {

    public static final String TAG = "at2i";

    public static final String[] MODELS = {"moss"};

    public static final String[] BACKENDS = {"auto", "htp", "vulkan"};

    public static final String[] ASPECTS = {"1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3"};

    public static final String[] TIERS = {"hd", "fhd"};

    public static final String[] ACCELS = {"turbo", "hybrid", "guided", "full"};

    public static final int[] STEP_CHOICES = {4, 8, 16, 25};

    private static final java.util.Map<String, LoraCheck.Verdict> LORA_CACHE = new java.util.HashMap<String, LoraCheck.Verdict>();
    private static final java.util.Map<String, BundledLoraMeta> BUNDLED_LORA_META = new java.util.HashMap<String, BundledLoraMeta>();
    private static volatile boolean bundledLorasChecked = false;

    private static final class BundledLoraMeta {
        final String filename;
        final String sha256;
        final int steps;
        final String credit;
        final String sourceUrl;
        final String license;

        BundledLoraMeta(String filename, String sha256, int steps, String credit, String sourceUrl, String license) {
            this.filename = filename;
            this.sha256 = sha256;
            this.steps = steps;
            this.credit = credit;
            this.sourceUrl = sourceUrl;
            this.license = license;
        }
    }

    private final Context context;

    public ModelStore(Context context) {
        this.context = context;
        try {
            extractBundledLoras();
        } catch (Throwable ignored) {
        }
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

    public File checkpoints() {
        File dir = new File(models(), "checkpoints");
        if (!dir.isDirectory() && !dir.mkdirs()) {
            Log.e(TAG, "could not make " + dir);
        }
        return dir;
    }

    public File pendingCheckpoints() {
        File dir = new File(checkpoints(), ".pending");
        if (!dir.isDirectory() && !dir.mkdirs()) {
            Log.e(TAG, "could not make " + dir);
        }
        return dir;
    }

    public File externalModels() {
        File dir = context.getExternalFilesDir("models");
        if (dir != null && !dir.isDirectory()) {
            dir.mkdirs();
        }
        return dir;
    }

    public File externalLoras() {
        File ext = externalModels();
        if (ext == null) {
            return null;
        }
        File dir = new File(ext, "loras");
        if (!dir.isDirectory()) {
            dir.mkdirs();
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
        String value = getPreferences().getString("aspect", "1:1");
        for (int i = 0; i < ASPECTS.length; i++) {
            if (ASPECTS[i].equals(value)) {
                return value;
            }
        }
        return "1:1";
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
            return "1K";
        }
        return "FHD";
    }

    public long targetPixelsFor(String t) {
        if ("hd".equals(t)) {
            return 1048576L;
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
        int value = getPreferences().getInt("steps", 16);
        if (value < 1 || value > 50) {
            return 16;
        }
        return value;
    }

    public void setSteps(int value) {
        if (value >= 1 && value <= 50) {
            getPreferences().edit().putInt("steps", value).apply();
        }
    }

    public String accel() {
        String value = getPreferences().getString("accel", "full");
        for (int i = 0; i < ACCELS.length; i++) {
            if (ACCELS[i].equals(value)) {
                return value;
            }
        }
        return "full";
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
        if ("full".equals(a)) {
            return "精细画质 (全程 CFG 3.0)";
        }
        if ("turbo".equals(a)) {
            return "极速直出 (单路 CFG 1.0)";
        }
        if ("hybrid".equals(a)) {
            return "分段精修 (前段 CFG 3→后段加速)";
        }
        return "均衡引导 (CFG 3→1)";
    }

    public String qualityName() {
        int w = width();
        int h = height();
        int s = steps();
        return aspect() + " · " + w + "×" + h + " px · " + s + " 步";
    }

    public int secondsFor(String model, int stepCount, int w, int h) {
        return NpuPlan.seconds(accel(), stepCount, w, h, 80, !lora().isEmpty(), hasQnnVae());
    }

    public int secondsFor(String accelMode, int stepCount, int w, int h, int promptChars, boolean hasLora) {
        return NpuPlan.seconds(accelMode, stepCount, w, h, promptChars, hasLora, hasQnnVae());
    }

    public String engineMode() {
        String value = getPreferences().getString("engine_mode", "auto");
        if ("htp".equals(value) || "vulkan".equals(value) || "auto".equals(value)) {
            return value;
        }
        return "auto";
    }

    public void setEngineMode(String value) {
        if ("htp".equals(value) || "vulkan".equals(value) || "auto".equals(value)) {
            getPreferences().edit().putString("engine_mode", value).apply();
        }
    }

    public String effectiveEngine() {
        String mode = engineMode();
        if ("htp".equals(mode)) {
            return SystemTelemetry.hasUsableNpu(context) ? "htp" : "vulkan";
        }
        if ("vulkan".equals(mode)) {
            return "vulkan";
        }
        return SystemTelemetry.hasUsableNpu(context) ? "htp" : "vulkan";
    }

    public boolean lanEnabled() {
        return getPreferences().getBoolean("lan_enabled", false);
    }

    public void setLanEnabled(boolean enabled) {
        getPreferences().edit().putBoolean("lan_enabled", enabled).apply();
    }

    public static final String DEFAULT_ACCEL_LORA = "moss_image_sft_4step_v2.0_rank1";

    public java.util.List<String> activeLoras() {
        java.util.List<String> out = new java.util.ArrayList<String>();
        String raw = getPreferences().getString("active_loras_csv", "");
        if (raw != null && !raw.trim().isEmpty()) {
            String[] parts = raw.split("\n");
            for (int i = 0; i < parts.length; i++) {
                String clean = stripSafetensors(parts[i].trim());
                if (clean.isEmpty() || out.contains(clean)) {
                    continue;
                }
                File f = loraFile(clean);
                if (f != null && f.isFile()) {
                    out.add(clean);
                }
            }
        }
        if (out.isEmpty()) {
            String legacy = lora();
            if (!legacy.isEmpty()) {
                out.add(legacy);
            }
        }
        if (out.isEmpty() && !getPreferences().getBoolean("lora_user_configured", false)) {
            File def = loraFile(DEFAULT_ACCEL_LORA);
            if (def != null && def.isFile()) {
                out.add(DEFAULT_ACCEL_LORA);
            }
        }
        return out;
    }

    public static boolean isAccelLoraName(String name) {
        if (name == null) {
            return false;
        }
        String low = stripSafetensors(name.trim()).toLowerCase(java.util.Locale.US);
        return DEFAULT_ACCEL_LORA.equals(low)
                || low.contains("4step")
                || low.contains("4_step")
                || low.contains("4-step")
                || low.contains("8step")
                || low.contains("8_step")
                || low.contains("8-step")
                || low.contains("4步")
                || low.contains("8步");
    }

    public static boolean isFourStepAccelLoraName(String name) {
        if (name == null) {
            return false;
        }
        String low = stripSafetensors(name.trim()).toLowerCase(java.util.Locale.US);
        return low.contains("4step") || low.contains("4_step") || low.contains("4-step") || low.contains("4步");
    }

    public boolean hasAccelLoraActive() {
        java.util.List<String> cur = activeLoras();
        for (int i = 0; i < cur.size(); i++) {
            if (isAccelLoraName(cur.get(i))) {
                return true;
            }
        }
        return false;
    }

    public void setActiveLoras(java.util.List<String> names) {
        StringBuilder sb = new StringBuilder();
        String first = "";
        if (names != null) {
            for (int i = 0; i < names.size(); i++) {
                String clean = stripSafetensors(names.get(i).trim());
                if (clean.isEmpty()) {
                    continue;
                }
                File f = loraFile(clean);
                if (f == null || !f.isFile()) {
                    continue;
                }
                if (sb.length() > 0) {
                    sb.append('\n');
                } else {
                    first = clean;
                }
                sb.append(clean);
            }
        }
        getPreferences().edit()
                .putString("active_loras_csv", sb.toString())
                .putString("lora", first)
                .putBoolean("lora_user_configured", true)
                .apply();
    }

    public void toggleLora(String name, boolean enabled) {
        String clean = stripSafetensors(name == null ? "" : name.trim());
        if (clean.isEmpty()) {
            return;
        }
        java.util.List<String> cur = new java.util.ArrayList<String>(activeLoras());
        if (enabled) {
            File f = loraFile(clean);
            if (f != null && f.isFile() && !cur.contains(clean)) {
                cur.add(clean);
            }
        } else {
            cur.remove(clean);
        }
        setActiveLoras(cur);
    }

    public String activeLorasJson() {
        java.util.List<String> cur = activeLoras();
        StringBuilder out = new StringBuilder("[");
        for (int i = 0; i < cur.size(); i++) {
            String n = cur.get(i);
            if (i > 0) {
                out.append(',');
            }
            out.append("{\"name\":\"").append(escapeJson(n)).append("\"")
                    .append(",\"strength\":").append(String.format(java.util.Locale.US, "%.2f", loraStrength(n)))
                    .append(",\"trigger\":\"").append(escapeJson(loraTrigger(n))).append("\"")
                    .append('}');
        }
        return out.append(']').toString();
    }

    public String backend() {
        String value = getPreferences().getString("backend", "htp");
        for (int i = 0; i < BACKENDS.length; i++) {
            if (BACKENDS[i].equals(value)) {
                return value;
            }
        }
        return "htp";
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
        return "Hexagon NPU (HTP0)";
    }

    public String lora() {
        String name = getPreferences().getString("lora", "");
        if (name == null || name.isEmpty()) {
            return "";
        }
        File file = loraFile(name);
        if (file == null || !file.isFile()) {
            return "";
        }
        return name;
    }

    public void setLora(String name) {
        String previous = lora();
        java.util.List<String> cur = new java.util.ArrayList<String>(activeLoras());
        boolean clear = name == null || name.trim().isEmpty();
        String chosen = "";
        if (clear) {
            if (!previous.isEmpty()) {
                cur.remove(previous);
            } else {
                cur.clear();
            }
        } else {
            chosen = stripSafetensors(name.trim());
            File target = loraFile(chosen);
            if (target == null || !target.isFile()) {
                return;
            }
            if (!previous.isEmpty() && !previous.equals(chosen)) {
                cur.remove(previous);
            }
            if (!cur.contains(chosen)) {
                cur.add(chosen);
            }
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < cur.size(); i++) {
            String clean = stripSafetensors(cur.get(i).trim());
            if (clean.isEmpty()) {
                continue;
            }
            File f = loraFile(clean);
            if (f == null || !f.isFile()) {
                continue;
            }
            if (sb.length() > 0) {
                sb.append('\n');
            }
            sb.append(clean);
        }
        getPreferences().edit()
                .putString("active_loras_csv", sb.toString())
                .putString("lora", chosen)
                .putBoolean("lora_user_configured", true)
                .apply();
    }

    public double loraStrength() {
        String current = lora();
        if (current.isEmpty()) {
            return 1.0;
        }
        return loraStrength(current);
    }

    public double loraStrength(String name) {
        if (name == null || name.trim().isEmpty()) {
            return 1.0;
        }
        String clean = stripSafetensors(name.trim());
        float value = getPreferences().getFloat("lora_strength_" + clean, 1.0f);
        if (value < 0.1f || value > 1.5f) {
            return 1.0;
        }
        return Math.round(value * 100.0) / 100.0;
    }

    public void setLoraStrength(double strength) {
        String current = lora();
        if (!current.isEmpty()) {
            setLoraStrength(current, strength);
        }
    }

    public void setLoraStrength(String name, double strength) {
        if (name == null || name.trim().isEmpty()) {
            return;
        }
        String clean = stripSafetensors(name.trim());
        double clamped = Math.max(0.1, Math.min(1.5, strength));
        getPreferences().edit().putFloat("lora_strength_" + clean, (float) clamped).apply();
    }

    public void removeLoraStrength(String name) {
        if (name == null || name.trim().isEmpty()) {
            return;
        }
        String clean = stripSafetensors(name.trim());
        getPreferences().edit().remove("lora_strength_" + clean).apply();
    }

    public File loraFile(String name) {
        if (name == null || name.isEmpty()) {
            return null;
        }
        String clean = stripSafetensors(name.trim());
        if (clean.isEmpty() || clean.contains("/") || clean.contains("\\") || clean.contains("..")) {
            return null;
        }
        return new File(loras(), clean + ".safetensors");
    }

    public static String stripSafetensors(String name) {
        if (name.endsWith(".safetensors")) {
            return name.substring(0, name.length() - ".safetensors".length());
        }
        return name;
    }

    public String loraTrigger(String name) {
        if (name == null || name.trim().isEmpty()) {
            return "";
        }
        String clean = stripSafetensors(name.trim());
        String val = getPreferences().getString("lora_trigger_" + clean, "");
        return val == null ? "" : val.trim();
    }

    public void setLoraTrigger(String name, String trigger) {
        if (name == null || name.trim().isEmpty()) {
            return;
        }
        String clean = stripSafetensors(name.trim());
        String cleanTrigger = trigger == null ? "" : trigger.trim();
        getPreferences().edit().putString("lora_trigger_" + clean, cleanTrigger).apply();
    }

    public void removeLoraTrigger(String name) {
        if (name == null || name.trim().isEmpty()) {
            return;
        }
        String clean = stripSafetensors(name.trim());
        getPreferences().edit().remove("lora_trigger_" + clean).apply();
    }

    public LoraCheck.Verdict checkLora(File lora) {
        if (lora == null || !lora.isFile()) {
            return new LoraCheck.Verdict(false, "找不到指定的 LoRA 文件", 0, 0);
        }
        File base = activeMoss();
        if (!base.isFile()) {
            return LoraCheck.checkUniversal(lora);
        }
        String key = lora.getAbsolutePath() + ":" + lora.length() + ":" + lora.lastModified()
                + ":" + base.length() + ":" + base.lastModified();
        synchronized (LORA_CACHE) {
            LoraCheck.Verdict cached = LORA_CACHE.get(key);
            if (cached != null) {
                return cached;
            }
        }
        LoraCheck.Verdict verdict = LoraCheck.check(lora, base);
        if (!verdict.ok) {
            LoraCheck.Verdict univ = LoraCheck.checkUniversal(lora);
            if (univ.ok) {
                verdict = univ;
            }
        }
        synchronized (LORA_CACHE) {
            LORA_CACHE.put(key, verdict);
        }
        return verdict;
    }

    public void syncExternalLoras() {
        File ext = externalLoras();
        if (ext == null || !ext.isDirectory()) {
            return;
        }
        File[] files = ext.listFiles();
        if (files == null) {
            return;
        }
        for (int i = 0; i < files.length; i++) {
            File src = files[i];
            if (!src.isFile() || !src.getName().endsWith(".safetensors")) {
                continue;
            }
            File dst = new File(loras(), src.getName());
            if (dst.isFile() && dst.length() == src.length()) {
                continue;
            }
            try {
                copyFile(src, dst);
            } catch (Exception error) {
                Log.w(TAG, "could not import lora " + src.getName(), error);
            }
        }
    }

    private static void copyFile(File src, File dst) throws Exception {
        File tmp = new File(dst.getParentFile(), dst.getName() + ".part");
        InputStream in = new java.io.FileInputStream(src);
        OutputStream out = new FileOutputStream(tmp);
        byte[] buf = new byte[65536];
        int read;
        while ((read = in.read(buf)) > 0) {
            out.write(buf, 0, read);
        }
        out.close();
        in.close();
        if (dst.isFile()) {
            dst.delete();
        }
        tmp.renameTo(dst);
    }

    public synchronized void extractBundledLoras() {
        if (bundledLorasChecked) {
            return;
        }
        bundledLorasChecked = true;
        String rawJson;
        try {
            InputStream in = context.getAssets().open("loras/bundled_loras.json");
            try {
                ByteArrayOutputStream baos = new ByteArrayOutputStream();
                byte[] buf = new byte[8192];
                int n;
                while ((n = in.read(buf)) > 0) {
                    baos.write(buf, 0, n);
                }
                rawJson = new String(baos.toByteArray(), StandardCharsets.UTF_8);
            } finally {
                in.close();
            }
        } catch (Exception ignored) {
            return;
        }
        try {
            JSONArray arr = new JSONArray(rawJson);
            SharedPreferences prefs = getPreferences();
            for (int i = 0; i < arr.length(); i++) {
                JSONObject obj = arr.optJSONObject(i);
                if (obj == null) {
                    continue;
                }
                String filename = obj.optString("filename", "").trim();
                if (filename.isEmpty() || !filename.endsWith(".safetensors")
                        || filename.contains("/") || filename.contains("\\") || filename.contains("..")) {
                    continue;
                }
                String name = stripSafetensors(filename);
                String sha = obj.optString("sha256", "").trim().toLowerCase(java.util.Locale.US);
                int steps = obj.optInt("steps", 0);
                String credit = obj.optString("credit", "").trim();
                String sourceUrl = obj.optString("source_url", "").trim();
                String license = obj.optString("license", "").trim();
                BUNDLED_LORA_META.put(name, new BundledLoraMeta(filename, sha, steps, credit, sourceUrl, license));
                String prefKey = "bundled_lora_extracted_" + (sha.isEmpty() ? name : sha);
                if (prefs.getBoolean(prefKey, false)) {
                    continue;
                }
                File dst = new File(loras(), filename);
                if (dst.isFile() && (sha.isEmpty() || sha256(dst, sha))) {
                    prefs.edit().putBoolean(prefKey, true).apply();
                    continue;
                }
                File part = new File(loras(), filename + ".part");
                InputStream assetIn = context.getAssets().open("loras/" + filename);
                OutputStream fileOut = new FileOutputStream(part);
                try {
                    byte[] buf = new byte[65536];
                    int read;
                    while ((read = assetIn.read(buf)) > 0) {
                        fileOut.write(buf, 0, read);
                    }
                } finally {
                    fileOut.close();
                    assetIn.close();
                }
                if (!sha.isEmpty() && !sha256(part, sha)) {
                    part.delete();
                    Log.w(TAG, "bundled lora sha256 mismatch: " + filename);
                    continue;
                }
                if (dst.isFile()) {
                    dst.delete();
                }
                if (part.renameTo(dst)) {
                    prefs.edit().putBoolean(prefKey, true).apply();
                }
            }
        } catch (Exception error) {
            Log.w(TAG, "could not extract bundled loras", error);
        }
    }

    public String loraListJson() {
        extractBundledLoras();
        syncExternalLoras();
        StringBuilder out = new StringBuilder("[");
        File[] files = loras().listFiles();
        if (files != null) {
            java.util.Arrays.sort(files);
            int count = 0;
            for (int i = 0; i < files.length; i++) {
                File f = files[i];
                if (!f.isFile() || !f.getName().endsWith(".safetensors")) {
                    continue;
                }
                String name = stripSafetensors(f.getName());
                LoraCheck.Verdict v = checkLora(f);
                long sizeMb = Math.max(1L, Math.round(f.length() / (1024.0 * 1024.0)));
                BundledLoraMeta meta = BUNDLED_LORA_META.get(name);
                if (count > 0) {
                    out.append(',');
                }
                out.append("{\"name\":\"").append(escapeJson(name)).append("\"")
                        .append(",\"trigger\":\"").append(escapeJson(loraTrigger(name))).append("\"")
                        .append(",\"strength\":").append(String.format(java.util.Locale.US, "%.2f", loraStrength(name)))
                        .append(",\"size_mb\":").append(sizeMb)
                        .append(",\"ok\":").append(v.ok ? "true" : "false")
                        .append(",\"reason\":\"").append(escapeJson(v.reason)).append("\"")
                        .append(",\"modules\":").append(v.modules)
                        .append(",\"rank\":").append(v.rank);
                if (meta != null) {
                    if (!meta.credit.isEmpty()) {
                        out.append(",\"credit\":\"").append(escapeJson(meta.credit)).append("\"");
                    }
                    if (!meta.sourceUrl.isEmpty()) {
                        out.append(",\"source_url\":\"").append(escapeJson(meta.sourceUrl)).append("\"");
                    }
                    if (!meta.license.isEmpty()) {
                        out.append(",\"license\":\"").append(escapeJson(meta.license)).append("\"");
                    }
                    if (meta.steps > 0) {
                        out.append(",\"steps\":").append(meta.steps);
                    }
                }
                out.append('}');
                count++;
            }
        }
        return out.append(']').toString();
    }

    public void saveJob(String prompt, String aspect, String tier, int w, int h, int steps, int seed, String backend, String status, String note) {
        getPreferences().edit()
                .putString("job_prompt", prompt == null ? "" : prompt)
                .putString("job_aspect", aspect == null ? "1:1" : aspect)
                .putString("job_tier", tier == null ? "hd" : tier)
                .putInt("job_width", w)
                .putInt("job_height", h)
                .putInt("job_steps", steps)
                .putInt("job_seed", seed)
                .putString("job_backend", backend == null ? "htp" : backend)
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
                    .putString("job_note", "上次渲染因中断未完成，仅恢复提示词（当前设置不变）")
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
                + ",\"seed\":" + prefs.getInt("job_seed", 0)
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

    public static String stripGguf(String name) {
        if (name != null && name.toLowerCase(java.util.Locale.US).endsWith(".gguf")) {
            return name.substring(0, name.length() - ".gguf".length());
        }
        return name == null ? "" : name;
    }

    public File checkpointFile(String name) {
        if (name == null || name.trim().isEmpty()) {
            return null;
        }
        String clean = stripGguf(name.trim());
        if (clean.isEmpty() || clean.contains("/") || clean.contains("\\") || clean.contains("..")) {
            return null;
        }
        return new File(checkpoints(), clean + ".gguf");
    }

    public String customModel() {
        String name = getPreferences().getString("custom_model", "");
        if (name == null || name.isEmpty()) {
            return "";
        }
        File file = checkpointFile(name);
        if (file == null || !file.isFile()) {
            return "";
        }
        return name;
    }

    public void setCustomModel(String name) {
        if (name == null || name.trim().isEmpty()) {
            getPreferences().edit().putString("custom_model", "").apply();
            return;
        }
        String clean = stripGguf(name.trim());
        File file = checkpointFile(clean);
        if (file != null && file.isFile()) {
            getPreferences().edit().putString("custom_model", clean).apply();
        }
    }

    public File activeMoss() {
        String custom = customModel();
        if (!custom.isEmpty()) {
            File file = checkpointFile(custom);
            if (file != null && file.isFile()) {
                return file;
            }
        }
        return moss();
    }

    public String checkpointListJson() {
        StringBuilder out = new StringBuilder("[");
        File[] files = checkpoints().listFiles();
        if (files != null) {
            java.util.Arrays.sort(files);
            int count = 0;
            for (int i = 0; i < files.length; i++) {
                File f = files[i];
                if (!f.isFile() || !f.getName().toLowerCase(java.util.Locale.US).endsWith(".gguf")) {
                    continue;
                }
                String name = stripGguf(f.getName());
                ModelCheck.Verdict v = ModelCheck.check(f);
                long sizeMb = Math.max(1L, Math.round(f.length() / (1024.0 * 1024.0)));
                if (count > 0) {
                    out.append(',');
                }
                out.append("{\"name\":\"").append(escapeJson(name)).append("\"")
                        .append(",\"size_mb\":").append(sizeMb)
                        .append(",\"ok\":").append(v.ok ? "true" : "false")
                        .append(",\"w8a16\":").append(v.w8a16 ? "true" : "false")
                        .append(",\"quant\":\"").append(escapeJson(v.quantSummary)).append("\"")
                        .append(",\"reason\":\"").append(escapeJson(v.reason)).append("\"")
                        .append('}');
                count++;
            }
        }
        out.append(']');
        return out.toString();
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

    public File qnnVaeBinary() {
        return new File(context.getApplicationInfo().nativeLibraryDir, "libqnn_vae_dec.so");
    }

    public File qnnVaeContext() {
        String[] names = {"vae_dec_256_fp16_v79.bin", "vae_dec_512_fp16_v79.bin"};
        for (int i = 0; i < names.length; i++) {
            File local = new File(models(), names[i]);
            if (local.isFile() && local.length() > 0) {
                return local;
            }
        }
        File ext = externalModels();
        if (ext != null) {
            for (int i = 0; i < names.length; i++) {
                File local = new File(ext, names[i]);
                if (local.isFile() && local.length() > 0) {
                    return local;
                }
            }
        }
        return new File(models(), names[0]);
    }

    public boolean hasQnnVae() {
        File bin = qnnVaeBinary();
        File ctx = qnnVaeContext();
        return bin.isFile() && ctx.isFile() && ctx.length() > 0;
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
        if (target.isFile()) {
            makeBinaryRunnable();
            return;
        }
        throw new IllegalStateException("the runtime libat2isd.so is not installed");
    }

    public void download(String url, File target, String sha256, Progress progress) throws Exception {
        if (target.isFile() && target.length() > 0 && sha256 != null && sha256(target, sha256)) {
            progress.done(target.getName());
            return;
        }
        File extDir = externalModels();
        if (extDir != null) {
            File local = new File(extDir, target.getName());
            if (local.isFile() && local.length() > 0) {
                if (sha256 != null && !sha256(local, sha256)) {
                    throw new IllegalStateException("checksum mismatch for " + target.getName());
                }
                progress.running(target.getName(), 0, local.length());
                copyFile(local, target);
                progress.done(target.getName());
                return;
            }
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
