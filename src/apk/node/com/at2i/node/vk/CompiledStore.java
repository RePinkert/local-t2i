package com.at2i.node.vk;

import com.at2i.node.SystemTelemetry;

import android.content.ContentResolver;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.os.StatFs;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicBoolean;

public final class CompiledStore {

    public static final String DEFAULT_QUANT = "int4_wo_g128";
    public static final String TURBO_QUANT = "w4a8_g128";
    public static final String[] QUANT_IDS = new String[]{DEFAULT_QUANT, TURBO_QUANT};
    public static final int TEXT_LEN = 384;
    public static final int DIT_LAYERS = 42;
    public static final int TE_LAYERS = 32;
    public static final int[] DIT_CHUNK_COUNTS = new int[]{11, 11, 1, 11, 8};
    public static final int[] DIT_CHUNK_BASES = new int[]{0, 11, 22, 23, 34};
    public static final String W8_VARIANT_BASE = "base";
    private static final long DIT_W8_EXPECTED_BYTES = 4762550272L;
    private static final long DIT_W8_DISK_MARGIN_BYTES = 256L * 1024L * 1024L;

    public interface ProgressCb {
        void onProgress(String mode, String phase, int percent, String detail, long etaSec);
    }

    public static final class OfficialEntry {
        public final String id;
        public final String role;
        public final String label;
        public final String file;
        public final String url;
        public final long sizeBytes;
        public final String sha256;

        OfficialEntry(JSONObject o) {
            this.id = o.optString("id", "");
            this.role = o.optString("role", "");
            this.label = o.optString("label", this.fileNameFallback(o));
            this.file = o.optString("file", "");
            this.url = o.optString("url", "");
            this.sizeBytes = o.optLong("size_bytes", 0L);
            this.sha256 = o.optString("sha256", "").trim().toLowerCase(Locale.US);
        }

        private String fileNameFallback(JSONObject o) {
            return o.optString("file", o.optString("id", ""));
        }
    }

    private final Context context;
    private final File rootDir;
    private final File galleryDir;
    private final File templatesDir;
    private final File rawDir;
    private final File compiledDir;
    private final File stateFile;
    private final HashSet<String> activeDitW8Paths = new HashSet<String>();
    private final List<OfficialEntry> officialEntries = new ArrayList<OfficialEntry>();
    private JSONObject templatesIndex;
    private JSONObject state;

    public CompiledStore(Context context) {
        this.context = context.getApplicationContext();
        this.rootDir = new File(new File(this.context.getFilesDir(), "at2i"), "vk");
        this.galleryDir = new File(this.rootDir, "gallery");
        this.templatesDir = new File(this.rootDir, "templates");
        this.rawDir = new File(this.rootDir, "raw");
        this.compiledDir = new File(this.rootDir, "compiled");
        this.stateFile = new File(this.rootDir, "state.json");
        ensureDir(this.rootDir);
        ensureDir(this.galleryDir);
        ensureDir(this.templatesDir);
        ensureDir(this.rawDir);
        ensureDir(this.compiledDir);
        loadOfficialManifest();
        loadTemplatesIndex();
        loadState();
    }

    private static void ensureDir(File dir) {
        if (!dir.exists()) {
            dir.mkdirs();
        }
    }

    public static String safeName(String name) {
        if (name == null) {
            return "";
        }
        String trimmed = name.trim();
        if (trimmed.isEmpty() || trimmed.equals(".") || trimmed.equals("..")) {
            return "";
        }
        if (trimmed.contains("/") || trimmed.contains("\\") || trimmed.contains("..") || trimmed.indexOf('\0') >= 0) {
            return "";
        }
        return trimmed;
    }

    private static File childChecked(File dir, String name) throws IOException {
        String clean = safeName(name);
        if (clean.isEmpty()) {
            throw new IOException("非法文件名");
        }
        File target = new File(dir, clean);
        String base = dir.getCanonicalPath();
        String full = target.getCanonicalPath();
        if (!full.startsWith(base + File.separator)) {
            throw new IOException("路径越界");
        }
        return target;
    }

    public File rootDir() {
        return rootDir;
    }

    public File galleryDir() {
        return galleryDirFor(context);
    }

    public static File galleryDirFor(Context context) {
        File dir = new File(new File(new File(context.getApplicationContext().getFilesDir(), "at2i"), "vk"), "gallery");
        if (!dir.exists()) {
            dir.mkdirs();
        }
        return dir;
    }

    public static File galleryFileIn(File dir, String name) throws IOException {
        if (name == null || !name.endsWith(".png")) {
            throw new IOException("仅支持 PNG 图片");
        }
        return childChecked(dir, name);
    }

    public File galleryFile(String name) throws IOException {
        return galleryFileIn(galleryDir(), name);
    }

    public File rawDir() {
        ensureDir(rawDir);
        return rawDir;
    }

    public File compiledDir() {
        ensureDir(compiledDir);
        return compiledDir;
    }

    public File templatesDir() {
        ensureDir(templatesDir);
        return templatesDir;
    }

    public File tokenizerFile() {
        File local = new File(compiledDir, "tokenizer.json");
        if (local.isFile() && local.length() > 1024) {
            return local;
        }
        File shared = new File(new File(new File(context.getFilesDir(), "at2i"), "models"), "tokenizer.json");
        if (shared.isFile() && shared.length() > 1024) {
            return shared;
        }
        return local;
    }

    public File vaeDir() {
        File d = new File(compiledDir, "vae");
        ensureDir(d);
        return d;
    }

    public File vaeBnFile() {
        return new File(vaeDir(), "vae_bn.bin");
    }

    public File vaeTileFile() {
        return new File(vaeDir(), "flux2_vae_t256_fp16.pte");
    }

    public static String teQuantFor(String quant) {
        return DEFAULT_QUANT;
    }

    public File teDir(String quant) {
        File d = new File(new File(compiledDir, "te"), teQuantFor(quant));
        ensureDir(d);
        return d;
    }

    public File teEmbedFile(String quant) {
        return new File(teDir(quant), "qwen35_embed.bin");
    }

    public File teChunkFile(String quant, int idx) {
        return new File(teDir(quant), "qwen35_c" + idx + ".pte");
    }

    public File ditDir(String ckptId, String quant) {
        String cid = safeName(ckptId);
        if (cid.isEmpty()) {
            cid = "default";
        }
        File d = new File(new File(new File(compiledDir, "dit"), cid), normalizeQuant(quant));
        ensureDir(d);
        return d;
    }

    public File ditStemFile(String ckptId, String quant) {
        return new File(ditDir(ckptId, quant), "moss_stem.pte");
    }

    public File ditHeadFile(String ckptId, String quant) {
        return new File(ditDir(ckptId, quant), "moss_head.pte");
    }

    public File ditChunkFile(String ckptId, String quant, int idx) {
        return new File(ditDir(ckptId, quant), "moss_c" + idx + ".pte");
    }

    public File ditLoraDir(String ckptId, String quant) {
        String cid = safeName(ckptId);
        if (cid.isEmpty()) {
            cid = "default";
        }
        File d = new File(new File(new File(compiledDir, "dit"), cid), normalizeQuant(quant) + "_lora");
        ensureDir(d);
        return d;
    }

    public File ditLoraChunkFile(String ckptId, String quant, int idx) {
        return new File(ditLoraDir(ckptId, quant), "moss_c" + idx + ".pte");
    }

    public File ditLoraSigFile(String ckptId, String quant) {
        return new File(ditLoraDir(ckptId, quant), "lora_sig.txt");
    }

    public File ditW8File(String ckptId) {
        return ditW8File(ckptId, null);
    }

    public File ditW8File(String ckptId, String variant) {
        File d = ditW8Dir(ckptId);
        String v = (variant == null || variant.isEmpty()) ? W8_VARIANT_BASE : checkW8Variant(variant);
        if (W8_VARIANT_BASE.equals(v)) {
            return new File(d, "dit_w8_base.bin");
        }
        return new File(d, "dit_w8_" + v + ".bin");
    }

    public File ditW8SigFile(String ckptId) {
        return ditW8SigFile(ckptId, null);
    }

    public File ditW8SigFile(String ckptId, String variant) {
        File d = ditW8Dir(ckptId);
        String v = (variant == null || variant.isEmpty()) ? W8_VARIANT_BASE : checkW8Variant(variant);
        if (W8_VARIANT_BASE.equals(v)) {
            return new File(d, "dit_w8_base.sig");
        }
        return new File(d, "dit_w8_" + v + ".sig");
    }

    private File ditW8Dir(String ckptId) {
        String cid = ckptId == null ? "default" : ckptId.trim();
        if (cid.isEmpty()) {
            cid = "default";
        }
        File d = new File(new File(compiledDir, "dit"), cid);
        ensureDir(d);
        return d;
    }

    private static String checkW8Variant(String variant) {
        if (variant == null || !variant.matches("[A-Za-z0-9_]+")) {
            throw new IllegalArgumentException("非法 W8 缓存变体名：" + variant);
        }
        return variant;
    }

    public String ditW8VariantFor(List<LoraItem> loras) {
        if (loras == null || loras.isEmpty()) {
            return W8_VARIANT_BASE;
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < loras.size(); i++) {
            LoraItem li = loras.get(i);
            sb.append('|').append(li.name).append(':').append(li.file.length())
                    .append(':').append(li.file.lastModified()).append(':')
                    .append(String.format(Locale.US, "%.3f", li.strength));
        }
        return shortHash(sb.toString());
    }

    private static String shortHash(String text) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(text.getBytes(StandardCharsets.UTF_8));
            StringBuilder hex = new StringBuilder();
            for (int i = 0; i < 8 && i < digest.length; i++) {
                int v = digest[i] & 0xFF;
                if (v < 16) {
                    hex.append('0');
                }
                hex.append(Integer.toHexString(v));
            }
            return hex.toString();
        } catch (Exception e) {
            return String.format(Locale.US, "%016x", Long.valueOf(((long) text.hashCode()) & 0xFFFFFFFFL));
        }
    }

    public synchronized void markDitW8InUse(String path, boolean inUse) {
        if (path == null || path.isEmpty()) {
            return;
        }
        if (inUse) {
            activeDitW8Paths.add(path);
        } else {
            activeDitW8Paths.remove(path);
        }
    }

    private synchronized boolean isDitW8PathActive(File file) {
        return activeDitW8Paths.contains(file.getAbsolutePath());
    }

    private String legacySigVariant(String sig) {
        if (sig == null) {
            return "";
        }
        String[] parts = sig.trim().split("\\|");
        if (parts.length < 4 || !"AT2W8V02".equals(parts[0])) {
            return "";
        }
        if (parts.length == 4 && W8_VARIANT_BASE.equals(parts[3])) {
            return W8_VARIANT_BASE;
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 3; i < parts.length; i++) {
            sb.append('|').append(parts[i]);
        }
        return sb.length() == 0 ? "" : shortHash(sb.toString());
    }

    private void migrateLegacyW8Locked(String cid) {
        File d = new File(new File(compiledDir, "dit"), cid);
        File legacyBin = new File(d, "dit_w8.bin");
        File legacySig = new File(d, "dit_w8.sig");
        File legacyPart = new File(d, "dit_w8.bin.part");
        if (legacyPart.isFile()) {
            legacyPart.delete();
        }
        if (!legacyBin.isFile() && !legacySig.isFile()) {
            return;
        }
        String targetVariant = "";
        if (legacySig.isFile()) {
            try {
                targetVariant = legacySigVariant(readUtf8(legacySig));
            } catch (Exception ignored) {
                targetVariant = "";
            }
        }
        boolean valid = !targetVariant.isEmpty() && legacyBin.isFile()
                && legacyBin.length() > 1024L * 1024L * 1024L;
        if (valid) {
            File dstBin = new File(d, "dit_w8_" + targetVariant + ".bin");
            File dstSig = new File(d, "dit_w8_" + targetVariant + ".sig");
            boolean dstUsable = dstBin.isFile() && dstBin.length() > 1024L * 1024L * 1024L;
            if (!dstUsable) {
                if (dstBin.exists()) {
                    dstBin.delete();
                }
                if (dstSig.exists()) {
                    dstSig.delete();
                }
                if (legacyBin.renameTo(dstBin)) {
                    if (legacySig.isFile()) {
                        legacySig.renameTo(dstSig);
                    }
                    return;
                }
            }
        }
        if (legacyBin.exists()) {
            legacyBin.delete();
        }
        if (legacySig.exists()) {
            legacySig.delete();
        }
    }

    private String normalizeW8DirId(String ckptId) {
        String cid = ckptId == null ? "default" : ckptId.trim();
        if (cid.isEmpty() || safeName(cid).isEmpty()) {
            cid = "default";
        }
        return cid;
    }

    public synchronized int cleanupDitW8Variants(String ckptId, String keepVariantA, String keepVariantB) {
        String cid = normalizeW8DirId(ckptId);
        migrateLegacyW8Locked(cid);
        File d = new File(new File(compiledDir, "dit"), cid);
        File[] files = d.listFiles();
        if (files == null) {
            return 0;
        }
        int removed = 0;
        for (int i = 0; i < files.length; i++) {
            File f = files[i];
            if (!f.isFile()) {
                continue;
            }
            String n = f.getName();
            if ("dit_w8.bin".equals(n) || "dit_w8.sig".equals(n) || "dit_w8.bin.part".equals(n)) {
                if (!isDitW8PathActive(f) && f.delete()) {
                    removed++;
                }
                continue;
            }
            String variant = null;
            if (n.startsWith("dit_w8_")) {
                if (n.endsWith(".bin")) {
                    variant = n.substring(7, n.length() - 4);
                } else if (n.endsWith(".sig")) {
                    variant = n.substring(7, n.length() - 4);
                } else if (n.endsWith(".bin.part")) {
                    variant = n.substring(7, n.length() - 9);
                }
            }
            if (variant == null || variant.isEmpty()) {
                continue;
            }
            if (variant.equals(keepVariantA) || variant.equals(keepVariantB)) {
                continue;
            }
            if (isDitW8PathActive(f)) {
                continue;
            }
            try {
                if (f.delete()) {
                    removed++;
                }
            } catch (Exception ignored) {
            }
        }
        return removed;
    }

    public synchronized File rawDitFile(String ckptId) {
        JSONObject srcObj = state != null ? state.optJSONObject("sources") : null;
        JSONArray arr = srcObj != null ? srcObj.optJSONArray("checkpoints") : null;
        if (arr != null) {
            for (int i = 0; i < arr.length(); i++) {
                JSONObject c = arr.optJSONObject(i);
                if (c != null && ckptId != null && ckptId.equals(c.optString("id"))) {
                    String rf = safeName(c.optString("raw_file", ""));
                    if (!rf.isEmpty()) {
                        File f = new File(rawDir, rf);
                        if (f.isFile() && f.length() > 100L * 1024L * 1024L) {
                            return f;
                        }
                    }
                }
            }
        }
        return null;
    }

    public static final class LoraItem {
        public final File file;
        public final String name;
        public final float strength;

        public LoraItem(File file, String name, float strength) {
            this.file = file;
            this.name = name;
            this.strength = strength;
        }
    }

    public static String normalizeQuant(String quant) {
        if (TURBO_QUANT.equals(quant)) {
            return TURBO_QUANT;
        }
        return DEFAULT_QUANT;
    }

    public static String normalizeTier(String tier) {
        if ("768".equals(tier)) {
            return "768";
        }
        if ("1024".equals(tier)) {
            return "1024";
        }
        if ("fhd".equals(tier)) {
            return "fhd";
        }
        if ("2k".equals(tier)) {
            return "2k";
        }
        return "512";
    }

    public int tierSeqCap(String tier) {
        String t = normalizeTier(tier);
        if (templatesIndex != null) {
            JSONArray arr = templatesIndex.optJSONArray("tiers");
            if (arr != null) {
                for (int i = 0; i < arr.length(); i++) {
                    JSONObject item = arr.optJSONObject(i);
                    if (item != null && t.equals(item.optString("id"))) {
                        int sc = item.optInt("s_cap", 0);
                        if (sc > 0) {
                            return sc;
                        }
                    }
                }
            }
        }
        if ("768".equals(t)) {
            return 2304 + TEXT_LEN;
        }
        if ("1024".equals(t)) {
            return 4096 + TEXT_LEN;
        }
        if ("fhd".equals(t)) {
            return 8192 + TEXT_LEN;
        }
        if ("2k".equals(t)) {
            return 12288 + TEXT_LEN;
        }
        return 1024 + TEXT_LEN;
    }

    public int tierHwCap(String tier) {
        String t = normalizeTier(tier);
        if ("768".equals(t)) {
            return 2304;
        }
        if ("1024".equals(t)) {
            return 4096;
        }
        if ("fhd".equals(t)) {
            return 8192;
        }
        if ("2k".equals(t)) {
            return 12288;
        }
        return 1024;
    }

    public List<OfficialEntry> officialEntries() {
        return officialEntries;
    }

    public synchronized JSONObject officialEntriesJson() {
        JSONObject out = new JSONObject();
        try {
            JSONArray arr = new JSONArray();
            for (OfficialEntry e : officialEntries) {
                JSONObject o = new JSONObject();
                o.put("id", e.id);
                o.put("role", e.role);
                o.put("label", e.label);
                o.put("file", e.file);
                o.put("size_bytes", e.sizeBytes);
                o.put("sha256", e.sha256);
                o.put("ready", isRoleReady(e.role, currentQuant()));
                o.put("bound", isRoleBound(e.role));
                arr.put(o);
            }
            out.put("entries", arr);
        } catch (Exception ignored) {
        }
        return out;
    }

    private void loadOfficialManifest() {
        officialEntries.clear();
        try {
            String raw = readAssetText("vk_official_manifest.json");
            JSONObject obj = new JSONObject(raw);
            JSONArray arr = obj.optJSONArray("entries");
            if (arr != null) {
                for (int i = 0; i < arr.length(); i++) {
                    JSONObject item = arr.optJSONObject(i);
                    if (item != null) {
                        officialEntries.add(new OfficialEntry(item));
                    }
                }
            }
        } catch (Exception ignored) {
        }
    }

    private void loadTemplatesIndex() {
        try {
            String raw = readAssetText("templates/templates_index.json");
            templatesIndex = new JSONObject(raw);
        } catch (Exception e) {
            templatesIndex = new JSONObject();
        }
    }

    private synchronized void loadState() {
        try {
            boolean parsed = true;
            if (stateFile.isFile()) {
                try {
                    state = new JSONObject(readUtf8(stateFile));
                } catch (Exception e) {
                    parsed = false;
                    state = new JSONObject();
                }
            } else {
                state = new JSONObject();
            }
            if (!parsed) {
                File bad = new File(rootDir, "state.json.bad");
                if (bad.exists()) {
                    bad.delete();
                }
                stateFile.renameTo(bad);
            }
            boolean changed = !parsed;
            if (!state.has("aspect")) { state.put("aspect", "1:1"); changed = true; }
            if (!state.has("tier")) { state.put("tier", "512"); changed = true; }
            if (!state.has("steps")) { state.put("steps", 25); changed = true; }
            if (!state.has("accel")) { state.put("accel", "full"); changed = true; }
            if (!state.has("quant")) { state.put("quant", DEFAULT_QUANT); changed = true; }
            if (!state.has("quant_explicit")) { state.put("quant_explicit", false); changed = true; }
            if (!state.optBoolean("quant_explicit", false)) {
                String rec = recommendedQuant();
                if (!rec.equals(normalizeQuant(state.optString("quant", DEFAULT_QUANT)))) {
                    state.put("quant", rec);
                    changed = true;
                }
            }
            if (!state.has("seed")) { state.put("seed", -1L); changed = true; }
            if (!state.has("lan_enabled")) { state.put("lan_enabled", false); changed = true; }
            if (state.has("delete_raw_after_compile")) { state.remove("delete_raw_after_compile"); changed = true; }
            if (!state.has("active_checkpoint")) { state.put("active_checkpoint", ""); changed = true; }
            if (!state.has("sources")) { state.put("sources", new JSONObject()); changed = true; }
            JSONObject srcs = state.getJSONObject("sources");
            if (!srcs.has("checkpoints")) { srcs.put("checkpoints", new JSONArray()); changed = true; }
            if (!srcs.has("te")) { srcs.put("te", new JSONObject()); changed = true; }
            if (!srcs.has("vae")) { srcs.put("vae", new JSONObject()); changed = true; }
            if (!srcs.has("tokenizer")) { srcs.put("tokenizer", new JSONObject()); changed = true; }
            JSONArray ckpts = srcs.getJSONArray("checkpoints");
            for (int i = 0; i < ckpts.length(); i++) {
                JSONObject c = ckpts.optJSONObject(i);
                if (c == null) {
                    continue;
                }
                if (!c.has("compiled_tiers")) {
                    JSONObject tiers = new JSONObject();
                    String cq = c.optString("compiled_quant", "");
                    String ct = c.optString("compiled_tier", "");
                    if (!cq.isEmpty() && !ct.isEmpty()) {
                        tiers.put(normalizeQuant(cq), normalizeTier(ct));
                    }
                    c.put("compiled_tiers", tiers);
                    changed = true;
                }
            }
            if (state.optInt("text_len_ver", 128) < TEXT_LEN) {
                deleteRecursive(new File(compiledDir, "te"));
                deleteRecursive(new File(compiledDir, "dit"));
                JSONObject teObj = srcs.optJSONObject("te");
                if (teObj != null) {
                    teObj.put("compiled_quant", "");
                }
                for (int i = 0; i < ckpts.length(); i++) {
                    JSONObject c = ckpts.optJSONObject(i);
                    if (c != null) {
                        c.put("compiled_tiers", new JSONObject());
                        c.put("compiled_quant", "");
                        c.put("compiled_tier", "");
                    }
                }
                state.put("text_len_ver", TEXT_LEN);
                changed = true;
            }
            if (state.optInt("te_fix_ver", 0) < 2) {
                deleteRecursive(new File(compiledDir, "te"));
                deleteRecursive(templatesDir);
                ensureDir(templatesDir);
                JSONObject teObj = srcs.optJSONObject("te");
                if (teObj != null) {
                    teObj.put("compiled_quant", "");
                }
                state.put("te_fix_ver", 2);
                changed = true;
            }
            if (state.optInt("stem_fix_level", 0) < 1) {
                File ditRoot = new File(compiledDir, "dit");
                File[] cids = ditRoot.listFiles();
                if (cids != null) {
                    for (int i = 0; i < cids.length; i++) {
                        File f = new File(new File(cids[i], TURBO_QUANT), "moss_stem.pte");
                        if (f.isFile()) {
                            f.delete();
                        }
                    }
                }
                state.put("stem_fix_level", 1);
                changed = true;
            }
            if (state.optInt("dit_tpl_ver", 0) < 330) {
                File ditRoot = new File(compiledDir, "dit");
                File[] cids = ditRoot.listFiles();
                if (cids != null) {
                    for (int i = 0; i < cids.length; i++) {
                        for (int k = 0; k < QUANT_IDS.length; k++) {
                            deleteRecursive(new File(cids[i], QUANT_IDS[k] + "_lora"));
                        }
                    }
                }
                JSONArray ditCkpts = getCheckpointsLocked();
                for (int i = 0; i < ditCkpts.length(); i++) {
                    JSONObject c = ditCkpts.optJSONObject(i);
                    if (c == null) {
                        continue;
                    }
                    String cid = safeName(c.optString("id", ""));
                    JSONObject tiers = c.optJSONObject("compiled_tiers");
                    for (int k = 0; k < QUANT_IDS.length; k++) {
                        String q = QUANT_IDS[k];
                        String t = tiers != null ? tiers.optString(q, "") : "";
                        if (t.isEmpty() && q.equals(normalizeQuant(c.optString("compiled_quant", "")))) {
                            t = c.optString("compiled_tier", "");
                        }
                        if ("fhd".equals(t) || "2k".equals(t)) {
                            if (!cid.isEmpty()) {
                                File qDir = new File(new File(ditRoot, cid), q);
                                for (int j = 0; j < 5; j++) {
                                    File cf = new File(qDir, "moss_c" + j + ".pte");
                                    if (cf.isFile()) {
                                        cf.delete();
                                    }
                                }
                            }
                            if (tiers != null) {
                                tiers.remove(q);
                            }
                            if (q.equals(normalizeQuant(c.optString("compiled_quant", "")))) {
                                c.put("compiled_quant", "");
                                c.put("compiled_tier", "");
                            }
                        }
                    }
                }
                state.put("dit_tpl_ver", 330);
                changed = true;
            }
            if (changed) {
                saveStateLocked();
            }
        } catch (Exception ignored) {
        }
    }

    private void saveStateLocked() {
        File tmp = new File(rootDir, "state.json.tmp");
        try {
            FileOutputStream fos = new FileOutputStream(tmp);
            try {
                fos.write(state.toString().getBytes(StandardCharsets.UTF_8));
                fos.getFD().sync();
            } finally {
                fos.close();
            }
            if (!tmp.renameTo(stateFile)) {
                if (stateFile.exists() && !stateFile.delete()) {
                    tmp.delete();
                    return;
                }
                if (!tmp.renameTo(stateFile)) {
                    tmp.delete();
                }
            }
        } catch (Exception ignored) {
        }
    }

    public synchronized JSONObject settingsSnapshot() {
        try {
            JSONObject out = new JSONObject();
            out.put("aspect", state.optString("aspect", "1:1"));
            out.put("tier", normalizeTier(state.optString("tier", "512")));
            out.put("steps", state.optInt("steps", 25));
            out.put("accel", state.optString("accel", "full"));
            out.put("quant", normalizeQuant(state.optString("quant", DEFAULT_QUANT)));
            out.put("quant_explicit", state.optBoolean("quant_explicit", false));
            out.put("recommended_quant", recommendedQuant());
            out.put("seed", state.optLong("seed", -1L));
            out.put("lan_enabled", state.optBoolean("lan_enabled", false));
            out.put("active_checkpoint", state.optString("active_checkpoint", ""));
            out.put("soc_hint", SystemTelemetry.recommendedQuantLabel());
            out.put("is_dimensity", SystemTelemetry.isDimensity9400Class());
            out.put("last_job", state.optJSONObject("last_job"));
            out.put("pending_import", state.optJSONObject("pending_import"));
            out.put("checkpoints", checkpointsSummaryLocked());
            out.put("ready", isPipelineReadyLocked(currentQuant()));
            return out;
        } catch (Exception e) {
            return new JSONObject();
        }
    }

    public synchronized String currentQuant() {
        return normalizeQuant(state.optString("quant", DEFAULT_QUANT));
    }

    public synchronized void adoptQuant(String quant) {
        try {
            String q = normalizeQuant(quant);
            if (!q.equals(currentQuant())) {
                state.put("quant", q);
                saveStateLocked();
            }
        } catch (Exception ignored) {
        }
    }

    public String recommendedQuant() {
        return SystemTelemetry.isDimensity9400Class() ? TURBO_QUANT : DEFAULT_QUANT;
    }

    public synchronized String currentTier() {
        return normalizeTier(state.optString("tier", "512"));
    }

    public synchronized String activeCheckpointId() {
        String id = state.optString("active_checkpoint", "");
        JSONArray ckpts = getCheckpointsLocked();
        for (int i = 0; i < ckpts.length(); i++) {
            JSONObject c = ckpts.optJSONObject(i);
            if (c != null && id.equals(c.optString("id"))) {
                return id;
            }
        }
        if (ckpts.length() > 0) {
            JSONObject first = ckpts.optJSONObject(0);
            if (first != null) {
                return first.optString("id", "");
            }
        }
        return "";
    }

    public synchronized boolean lanEnabled() {
        return state.optBoolean("lan_enabled", false);
    }

    public synchronized JSONObject updateSettings(JSONObject patch) {
        try {
            if (patch.has("aspect")) {
                String a = patch.optString("aspect", "1:1");
                List<String> valid = Arrays.asList("1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3");
                if (valid.contains(a)) {
                    state.put("aspect", a);
                }
            }
            if (patch.has("tier")) {
                state.put("tier", normalizeTier(patch.optString("tier", "512")));
            }
            if (patch.has("steps")) {
                int s = patch.optInt("steps", 25);
                if (s >= 1 && s <= 50) {
                    state.put("steps", s);
                }
            }
            if (patch.has("accel")) {
                String ac = patch.optString("accel", "full");
                if ("guided".equals(ac) || "full".equals(ac) || "turbo".equals(ac) || "hybrid".equals(ac)) {
                    state.put("accel", ac);
                }
            }
            if (patch.has("quant")) {
                state.put("quant", normalizeQuant(patch.optString("quant", DEFAULT_QUANT)));
                state.put("quant_explicit", true);
            }
            if (patch.optBoolean("auto_quant", false)) {
                state.put("quant_explicit", false);
                state.put("quant", recommendedQuant());
            }
            if (patch.has("seed")) {
                state.put("seed", patch.optLong("seed", -1L));
            }
            if (patch.has("lan_enabled")) {
                state.put("lan_enabled", patch.optBoolean("lan_enabled", false));
            }
            if (patch.has("active_checkpoint")) {
                String cid = patch.optString("active_checkpoint", "");
                if (findCheckpointLocked(cid) != null || cid.isEmpty()) {
                    state.put("active_checkpoint", cid);
                }
            }
            saveStateLocked();
        } catch (Exception ignored) {
        }
        return settingsSnapshot();
    }

    public synchronized void recordLastJob(String status, String prompt, String tier, String aspect, int steps, String error) {
        try {
            JSONObject job = new JSONObject();
            job.put("status", status);
            job.put("prompt", prompt == null ? "" : prompt);
            job.put("tier", normalizeTier(tier));
            job.put("aspect", aspect == null ? "1:1" : aspect);
            job.put("steps", steps);
            job.put("error", error == null ? "" : error);
            job.put("ts", System.currentTimeMillis());
            state.put("last_job", job);
            saveStateLocked();
        } catch (Exception ignored) {
        }
    }

    public synchronized void dismissLastJob() {
        JSONObject job = state.optJSONObject("last_job");
        if (job == null) {
            return;
        }
        String status = job.optString("status", "");
        if ("interrupted".equals(status) || "oom_guard".equals(status)) {
            try {
                job.put("status", "dismissed");
                state.put("last_job", job);
                saveStateLocked();
            } catch (Exception ignored) {
            }
        }
    }

    public synchronized void markRunningJobInterrupted() {
        JSONObject job = state.optJSONObject("last_job");
        if (job != null && "running".equals(job.optString("status"))) {
            try {
                job.put("status", "interrupted");
                job.put("error", "上次生图被系统中断（可能因内存紧张或切出后台）");
                state.put("last_job", job);
                saveStateLocked();
            } catch (Exception ignored) {
            }
        }
    }

    private JSONArray getCheckpointsLocked() {
        JSONObject srcs = state.optJSONObject("sources");
        if (srcs == null) {
            return new JSONArray();
        }
        JSONArray arr = srcs.optJSONArray("checkpoints");
        return arr != null ? arr : new JSONArray();
    }

    private JSONObject findCheckpointLocked(String id) {
        if (id == null || id.isEmpty()) {
            return null;
        }
        JSONArray arr = getCheckpointsLocked();
        for (int i = 0; i < arr.length(); i++) {
            JSONObject c = arr.optJSONObject(i);
            if (c != null && id.equals(c.optString("id"))) {
                return c;
            }
        }
        return null;
    }

    private JSONArray checkpointsSummaryLocked() {
        JSONArray out = new JSONArray();
        String quant = currentQuant();
        JSONArray arr = getCheckpointsLocked();
        for (int i = 0; i < arr.length(); i++) {
            JSONObject c = arr.optJSONObject(i);
            if (c == null) {
                continue;
            }
            try {
                JSONObject s = new JSONObject();
                String id = c.optString("id");
                s.put("id", id);
                s.put("label", c.optString("label", id));
                s.put("display_name", c.optString("display_name", ""));
                s.put("quant_format", c.optString("quant_format", ""));
                s.put("qkv_layout", c.optString("qkv_layout", ""));
                s.put("convrot", c.optBoolean("convrot", false));
                s.put("is_aio", c.optBoolean("is_aio", false));
                s.put("size_bytes", c.optLong("size_bytes", 0L));
                s.put("compiled_quant", c.optString("compiled_quant", ""));
                s.put("compiled_tier", ditTierLocked(c, quant));
                s.put("compiled_quants", ditCompiledQuantsLocked(c));
                s.put("compiled_ok", isDitCompiledLocked(c, quant));
                s.put("has_source", hasSourceLocked(c));
                s.put("compiled_error", c.optString("compiled_error", ""));
                out.put(s);
            } catch (Exception ignored) {
            }
        }
        return out;
    }

    private boolean hasSourceLocked(JSONObject src) {
        if (src == null) {
            return false;
        }
        if (!src.optString("uri", "").isEmpty()) {
            return true;
        }
        String rf = src.optString("raw_file", "");
        if (!rf.isEmpty()) {
            File f = new File(rawDir, rf);
            return f.isFile() && f.length() > 0;
        }
        return false;
    }

    private boolean isRoleBound(String role) {
        return isRoleBound(role, currentQuant());
    }

    private boolean isRoleBound(String role, String quant) {
        JSONObject srcs = state.optJSONObject("sources");
        if (srcs == null) {
            return false;
        }
        String q = normalizeQuant(quant);
        if ("tokenizer".equals(role)) {
            return isTokenizerReadyLocked();
        }
        if ("flux2_vae".equals(role)) {
            return hasSourceLocked(srcs.optJSONObject("vae")) || isVaeCompiledLocked();
        }
        if ("qwen35_te".equals(role)) {
            return hasSourceLocked(srcs.optJSONObject("te")) || isTeCompiledLocked(q);
        }
        if ("moss_dit".equals(role)) {
            JSONArray ckpts = getCheckpointsLocked();
            for (int i = 0; i < ckpts.length(); i++) {
                JSONObject c = ckpts.optJSONObject(i);
                if (hasSourceLocked(c) || isDitCompiledLocked(c, q)) {
                    return true;
                }
            }
        }
        return false;
    }

    private boolean isRoleReady(String role, String quant) {
        if ("tokenizer".equals(role)) {
            return isTokenizerReadyLocked();
        }
        if ("flux2_vae".equals(role)) {
            return isVaeCompiledLocked();
        }
        if ("qwen35_te".equals(role)) {
            return isTeCompiledLocked(quant);
        }
        if ("moss_dit".equals(role)) {
            String cid = activeCheckpointId();
            return !cid.isEmpty() && isDitCompiledLocked(findCheckpointLocked(cid), quant);
        }
        return false;
    }

    private boolean isVaeCompiledLocked() {
        return vaeBnFile().isFile() && vaeBnFile().length() >= 1024
                && vaeTileFile().isFile() && vaeTileFile().length() > 1024;
    }

    private boolean isTokenizerReadyLocked() {
        return tokenizerFile().isFile() && tokenizerFile().length() > 1024;
    }

    private boolean isTeCompiledLocked(String quant) {
        File emb = teEmbedFile(quant);
        if (!emb.isFile() || emb.length() <= 1024) {
            return false;
        }
        for (int i = 0; i < 8; i++) {
            File c = teChunkFile(quant, i);
            if (!c.isFile() || c.length() <= 1024) {
                return false;
            }
        }
        return true;
    }

    private boolean isDitCompiledLocked(JSONObject ckpt, String quant) {
        if (ckpt == null) {
            return false;
        }
        String cid = ckpt.optString("id", "");
        if (cid.isEmpty()) {
            return false;
        }
        if (!ditStemFile(cid, quant).isFile() || ditStemFile(cid, quant).length() <= 1024) {
            return false;
        }
        if (!ditHeadFile(cid, quant).isFile() || ditHeadFile(cid, quant).length() <= 1024) {
            return false;
        }
        if (NativeFastDit.isAvailable() && rawDitFile(cid) != null && !fastDitDisabledForMode()) {
            return true;
        }
        for (int i = 0; i < 5; i++) {
            File c = ditChunkFile(cid, quant, i);
            if (!c.isFile() || c.length() <= 1024) {
                return false;
            }
        }
        return true;
    }

    public boolean fastDitDisabledForMode() {
        try {
            return "vulkan_only".equals(context.getSharedPreferences("at2i", Context.MODE_PRIVATE).getString("engine_mode", "auto"));
        } catch (Exception ignored) {
            return false;
        }
    }

    private boolean isPipelineReadyLocked(String quant) {
        if (!isTokenizerReadyLocked()) {
            return false;
        }
        if (!isVaeCompiledLocked()) {
            return false;
        }
        if (!isTeCompiledLocked(quant)) {
            return false;
        }
        String cid = activeCheckpointId();
        return !cid.isEmpty() && isDitCompiledLocked(findCheckpointLocked(cid), quant);
    }

    public synchronized boolean isReady() {
        return isPipelineReadyLocked(currentQuant());
    }

    public synchronized boolean isReadyFor(String quant, String ckptId) {
        String q = normalizeQuant(quant);
        if (!isTokenizerReadyLocked() || !isVaeCompiledLocked() || !isTeCompiledLocked(q)) {
            return false;
        }
        String cid = (ckptId == null || ckptId.isEmpty()) ? activeCheckpointId() : ckptId;
        if (cid.isEmpty()) {
            return false;
        }
        return isDitCompiledLocked(findCheckpointLocked(cid), q);
    }

    public synchronized boolean isTokenizerReady() {
        return isTokenizerReadyLocked();
    }

    public synchronized boolean isVaeReady() {
        return isVaeCompiledLocked();
    }

    public synchronized boolean isTeReady(String quant) {
        return isTeCompiledLocked(normalizeQuant(quant));
    }

    public synchronized boolean isDitReady(String ckptId, String quant) {
        return isDitCompiledLocked(findCheckpointLocked(ckptId), normalizeQuant(quant));
    }

    private String ditTierLocked(JSONObject ckpt, String quant) {
        if (ckpt == null) {
            return "";
        }
        String q = normalizeQuant(quant);
        JSONObject tiers = ckpt.optJSONObject("compiled_tiers");
        String t = tiers != null ? tiers.optString(q, "") : "";
        if (t.isEmpty() && q.equals(normalizeQuant(ckpt.optString("compiled_quant", "")))) {
            t = ckpt.optString("compiled_tier", "");
        }
        return t.isEmpty() ? "" : normalizeTier(t);
    }

    private JSONArray ditCompiledQuantsLocked(JSONObject ckpt) {
        JSONArray out = new JSONArray();
        for (int i = 0; i < QUANT_IDS.length; i++) {
            if (isDitCompiledLocked(ckpt, QUANT_IDS[i])) {
                out.put(QUANT_IDS[i]);
            }
        }
        return out;
    }

    private JSONArray teCompiledQuantsLocked() {
        JSONArray out = new JSONArray();
        for (int i = 0; i < QUANT_IDS.length; i++) {
            if (isTeCompiledLocked(QUANT_IDS[i])) {
                out.put(QUANT_IDS[i]);
            }
        }
        return out;
    }

    private JSONArray missingRolesLocked(String quant) {
        JSONArray out = new JSONArray();
        String q = normalizeQuant(quant);
        if (!isTokenizerReadyLocked()) {
            out.put("分词器 (tokenizer.json)");
        }
        if (!isVaeCompiledLocked()) {
            out.put("Flux.2 VAE 解码器");
        }
        if (!isTeCompiledLocked(q)) {
            out.put("Qwen3.5-9B 文本编码器");
        }
        String cid = activeCheckpointId();
        if (cid.isEmpty() || !isDitCompiledLocked(findCheckpointLocked(cid), q)) {
            out.put("MOSS-Image 底座模型");
        }
        return out;
    }

    private JSONArray downloadRolesLocked(String quant) {
        JSONArray out = new JSONArray();
        String q = normalizeQuant(quant);
        JSONObject srcs = state.optJSONObject("sources");
        if (srcs == null) {
            srcs = new JSONObject();
        }
        if (!isTokenizerReadyLocked()) {
            out.put("分词器 (tokenizer.json)");
        }
        if (!isVaeCompiledLocked() && !hasSourceLocked(srcs.optJSONObject("vae"))) {
            out.put("Flux.2 VAE 解码器");
        }
        if (!isTeCompiledLocked(q) && !hasSourceLocked(srcs.optJSONObject("te"))) {
            out.put("Qwen3.5-9B 文本编码器");
        }
        String cid = activeCheckpointId();
        JSONObject ckpt = findCheckpointLocked(cid);
        if (cid.isEmpty() || (!isDitCompiledLocked(ckpt, q) && !hasSourceLocked(ckpt))) {
            out.put("MOSS-Image 底座模型");
        }
        return out;
    }

    private void requireReadyLocked(String quant) throws IOException {
        String q = normalizeQuant(quant);
        if (isPipelineReadyLocked(q)) {
            return;
        }
        JSONArray missing = missingRolesLocked(q);
        JSONArray download = downloadRolesLocked(q);
        StringBuilder sb = new StringBuilder();
        sb.append("内核 ").append(q).append(" 尚未就绪：");
        for (int i = 0; i < missing.length(); i++) {
            if (i > 0) {
                sb.append("、");
            }
            sb.append(missing.optString(i));
        }
        if (download.length() > 0) {
            sb.append("。缺少源权重，请先点「一键下载缺失项」或重新导入对应模型");
        } else {
            sb.append("。请重新导入对应模型后再预编译");
        }
        throw new IOException(sb.toString());
    }

    private void requireSourcesLocked(String quant) throws IOException {
        String q = normalizeQuant(quant);
        JSONArray download = downloadRolesLocked(q);
        if (download.length() == 0) {
            return;
        }
        StringBuilder sb = new StringBuilder();
        sb.append("内核 ").append(q).append(" 缺少源权重，无法预编译：");
        for (int i = 0; i < download.length(); i++) {
            if (i > 0) {
                sb.append("、");
            }
            sb.append(download.optString(i));
        }
        sb.append("。请先点「一键下载缺失项」或重新导入对应模型");
        throw new IOException(sb.toString());
    }

    public synchronized boolean needsCompile() {
        String quant = currentQuant();
        JSONObject srcs = state.optJSONObject("sources");
        if (srcs == null) {
            return false;
        }
        if (!isVaeCompiledLocked() && hasSourceLocked(srcs.optJSONObject("vae"))) {
            return true;
        }
        if (!isTeCompiledLocked(quant) && hasSourceLocked(srcs.optJSONObject("te"))) {
            return true;
        }
        String cid = activeCheckpointId();
        JSONObject ckpt = findCheckpointLocked(cid);
        return !cid.isEmpty() && !isDitCompiledLocked(ckpt, quant) && hasSourceLocked(ckpt);
    }

    public synchronized boolean needsDownload() {
        return downloadRolesLocked(currentQuant()).length() > 0;
    }

    public synchronized JSONObject modelsStatusJson() {
        try {
            String quant = currentQuant();
            String tier = currentTier();
            JSONObject srcs = state.optJSONObject("sources");
            JSONObject out = new JSONObject();
            out.put("ready", isPipelineReadyLocked(quant));
            out.put("needs_compile", needsCompile());
            out.put("quant", quant);
            out.put("tier", tier);
            out.put("active_checkpoint", activeCheckpointId());
            out.put("free_bytes", freeBytes());
            out.put("raw_cache_bytes", dirBytes(rawDir));
            out.put("compiled_bytes", dirBytes(compiledDir));
            out.put("checkpoints", checkpointsSummaryLocked());

            JSONArray components = new JSONArray();
            components.put(componentStatus("tokenizer", "分词器 (tokenizer.json)",
                    srcs != null ? srcs.optJSONObject("tokenizer") : null,
                    isTokenizerReadyLocked(), false, "", new JSONArray()));
            JSONObject vaeSrc = srcs != null ? srcs.optJSONObject("vae") : null;
            components.put(componentStatus("flux2_vae", "Flux.2 VAE 解码器",
                    vaeSrc, isVaeCompiledLocked(), hasSourceLocked(vaeSrc),
                    vaeSrc != null ? vaeSrc.optString("compiled_error", "") : "", new JSONArray()));
            JSONObject teSrc = srcs != null ? srcs.optJSONObject("te") : null;
            components.put(componentStatus("qwen35_te", "Qwen3.5-9B 文本编码器",
                    teSrc, isTeCompiledLocked(quant), hasSourceLocked(teSrc),
                    teSrc != null ? teSrc.optString("compiled_error", "") : "", teCompiledQuantsLocked()));
            String cid = activeCheckpointId();
            JSONObject ditSrc = findCheckpointLocked(cid);
            components.put(componentStatus("moss_dit", "MOSS-Image 底座模型",
                    ditSrc, isDitCompiledLocked(ditSrc, quant), hasSourceLocked(ditSrc),
                    ditSrc != null ? ditSrc.optString("compiled_error", "") : "", ditCompiledQuantsLocked(ditSrc)));
            out.put("components", components);
            out.put("missing_roles", missingRolesLocked(quant));
            out.put("download_roles", downloadRolesLocked(quant));
            out.put("needs_download", downloadRolesLocked(quant).length() > 0);
            out.put("pending_import", state.optJSONObject("pending_import"));
            return out;
        } catch (Exception e) {
            return new JSONObject();
        }
    }

    private JSONObject componentStatus(String role, String label, JSONObject src, boolean compiled, boolean hasSource, String error, JSONArray compiledQuants) throws Exception {
        JSONObject o = new JSONObject();
        o.put("role", role);
        o.put("label", label);
        o.put("compiled", compiled);
        o.put("has_source", hasSource || compiled);
        o.put("state", compiled ? "ready" : (hasSource ? "compile" : "download"));
        o.put("compiled_quants", compiledQuants != null ? compiledQuants : new JSONArray());
        o.put("display_name", src != null ? src.optString("display_name", "") : "");
        o.put("quant_format", src != null ? src.optString("quant_format", "") : "");
        o.put("size_bytes", src != null ? src.optLong("size_bytes", 0L) : 0L);
        o.put("error", error == null ? "" : error);
        return o;
    }

    public JSONObject inspectAndRegisterUri(Uri uri, String displayName, long knownSize) {
        JSONObject resp = new JSONObject();
        String name = safeName(displayName);
        if (name.isEmpty()) {
            name = "model.safetensors";
        }
        try {
            ContentResolver cr = context.getContentResolver();
            try {
                cr.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION);
            } catch (Exception ignored) {
            }
            if (name.toLowerCase(Locale.US).endsWith("tokenizer.json")) {
                return importTokenizerUri(uri, name);
            }
            ParcelFileDescriptor pfd = cr.openFileDescriptor(uri, "r");
            if (pfd == null) {
                resp.put("ok", false);
                resp.put("error", "无法打开所选文件的只读句柄");
                return resp;
            }
            String inspectJson;
            long statSize;
            try {
                statSize = pfd.getStatSize() > 0 ? pfd.getStatSize() : knownSize;
                inspectJson = NativeCompiler.nativeInspectFd(pfd.getFd(), name, statSize);
            } finally {
                pfd.close();
            }
            JSONObject info = new JSONObject(inspectJson);
            if (!info.optBoolean("ok", false)) {
                return info;
            }
            String role = info.optString("role", "unsupported");
            if ("moss_lora".equals(role)) {
                resp.put("ok", false);
                resp.put("error", "检测到 LoRA 文件：当前 Vulkan v0.5.6 暂不支持 LoRA 合并，请先导入 MOSS 底座、Qwen3.5 文本编码器与 Flux.2 VAE");
                return resp;
            }
            if ("unsupported".equals(role)) {
                resp.put("ok", false);
                resp.put("error", "未识别为 MOSS / Qwen3.5 / Flux.2 VAE 模型文件（请确认不是 SDXL/Flux1/Krea2 等其他架构）");
                return resp;
            }
            if (info.optBoolean("unmarked_convrot_risk", false)) {
                synchronized (this) {
                    JSONObject pending = new JSONObject();
                    pending.put("uri", uri.toString());
                    pending.put("display_name", name);
                    pending.put("size_bytes", statSize);
                    pending.put("info", info);
                    state.put("pending_import", pending);
                    saveStateLocked();
                }
                resp.put("ok", true);
                resp.put("needs_convrot_confirm", true);
                resp.put("display_name", name);
                resp.put("role", role);
                resp.put("quant_format", info.optString("quant_format", ""));
                return resp;
            }
            return registerInspectedSource(uri.toString(), "", name, statSize, info, false, false, 0);
        } catch (Exception e) {
            try {
                resp.put("ok", false);
                resp.put("error", "识别失败：" + String.valueOf(e.getMessage()));
            } catch (Exception ignored) {
            }
            return resp;
        }
    }

    public synchronized JSONObject confirmPendingImport(boolean forceConvrot, int gs) {
        JSONObject pending = state.optJSONObject("pending_import");
        if (pending == null) {
            JSONObject err = new JSONObject();
            try {
                err.put("ok", false);
                err.put("error", "没有待确认的导入文件");
            } catch (Exception ignored) {
            }
            return err;
        }
        state.remove("pending_import");
        saveStateLocked();
        return registerInspectedSource(
                pending.optString("uri", ""),
                "",
                pending.optString("display_name", "model.safetensors"),
                pending.optLong("size_bytes", 0L),
                pending.optJSONObject("info"),
                true,
                forceConvrot,
                gs > 0 ? gs : 256);
    }

    public synchronized void cancelPendingImport() {
        state.remove("pending_import");
        saveStateLocked();
    }

    private JSONObject importTokenizerUri(Uri uri, String name) throws Exception {
        File tmp = new File(compiledDir, "tokenizer.json.part");
        File dst = tokenizerFile();
        InputStream in = context.getContentResolver().openInputStream(uri);
        if (in == null) {
            throw new IOException("无法读取分词器文件");
        }
        FileOutputStream fos = new FileOutputStream(tmp);
        byte[] buf = new byte[65536];
        long total = 0L;
        try {
            int n;
            while ((n = in.read(buf)) >= 0) {
                if (n > 0) {
                    fos.write(buf, 0, n);
                    total += n;
                    if (total > 64L * 1024L * 1024L) {
                        throw new IOException("tokenizer.json 体积异常过大");
                    }
                }
            }
            fos.getFD().sync();
        } finally {
            fos.close();
            in.close();
        }
        JSONObject parsed = new JSONObject(readUtf8(tmp));
        if (!parsed.has("model") && !parsed.has("added_tokens")) {
            tmp.delete();
            throw new IOException("不是有效的 HuggingFace tokenizer.json");
        }
        String sha;
        ParcelFileDescriptor pfd = ParcelFileDescriptor.open(tmp, ParcelFileDescriptor.MODE_READ_ONLY);
        try {
            NativeCompiler.nativeResetCancel();
            sha = NativeCompiler.nativeSha256Fd(pfd.getFd(), null);
        } finally {
            pfd.close();
        }
        if (sha == null || sha.startsWith("ERR:")) {
            tmp.delete();
            throw new IOException("校验 tokenizer.json 失败");
        }
        for (OfficialEntry e : officialEntries) {
            if ("tokenizer".equals(e.role) && total == e.sizeBytes && !e.sha256.isEmpty() && !sha.equals(e.sha256)) {
                tmp.delete();
                throw new IOException("tokenizer.json SHA-256 校验失败");
            }
        }
        if (dst.exists()) {
            dst.delete();
        }
        if (!tmp.renameTo(dst)) {
            tmp.delete();
            throw new IOException("无法保存 tokenizer.json");
        }
        synchronized (this) {
            JSONObject tok = new JSONObject();
            tok.put("display_name", name);
            tok.put("size_bytes", total);
            tok.put("sha256", sha);
            tok.put("compiled_ok", true);
            state.getJSONObject("sources").put("tokenizer", tok);
            saveStateLocked();
        }
        JSONObject ok = new JSONObject();
        ok.put("ok", true);
        ok.put("role", "tokenizer");
        ok.put("display_name", name);
        ok.put("size_bytes", total);
        return ok;
    }

    private synchronized JSONObject registerInspectedSource(
            String uriStr,
            String rawFile,
            String displayName,
            long sizeBytes,
            JSONObject info,
            boolean hasCrOverride,
            boolean forceCr,
            int crGs) {
        JSONObject out = new JSONObject();
        try {
            if (info == null) {
                out.put("ok", false);
                out.put("error", "缺少模型检测信息");
                return out;
            }
            String role = info.optString("role", "unsupported");
            if (!"moss_dit".equals(role) && !"moss_aio".equals(role)
                    && !"qwen35_te".equals(role) && !"flux2_vae".equals(role)) {
                out.put("ok", false);
                out.put("error", "未识别为 MOSS / Qwen3.5 / Flux.2 VAE 模型文件（识别结果：" + role + "）");
                return out;
            }
            JSONObject srcs = state.getJSONObject("sources");
            if ("moss_dit".equals(role) || "moss_aio".equals(role)) {
                JSONObject ckpt = upsertCheckpointLocked(uriStr, rawFile, displayName, sizeBytes, info, hasCrOverride, forceCr, crGs);
                if (state.optString("active_checkpoint", "").isEmpty()) {
                    state.put("active_checkpoint", ckpt.optString("id"));
                }
            }
            if ("qwen35_te".equals(role) || "moss_aio".equals(role)) {
                JSONObject prev = srcs.optJSONObject("te");
                boolean same = sameSourceLocked(prev, uriStr, rawFile, displayName, sizeBytes);
                JSONObject te = new JSONObject();
                te.put("uri", uriStr);
                te.put("raw_file", rawFile);
                te.put("display_name", displayName);
                te.put("size_bytes", sizeBytes);
                te.put("embed_prefix", info.optString("embed_prefix", ""));
                te.put("quant_format", info.optString("quant_format", ""));
                te.put("convrot", hasCrOverride ? forceCr : info.optBoolean("convrot", false));
                te.put("convrot_gs", hasCrOverride ? crGs : info.optInt("convrot_groupsize", 0));
                te.put("has_cr_override", hasCrOverride);
                te.put("force_cr", forceCr);
                te.put("cr_gs_override", crGs);
                te.put("compiled_quant", same ? prev.optString("compiled_quant", "") : "");
                te.put("compiled_error", same ? prev.optString("compiled_error", "") : "");
                srcs.put("te", te);
            }
            if ("flux2_vae".equals(role) || "moss_aio".equals(role)) {
                JSONObject prev = srcs.optJSONObject("vae");
                boolean same = sameSourceLocked(prev, uriStr, rawFile, displayName, sizeBytes);
                JSONObject vae = new JSONObject();
                vae.put("uri", uriStr);
                vae.put("raw_file", rawFile);
                vae.put("display_name", displayName);
                vae.put("size_bytes", sizeBytes);
                vae.put("vae_prefix", info.optString("vae_prefix", ""));
                vae.put("quant_format", info.optString("quant_format", ""));
                vae.put("compiled_ok", same && prev.optBoolean("compiled_ok", false));
                vae.put("compiled_error", same ? prev.optString("compiled_error", "") : "");
                srcs.put("vae", vae);
            }
            saveStateLocked();
            out.put("ok", true);
            out.put("role", role);
            out.put("display_name", displayName);
            out.put("quant_format", info.optString("quant_format", ""));
            out.put("is_aio", info.optBoolean("is_aio", false));
            return out;
        } catch (Exception e) {
            try {
                out.put("ok", false);
                out.put("error", String.valueOf(e.getMessage()));
            } catch (Exception ignored) {
            }
            return out;
        }
    }

    private JSONObject upsertCheckpointLocked(
            String uriStr,
            String rawFile,
            String displayName,
            long sizeBytes,
            JSONObject info,
            boolean hasCrOverride,
            boolean forceCr,
            int crGs) throws Exception {
        JSONArray ckpts = getCheckpointsLocked();
        JSONObject found = null;
        for (int i = 0; i < ckpts.length(); i++) {
            JSONObject c = ckpts.optJSONObject(i);
            if (c == null) {
                continue;
            }
            if (displayName.equals(c.optString("display_name")) && sizeBytes == c.optLong("size_bytes", -1L)) {
                found = c;
                break;
            }
        }
        if (found == null) {
            found = new JSONObject();
            String baseId = sanitizeId(displayName);
            if (baseId.isEmpty()) {
                baseId = "ckpt-" + UUID.randomUUID().toString().substring(0, 8);
            }
            String id = baseId;
            int suffix = 2;
            while (findCheckpointLocked(id) != null) {
                id = baseId + "-" + suffix;
                suffix++;
            }
            found.put("id", id);
            ckpts.put(found);
        }
        JSONObject prevTiers = found.optJSONObject("compiled_tiers");
        String prevQuant = found.optString("compiled_quant", "");
        String prevTier = found.optString("compiled_tier", "");
        String prevError = found.optString("compiled_error", "");
        boolean same = sameSourceLocked(found, uriStr, rawFile, displayName, sizeBytes);
        String label = displayName.replace(".safetensors", "").replace("_", " ");
        if (label.length() > 28) {
            label = label.substring(0, 28);
        }
        found.put("label", label);
        if (!uriStr.isEmpty()) {
            found.put("uri", uriStr);
        }
        if (!rawFile.isEmpty()) {
            found.put("raw_file", rawFile);
        }
        found.put("display_name", displayName);
        found.put("size_bytes", sizeBytes);
        found.put("prefix", info.optString("prefix", ""));
        found.put("qkv_layout", info.optString("qkv_layout", "unknown"));
        found.put("quant_format", info.optString("quant_format", "unknown"));
        found.put("convrot", hasCrOverride ? forceCr : info.optBoolean("convrot", false));
        found.put("convrot_gs", hasCrOverride ? crGs : info.optInt("convrot_groupsize", 0));
        found.put("has_cr_override", hasCrOverride);
        found.put("force_cr", forceCr);
        found.put("cr_gs_override", crGs);
        found.put("is_aio", info.optBoolean("is_aio", false));
        JSONObject tiers = prevTiers != null ? prevTiers : new JSONObject();
        if (prevTiers == null && !prevQuant.isEmpty() && !prevTier.isEmpty()) {
            tiers.put(normalizeQuant(prevQuant), normalizeTier(prevTier));
        }
        found.put("compiled_tiers", tiers);
        found.put("compiled_quant", prevQuant);
        found.put("compiled_tier", prevTier);
        found.put("compiled_error", same ? prevError : "");
        return found;
    }

    private static boolean sameSourceLocked(JSONObject prev, String uriStr, String rawFile, String displayName, long sizeBytes) {
        if (prev == null) {
            return false;
        }
        if (sizeBytes != prev.optLong("size_bytes", -1L)) {
            return false;
        }
        if (!displayName.equals(prev.optString("display_name", ""))) {
            return false;
        }
        String prevUri = prev.optString("uri", "");
        String prevRaw = prev.optString("raw_file", "");
        if (!uriStr.isEmpty() && uriStr.equals(prevUri)) {
            return true;
        }
        return !rawFile.isEmpty() && rawFile.equals(prevRaw);
    }

    public synchronized boolean deleteCheckpoint(String id) {
        JSONArray ckpts = getCheckpointsLocked();
        JSONArray next = new JSONArray();
        boolean removed = false;
        for (int i = 0; i < ckpts.length(); i++) {
            JSONObject c = ckpts.optJSONObject(i);
            if (c != null && id.equals(c.optString("id"))) {
                removed = true;
                String rf = c.optString("raw_file", "");
                if (!rf.isEmpty()) {
                    File raw = new File(rawDir, rf);
                    if (raw.isFile() && !rawFileStillReferencedLocked(rf, id)) {
                        raw.delete();
                    }
                }
                deleteRecursive(new File(new File(compiledDir, "dit"), safeName(id)));
                continue;
            }
            if (c != null) {
                next.put(c);
            }
        }
        if (removed) {
            try {
                state.getJSONObject("sources").put("checkpoints", next);
                if (id.equals(state.optString("active_checkpoint"))) {
                    String replacement = next.length() > 0 ? next.getJSONObject(0).optString("id", "") : "";
                    state.put("active_checkpoint", replacement);
                }
                saveStateLocked();
            } catch (Exception ignored) {
            }
        }
        return removed;
    }

    private boolean rawFileStillReferencedLocked(String rf, String skipCkptId) {
        JSONObject srcs = state.optJSONObject("sources");
        if (srcs == null) {
            return false;
        }
        JSONObject te = srcs.optJSONObject("te");
        if (te != null && rf.equals(te.optString("raw_file"))) {
            return true;
        }
        JSONObject vae = srcs.optJSONObject("vae");
        if (vae != null && rf.equals(vae.optString("raw_file"))) {
            return true;
        }
        JSONArray ckpts = getCheckpointsLocked();
        for (int i = 0; i < ckpts.length(); i++) {
            JSONObject c = ckpts.optJSONObject(i);
            if (c != null && !c.optString("id").equals(skipCkptId) && rf.equals(c.optString("raw_file"))) {
                return true;
            }
        }
        return false;
    }

    private boolean rawFileNeededByCheckpointLocked(String rf) {
        JSONArray ckpts = getCheckpointsLocked();
        for (int i = 0; i < ckpts.length(); i++) {
            JSONObject c = ckpts.optJSONObject(i);
            if (c != null && rf.equals(safeName(c.optString("raw_file", "")))) {
                return true;
            }
        }
        return false;
    }

    private boolean rawFileNeededByOtherSourceLocked(String rf, String role) {
        JSONObject srcs = state.optJSONObject("sources");
        if (srcs == null) {
            return false;
        }
        if (!"te".equals(role)) {
            JSONObject te = srcs.optJSONObject("te");
            if (te != null && rf.equals(safeName(te.optString("raw_file", "")))) {
                return true;
            }
        }
        if (!"vae".equals(role)) {
            JSONObject vae = srcs.optJSONObject("vae");
            if (vae != null && rf.equals(safeName(vae.optString("raw_file", "")))) {
                return true;
            }
        }
        return false;
    }

    private void deleteCompiledRawSourceLocked(JSONObject src, String role) {
        if (src == null) {
            return;
        }
        String rf = safeName(src.optString("raw_file", ""));
        if (rf.isEmpty()) {
            return;
        }
        if (rawFileNeededByCheckpointLocked(rf) || rawFileNeededByOtherSourceLocked(rf, role)) {
            return;
        }
        File raw = new File(rawDir, rf);
        if (raw.isFile()) {
            raw.delete();
        }
    }

    private HashSet<String> checkpointRawNamesLocked() {
        HashSet<String> names = new HashSet<String>();
        JSONArray ckpts = getCheckpointsLocked();
        for (int i = 0; i < ckpts.length(); i++) {
            JSONObject c = ckpts.optJSONObject(i);
            if (c == null) {
                continue;
            }
            String rf = safeName(c.optString("raw_file", ""));
            if (!rf.isEmpty()) {
                names.add(rf);
            }
        }
        return names;
    }

    public synchronized long rawDitBytes() {
        HashSet<String> names = checkpointRawNamesLocked();
        long total = 0L;
        File[] files = rawDir.listFiles();
        if (files != null) {
            for (int i = 0; i < files.length; i++) {
                File f = files[i];
                if (f.isFile() && names.contains(f.getName())) {
                    total += f.length();
                }
            }
        }
        return total;
    }

    public synchronized long rawRedundantBytes() {
        HashSet<String> names = checkpointRawNamesLocked();
        long total = 0L;
        File[] files = rawDir.listFiles();
        if (files != null) {
            for (int i = 0; i < files.length; i++) {
                File f = files[i];
                if (f.isFile() && !names.contains(f.getName())) {
                    total += f.length();
                }
            }
        }
        return total;
    }

    public synchronized long clearRawRedundant() {
        HashSet<String> names = checkpointRawNamesLocked();
        long freed = 0L;
        File[] files = rawDir.listFiles();
        if (files != null) {
            for (int i = 0; i < files.length; i++) {
                File f = files[i];
                if (f.isFile() && !names.contains(f.getName())) {
                    freed += f.length();
                    f.delete();
                }
            }
        }
        return freed;
    }

    public synchronized long clearRawCache() {
        return clearRawCache(false);
    }

    public synchronized long clearRawCache(boolean includeDit) {
        HashSet<String> ditNames = checkpointRawNamesLocked();
        boolean protectDit = !includeDit && NativeFastDit.isAvailable();
        long freed = 0L;
        File[] files = rawDir.listFiles();
        if (files != null) {
            for (int i = 0; i < files.length; i++) {
                File f = files[i];
                if (!f.isFile()) {
                    continue;
                }
                if (protectDit && ditNames.contains(f.getName())) {
                    continue;
                }
                freed += f.length();
                f.delete();
            }
        }
        return freed;
    }

    private String ditW8VariantOfName(String name) {
        if (name == null || !name.startsWith("dit_w8_")) {
            return "";
        }
        if (name.endsWith(".bin")) {
            String v = name.substring(7, name.length() - 4);
            return W8_VARIANT_BASE.equals(v) || v.matches("[A-Za-z0-9_]+") ? v : "";
        }
        if (name.endsWith(".sig")) {
            String v = name.substring(7, name.length() - 4);
            return W8_VARIANT_BASE.equals(v) || v.matches("[A-Za-z0-9_]+") ? v : "";
        }
        if (name.endsWith(".bin.part")) {
            String v = name.substring(7, name.length() - 9);
            return W8_VARIANT_BASE.equals(v) || v.matches("[A-Za-z0-9_]+") ? v : "";
        }
        return "";
    }

    private boolean isLegacyDitW8Name(String name) {
        return "dit_w8.bin".equals(name) || "dit_w8.sig".equals(name) || "dit_w8.bin.part".equals(name);
    }

    private boolean keepDitW8Variant(String cid, String variant, String activeCkptId, String activeVariant) {
        if (W8_VARIANT_BASE.equals(variant)) {
            return true;
        }
        if (variant.isEmpty() || activeVariant == null || activeVariant.isEmpty()) {
            return false;
        }
        String activeCid = normalizeW8DirId(activeCkptId);
        return activeCid.equals(cid) && activeVariant.equals(variant);
    }

    public synchronized long ditW8ActiveBytes(String activeCkptId, String activeVariant) {
        long total = 0L;
        File ditRoot = new File(compiledDir, "dit");
        File[] ckpts = ditRoot.listFiles();
        if (ckpts == null) {
            return 0L;
        }
        for (int i = 0; i < ckpts.length; i++) {
            File ckpt = ckpts[i];
            if (!ckpt.isDirectory()) {
                continue;
            }
            String cid = ckpt.getName();
            File[] files = ckpt.listFiles();
            if (files == null) {
                continue;
            }
            for (int j = 0; j < files.length; j++) {
                File f = files[j];
                if (!f.isFile()) {
                    continue;
                }
                String variant = ditW8VariantOfName(f.getName());
                if (!variant.isEmpty() && keepDitW8Variant(cid, variant, activeCkptId, activeVariant)) {
                    total += f.length();
                }
            }
        }
        return total;
    }

    public synchronized long ditW8RedundantBytes(String activeCkptId, String activeVariant) {
        long total = 0L;
        File ditRoot = new File(compiledDir, "dit");
        File[] ckpts = ditRoot.listFiles();
        if (ckpts == null) {
            return 0L;
        }
        for (int i = 0; i < ckpts.length; i++) {
            File ckpt = ckpts[i];
            if (!ckpt.isDirectory()) {
                continue;
            }
            String cid = ckpt.getName();
            File[] files = ckpt.listFiles();
            if (files == null) {
                continue;
            }
            for (int j = 0; j < files.length; j++) {
                File f = files[j];
                if (!f.isFile()) {
                    continue;
                }
                String name = f.getName();
                if (isLegacyDitW8Name(name)) {
                    if (!isDitW8PathActive(f)) {
                        total += f.length();
                    }
                    continue;
                }
                String variant = ditW8VariantOfName(name);
                if (!variant.isEmpty() && !keepDitW8Variant(cid, variant, activeCkptId, activeVariant)
                        && !isDitW8PathActive(f)) {
                    total += f.length();
                }
            }
        }
        return total;
    }

    public synchronized long cleanupDuplicateDitW8(String activeCkptId, String activeVariant) {
        long freed = 0L;
        File ditRoot = new File(compiledDir, "dit");
        File[] ckpts = ditRoot.listFiles();
        if (ckpts == null) {
            return 0L;
        }
        for (int i = 0; i < ckpts.length; i++) {
            File ckpt = ckpts[i];
            if (!ckpt.isDirectory()) {
                continue;
            }
            String cid = ckpt.getName();
            migrateLegacyW8Locked(cid);
            File[] files = ckpt.listFiles();
            if (files == null) {
                continue;
            }
            for (int j = 0; j < files.length; j++) {
                File f = files[j];
                if (!f.isFile() || isDitW8PathActive(f)) {
                    continue;
                }
                String name = f.getName();
                if (isLegacyDitW8Name(name)) {
                    long len = f.length();
                    if (f.delete()) {
                        freed += len;
                    }
                    continue;
                }
                String variant = ditW8VariantOfName(name);
                if (!variant.isEmpty() && !keepDitW8Variant(cid, variant, activeCkptId, activeVariant)) {
                    long len = f.length();
                    if (f.delete()) {
                        freed += len;
                    }
                }
            }
        }
        return freed;
    }

    private long dirBytesQuiet(File path) {
        return dirBytes(path);
    }

    public synchronized long vkDitUnusedBytes() {
        long total = 0L;
        File ditRoot = new File(compiledDir, "dit");
        File[] ckpts = ditRoot.listFiles();
        if (ckpts == null) {
            return 0L;
        }
        for (int i = 0; i < ckpts.length; i++) {
            File ckpt = ckpts[i];
            if (!ckpt.isDirectory()) {
                continue;
            }
            File[] children = ckpt.listFiles();
            if (children == null) {
                continue;
            }
            for (int j = 0; j < children.length; j++) {
                File child = children[j];
                if (child.isDirectory()) {
                    if (child.getName().endsWith("_lora")) {
                        total += dirBytesQuiet(child);
                    } else {
                        File[] inner = child.listFiles();
                        if (inner != null) {
                            for (int k = 0; k < inner.length; k++) {
                                File item = inner[k];
                                if (item.isFile()) {
                                    String in = item.getName();
                                    if (in.startsWith("moss_c") && in.endsWith(".pte")) {
                                        total += item.length();
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                if (child.isFile()) {
                    String n = child.getName();
                    if (n.startsWith("moss_c") && n.endsWith(".pte")) {
                        total += child.length();
                    }
                }
            }
        }
        return total;
    }

    public synchronized long cleanupVkDitUnused() {
        long freed = 0L;
        File ditRoot = new File(compiledDir, "dit");
        File[] ckpts = ditRoot.listFiles();
        if (ckpts == null) {
            return 0L;
        }
        for (int i = 0; i < ckpts.length; i++) {
            File ckpt = ckpts[i];
            if (!ckpt.isDirectory()) {
                continue;
            }
            File[] children = ckpt.listFiles();
            if (children == null) {
                continue;
            }
            for (int j = 0; j < children.length; j++) {
                File child = children[j];
                if (child.isDirectory()) {
                    if (child.getName().endsWith("_lora")) {
                        long len = dirBytesQuiet(child);
                        deleteRecursive(child);
                        freed += len;
                    } else {
                        File[] inner = child.listFiles();
                        if (inner != null) {
                            for (int k = 0; k < inner.length; k++) {
                                File item = inner[k];
                                if (item.isFile()) {
                                    String in = item.getName();
                                    if (in.startsWith("moss_c") && in.endsWith(".pte")) {
                                        long len = item.length();
                                        if (item.delete()) {
                                            freed += len;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
                if (child.isFile()) {
                    String n = child.getName();
                    if (n.startsWith("moss_c") && n.endsWith(".pte")) {
                        long len = child.length();
                        if (child.delete()) {
                            freed += len;
                        }
                    }
                }
            }
        }
        return freed;
    }

    public synchronized long cleanupOtherQuants(String keepQuant) {
        String keep = normalizeQuant(keepQuant);
        String keepTe = teQuantFor(keep);
        long freed = 0L;
        for (int i = 0; i < QUANT_IDS.length; i++) {
            String q = QUANT_IDS[i];
            if (!q.equals(keepTe)) {
                File te = new File(new File(compiledDir, "te"), q);
                freed += dirBytes(te);
                deleteRecursive(te);
            }
            if (q.equals(keep)) {
                continue;
            }
            File ditRoot = new File(compiledDir, "dit");
            File[] dirs = ditRoot.listFiles();
            if (dirs != null) {
                for (int j = 0; j < dirs.length; j++) {
                    File other = new File(dirs[j], q);
                    freed += dirBytes(other);
                    deleteRecursive(other);
                    File otherLora = new File(dirs[j], q + "_lora");
                    freed += dirBytes(otherLora);
                    deleteRecursive(otherLora);
                }
            }
        }
        freed += cleanupStaleCompiledLocked();
        try {
            JSONObject srcs = state.getJSONObject("sources");
            JSONObject te = srcs.optJSONObject("te");
            if (te != null) {
                String tq = te.optString("compiled_quant", "");
                if (!tq.isEmpty() && !isTeCompiledLocked(tq)) {
                    te.put("compiled_quant", "");
                }
            }
            JSONArray ckpts = getCheckpointsLocked();
            for (int i = 0; i < ckpts.length(); i++) {
                JSONObject c = ckpts.optJSONObject(i);
                if (c == null) {
                    continue;
                }
                JSONObject tiers = c.optJSONObject("compiled_tiers");
                if (tiers != null) {
                    for (int k = 0; k < QUANT_IDS.length; k++) {
                        if (!isDitCompiledLocked(c, QUANT_IDS[k])) {
                            tiers.remove(QUANT_IDS[k]);
                        }
                    }
                }
                String cq = c.optString("compiled_quant", "");
                if (!cq.isEmpty() && !isDitCompiledLocked(c, cq)) {
                    c.put("compiled_quant", "");
                    c.put("compiled_tier", "");
                }
            }
            saveStateLocked();
        } catch (Exception ignored) {
        }
        return freed;
    }

    private long cleanupStaleCompiledLocked() {
        long freed = 0L;
        List<File> stack = new ArrayList<File>();
        stack.add(compiledDir);
        while (!stack.isEmpty()) {
            File dir = stack.remove(stack.size() - 1);
            File[] files = dir.listFiles();
            if (files == null) {
                continue;
            }
            for (int i = 0; i < files.length; i++) {
                File f = files[i];
                if (f.isDirectory()) {
                    stack.add(f);
                } else if (f.getName().endsWith(".part") || f.getName().endsWith(".repack")) {
                    freed += f.length();
                    f.delete();
                }
            }
        }
        File bad = new File(rootDir, "state.json.bad");
        if (bad.isFile()) {
            freed += bad.length();
            bad.delete();
        }
        File tmp = new File(rootDir, "state.json.tmp");
        if (tmp.isFile()) {
            freed += tmp.length();
            tmp.delete();
        }
        File[] rootFiles = rootDir.listFiles();
        if (rootFiles != null) {
            for (int i = 0; i < rootFiles.length; i++) {
                File f = rootFiles[i];
                if (f.isFile() && f.getName().startsWith(".check_")) {
                    freed += f.length();
                    f.delete();
                }
            }
        }
        return freed;
    }

    public File ensureTemplateExtracted(String name) throws IOException {
        String fname = name.endsWith(".at2t.gz") ? name : (name + ".at2t.gz");
        File dst = new File(templatesDir, safeName(fname));
        String ver = templatesIndex != null ? templatesIndex.optString("version", "0.5.0") : "0.5.0";
        File stamp = new File(templatesDir, ".ver");
        if (stamp.isFile()) {
            try {
                if (!ver.equals(readUtf8(stamp).trim())) {
                    deleteRecursive(templatesDir);
                    ensureDir(templatesDir);
                }
            } catch (Exception ignored) {
            }
        }
        if (dst.isFile() && dst.length() > 0) {
            return dst;
        }
        InputStream in = context.getAssets().open("templates/" + fname);
        File tmp = new File(templatesDir, fname + ".part");
        FileOutputStream fos = new FileOutputStream(tmp);
        byte[] buf = new byte[65536];
        try {
            int n;
            while ((n = in.read(buf)) >= 0) {
                fos.write(buf, 0, n);
            }
            fos.getFD().sync();
        } finally {
            fos.close();
            in.close();
        }
        if (dst.exists()) {
            dst.delete();
        }
        if (!tmp.renameTo(dst)) {
            tmp.delete();
            throw new IOException("无法释放编译模板：" + fname);
        }
        FileOutputStream sfos = new FileOutputStream(stamp);
        try {
            sfos.write(ver.getBytes(StandardCharsets.UTF_8));
        } finally {
            sfos.close();
        }
        return dst;
    }

    private ParcelFileDescriptor openSourcePfd(JSONObject src) throws IOException {
        String uriStr = src.optString("uri", "");
        if (!uriStr.isEmpty()) {
            ParcelFileDescriptor pfd = context.getContentResolver().openFileDescriptor(Uri.parse(uriStr), "r");
            if (pfd == null) {
                throw new IOException("无法重新打开本地模型句柄，请重新选择文件：" + src.optString("display_name"));
            }
            return pfd;
        }
        String rf = safeName(src.optString("raw_file", ""));
        if (!rf.isEmpty()) {
            File f = new File(rawDir, rf);
            if (f.isFile()) {
                return ParcelFileDescriptor.open(f, ParcelFileDescriptor.MODE_READ_ONLY);
            }
        }
        throw new IOException("未找到源权重文件：" + src.optString("display_name"));
    }

    public void compileMissingOrDirty(String quant, String tier, ProgressCb cb, AtomicBoolean cancel) throws Exception {
        compileMissingOrDirty(quant, tier, cb, cancel, true);
    }

    public void compileMissingOrDirty(String quant, String tier, ProgressCb cb, AtomicBoolean cancel, boolean requireReady) throws Exception {
        final String q = normalizeQuant(quant);
        final String t = normalizeTier(tier);
        JSONObject vaeSrc;
        JSONObject teSrc;
        List<JSONObject> dirtyCkpts = new ArrayList<JSONObject>();
        boolean needVae;
        boolean needTe;
        synchronized (this) {
            JSONObject srcs = state.getJSONObject("sources");
            vaeSrc = srcs.optJSONObject("vae");
            teSrc = srcs.optJSONObject("te");
            needVae = !isVaeCompiledLocked() && hasSourceLocked(vaeSrc);
            needTe = !isTeCompiledLocked(q) && hasSourceLocked(teSrc);
            JSONArray ckpts = getCheckpointsLocked();
            for (int i = 0; i < ckpts.length(); i++) {
                JSONObject c = ckpts.optJSONObject(i);
                if (c != null && !isDitCompiledLocked(c, q)) {
                    String otherQ = TURBO_QUANT.equals(q) ? DEFAULT_QUANT : TURBO_QUANT;
                    if (hasSourceLocked(c) || isDitCompiledLocked(c, otherQ)) {
                        dirtyCkpts.add(new JSONObject(c.toString()));
                    }
                }
            }
            if (requireReady) {
                requireSourcesLocked(q);
            }
        }
        long needBytes = (needVae ? 80L : 0L) + (needTe ? 4700L : 0L) + (dirtyCkpts.size() * 3400L);
        needBytes *= 1024L * 1024L;
        if (needBytes > 0L) {
            long free = freeBytes();
            if (free > 0 && free < needBytes + 512L * 1024L * 1024L) {
                throw new IOException("内部存储空间不足，预计预编译需要约 " + (needBytes / (1024L * 1024L)) + " MB，当前可用 " + (free / (1024L * 1024L)) + " MB");
            }
        }

        int totalSteps = (needVae ? 2 : 0) + (needTe ? 9 : 0) + (dirtyCkpts.size() * 7);
        if (totalSteps == 0) {
            if (requireReady) {
                synchronized (this) {
                    requireReadyLocked(q);
                }
            }
            if (cb != null) {
                cb.onProgress("compile", "done", 100, "所有已导入组件均已预编译就绪", 0L);
            }
            return;
        }
        NativeCompiler.nativeResetCancel();
        final long startMs = System.currentTimeMillis();
        int doneSteps = 0;

        if (needVae) {
            try {
                emitCompile(cb, "vae", doneSteps, totalSteps, "正在预编译 Flux.2 VAE 参数...", startMs);
                File tpl = ensureTemplateExtracted("flux2_vae_t256_fp16.at2t.gz");
                ParcelFileDescriptor pfd = openSourcePfd(vaeSrc);
                try {
                    checkCancel(cancel);
                    String err = NativeCompiler.nativeCompileVaeBnFd(
                            pfd.getFd(), vaeBnFile().getAbsolutePath(), vaeSrc.optString("vae_prefix", ""));
                    if (!err.isEmpty()) {
                        throw new IOException(err);
                    }
                    doneSteps++;
                    emitCompile(cb, "vae", doneSteps, totalSteps, "正在预编译 Flux.2 VAE 解码器...", startMs);
                    err = NativeCompiler.nativeCompilePteFd(
                            pfd.getFd(), tpl.getAbsolutePath(), vaeTileFile().getAbsolutePath(),
                            0, vaeSrc.optString("vae_prefix", ""), false, false, 0,
                            makeStepListener(cb, "vae", doneSteps, totalSteps, "Flux.2 VAE 解码器", startMs));
                    if (!err.isEmpty()) {
                        throw new IOException(err);
                    }
                    doneSteps++;
                } finally {
                    pfd.close();
                }
                synchronized (this) {
                    JSONObject v = state.getJSONObject("sources").getJSONObject("vae");
                    v.put("compiled_ok", true);
                    v.put("compiled_error", "");
                    saveStateLocked();
                    deleteCompiledRawSourceLocked(v, "vae");
                }
            } catch (Exception e) {
                synchronized (this) {
                    JSONObject v = state.getJSONObject("sources").optJSONObject("vae");
                    if (v != null) {
                        try {
                            v.put("compiled_error", String.valueOf(e.getMessage()));
                            saveStateLocked();
                        } catch (Exception ignored) {
                        }
                    }
                }
                throw e;
            }
        }

        if (needTe) {
            try {
                String teQ = teQuantFor(q);
                File tplC4 = ensureTemplateExtracted("qwen35_c4_" + teQ + ".at2t.gz");
                File tplLast = ensureTemplateExtracted("qwen35_c4_last_" + teQ + ".at2t.gz");
                boolean hasCr = teSrc.optBoolean("has_cr_override", false);
                boolean forceCr = teSrc.optBoolean("force_cr", false);
                int crGs = teSrc.optInt("cr_gs_override", 256);
                String epfx = teSrc.optString("embed_prefix", "");
                ParcelFileDescriptor pfd = openSourcePfd(teSrc);
                try {
                    checkCancel(cancel);
                    emitCompile(cb, "te", doneSteps, totalSteps, "正在预编译 Qwen3.5 词表嵌入...", startMs);
                    String err = NativeCompiler.nativeCompileEmbedBinFd(
                            pfd.getFd(), teEmbedFile(q).getAbsolutePath(), epfx, hasCr, forceCr, crGs,
                            makeStepListener(cb, "te", doneSteps, totalSteps, "Qwen3.5 词表嵌入", startMs));
                    if (!err.isEmpty()) {
                        throw new IOException(err);
                    }
                    doneSteps++;
                    for (int i = 0; i < 8; i++) {
                        checkCancel(cancel);
                        File tpl = (i == 7) ? tplLast : tplC4;
                        String lbl = "Qwen3.5 文本编码器 第 " + (i + 1) + "/8 分片";
                        emitCompile(cb, "te", doneSteps, totalSteps, "正在预编译：" + lbl, startMs);
                        err = NativeCompiler.nativeCompilePteFd(
                                pfd.getFd(), tpl.getAbsolutePath(), teChunkFile(q, i).getAbsolutePath(),
                                i * 4, epfx, hasCr, forceCr, crGs,
                                makeStepListener(cb, "te", doneSteps, totalSteps, lbl, startMs));
                        if (!err.isEmpty()) {
                            throw new IOException(err);
                        }
                        doneSteps++;
                    }
                } finally {
                    pfd.close();
                }
                synchronized (this) {
                    JSONObject te = state.getJSONObject("sources").getJSONObject("te");
                    te.put("compiled_quant", q);
                    te.put("compiled_error", "");
                    saveStateLocked();
                    deleteCompiledRawSourceLocked(te, "te");
                }
            } catch (Exception e) {
                synchronized (this) {
                    JSONObject te = state.getJSONObject("sources").optJSONObject("te");
                    if (te != null) {
                        try {
                            te.put("compiled_error", String.valueOf(e.getMessage()));
                            saveStateLocked();
                        } catch (Exception ignored) {
                        }
                    }
                }
                throw e;
            }
        }

        String stemQuant = TURBO_QUANT.equals(q) ? DEFAULT_QUANT : q;
        File stemTpl = ensureTemplateExtracted("moss_stem_dyn_" + stemQuant + ".at2t.gz");
        File headTpl = ensureTemplateExtracted("moss_head_dyn_fp32.at2t.gz");
        for (int ci = 0; ci < dirtyCkpts.size(); ci++) {
            JSONObject ckpt = dirtyCkpts.get(ci);
            String ckptId = ckpt.optString("id");
            String ckptLabel = ckpt.optString("label", ckptId);
            String otherQ = TURBO_QUANT.equals(q) ? DEFAULT_QUANT : TURBO_QUANT;
            if (!hasSourceLocked(ckpt) && isDitReady(ckptId, otherQ)) {
                tryRepackDitQuant(ckptId, otherQ, q, cb, cancel);
                doneSteps += 7;
                continue;
            }
            boolean hasCr = ckpt.optBoolean("has_cr_override", false);
            boolean forceCr = ckpt.optBoolean("force_cr", false);
            int crGs = ckpt.optInt("cr_gs_override", 256);
            String pfx = ckpt.optString("prefix", "");
            try {
                ParcelFileDescriptor pfd = openSourcePfd(ckpt);
                try {
                    checkCancel(cancel);
                    emitCompile(cb, "dit", doneSteps, totalSteps, "正在预编译：" + ckptLabel + " 入口层", startMs);
                    String err = NativeCompiler.nativeCompilePteFd(
                            pfd.getFd(), stemTpl.getAbsolutePath(), ditStemFile(ckptId, q).getAbsolutePath(),
                            0, pfx, hasCr, forceCr, crGs,
                            makeStepListener(cb, "dit", doneSteps, totalSteps, ckptLabel + " 入口层", startMs));
                    if (!err.isEmpty()) {
                        throw new IOException(err);
                    }
                    doneSteps++;
                    for (int i = 0; i < 5; i++) {
                        checkCancel(cancel);
                        int cnt = DIT_CHUNK_COUNTS[i];
                        int base = DIT_CHUNK_BASES[i];
                        File cTpl = ensureTemplateExtracted("moss_c" + cnt + "_t" + t + "_" + q + ".at2t.gz");
                        String lbl = ckptLabel + " 底座 第 " + (i + 1) + "/5 分片";
                        emitCompile(cb, "dit", doneSteps, totalSteps, "正在预编译：" + lbl, startMs);
                        err = NativeCompiler.nativeCompilePteFd(
                                pfd.getFd(), cTpl.getAbsolutePath(), ditChunkFile(ckptId, q, i).getAbsolutePath(),
                                base, pfx, hasCr, forceCr, crGs,
                                makeStepListener(cb, "dit", doneSteps, totalSteps, lbl, startMs));
                        if (!err.isEmpty()) {
                            throw new IOException(err);
                        }
                        doneSteps++;
                    }
                    checkCancel(cancel);
                    emitCompile(cb, "dit", doneSteps, totalSteps, "正在预编译：" + ckptLabel + " 输出头", startMs);
                    err = NativeCompiler.nativeCompilePteFd(
                            pfd.getFd(), headTpl.getAbsolutePath(), ditHeadFile(ckptId, q).getAbsolutePath(),
                            0, pfx, hasCr, forceCr, crGs,
                            makeStepListener(cb, "dit", doneSteps, totalSteps, ckptLabel + " 输出头", startMs));
                    if (!err.isEmpty()) {
                        throw new IOException(err);
                    }
                    doneSteps++;
                } finally {
                    pfd.close();
                }
                synchronized (this) {
                    JSONObject live = findCheckpointLocked(ckptId);
                    if (live != null) {
                        JSONObject tiers = live.optJSONObject("compiled_tiers");
                        if (tiers == null) {
                            tiers = new JSONObject();
                        }
                        tiers.put(q, t);
                        live.put("compiled_tiers", tiers);
                        live.put("compiled_quant", q);
                        live.put("compiled_tier", t);
                        live.put("head_hw_cap", 16384);
                        live.put("head_tpl_ver", templatesIndex != null ? templatesIndex.optString("version", "3.1.1") : "3.1.1");
                        live.put("compiled_error", "");
                        live.put("compiled_at", System.currentTimeMillis());
                        saveStateLocked();
                    }
                }
            } catch (Exception e) {
                synchronized (this) {
                    JSONObject live = findCheckpointLocked(ckptId);
                    if (live != null) {
                        try {
                            live.put("compiled_error", String.valueOf(e.getMessage()));
                            saveStateLocked();
                        } catch (Exception ignored) {
                        }
                    }
                }
                throw e;
            }
        }
        if (requireReady) {
            synchronized (this) {
                requireReadyLocked(q);
            }
        }
        if (cb != null) {
            cb.onProgress("compile", "done", 100, "本地预编译完成，可以开始出图", 0L);
        }
    }

    public int loraBypassRank() {
        return templatesIndex != null ? templatesIndex.optInt("lora_bypass_rank", 0) : 0;
    }

    public boolean hasLoraBypassTemplate(String quant, String tier) {
        int rank = loraBypassRank();
        if (rank <= 0 || templatesIndex == null) {
            return false;
        }
        JSONObject tpls = templatesIndex.optJSONObject("templates");
        if (tpls == null) {
            return false;
        }
        String q = normalizeQuant(quant);
        String t = normalizeTier(tier);
        return tpls.has("moss_c11_t" + t + "_" + q + "_lora_r" + rank)
                && tpls.has("moss_c8_t" + t + "_" + q + "_lora_r" + rank)
                && tpls.has("moss_c1_t" + t + "_" + q + "_lora_r" + rank);
    }

    private static String ditW8Signature(String ckptId, File raw, List<LoraItem> loras) {
        StringBuilder sigSb = new StringBuilder();
        sigSb.append("AT2W8V02|").append(ckptId).append('|')
                .append(raw.getName()).append(':').append(raw.length()).append(':').append(raw.lastModified());
        if (loras == null || loras.isEmpty()) {
            sigSb.append("|base");
        } else {
            for (int i = 0; i < loras.size(); i++) {
                LoraItem li = loras.get(i);
                sigSb.append('|').append(li.name).append(':').append(li.file.length())
                        .append(':').append(li.file.lastModified()).append(':')
                        .append(String.format(Locale.US, "%.3f", li.strength));
            }
        }
        return sigSb.toString();
    }

    public String ditW8SignatureFor(String ckptId, List<LoraItem> loras) {
        File raw = rawDitFile(ckptId);
        if (raw == null || !raw.isFile()) {
            return "";
        }
        return ditW8Signature(ckptId, raw, loras);
    }

    public boolean isDitW8CacheCurrent(String ckptId, List<LoraItem> loras) {
        return isDitW8CacheCurrent(ckptId, loras, ditW8VariantFor(loras));
    }

    public synchronized boolean isDitW8CacheCurrent(String ckptId, List<LoraItem> loras, String variant) {
        File raw = rawDitFile(ckptId);
        if (raw == null || !raw.isFile()) {
            return false;
        }
        String cid = normalizeW8DirId(ckptId);
        migrateLegacyW8Locked(cid);
        String v = (variant == null || variant.isEmpty()) ? ditW8VariantFor(loras) : variant;
        File w8File = ditW8File(ckptId, v);
        File sigFile = ditW8SigFile(ckptId, v);
        if (!sigFile.isFile() || !w8File.isFile() || w8File.length() <= 1024L * 1024L * 1024L) {
            return false;
        }
        try {
            return ditW8Signature(ckptId, raw, loras).equals(readUtf8(sigFile).trim());
        } catch (Exception ignored) {
            return false;
        }
    }

    private static void ensureDitW8DiskSpace(File w8File) throws IOException {
        File dir = w8File.getParentFile();
        if (dir == null) {
            return;
        }
        long needed = DIT_W8_EXPECTED_BYTES + DIT_W8_DISK_MARGIN_BYTES;
        long available;
        try {
            StatFs sf = new StatFs(dir.getAbsolutePath());
            available = sf.getAvailableBytes();
        } catch (Exception e) {
            throw new IOException("无法读取 NPU W8 缓存目录剩余空间");
        }
        if (available < needed) {
            throw new IOException("磁盘空间不足：构建 NPU W8 缓存需要约 "
                    + (needed / (1024L * 1024L)) + " MB，当前可用 " + (available / (1024L * 1024L)) + " MB");
        }
    }

    public void ensureDitW8Cache(
            String ckptId,
            List<LoraItem> loras,
            ProgressCb cb,
            AtomicBoolean cancel) throws Exception {
        ensureDitW8Cache(ckptId, loras, null, cb, cancel);
    }

    public void ensureDitW8Cache(
            String ckptId,
            List<LoraItem> loras,
            String variant,
            ProgressCb cb,
            AtomicBoolean cancel) throws Exception {
        File raw = rawDitFile(ckptId);
        if (raw == null || !raw.isFile()) {
            throw new IOException("缺少原始 DiT 权重文件，无法构建 NPU W8 缓存");
        }
        String cid = normalizeW8DirId(ckptId);
        synchronized (this) {
            migrateLegacyW8Locked(cid);
        }
        String wantedSig = ditW8Signature(ckptId, raw, loras);
        String v = (variant == null || variant.isEmpty()) ? ditW8VariantFor(loras) : variant;
        File w8File = ditW8File(ckptId, v);
        File sigFile = ditW8SigFile(ckptId, v);
        if (sigFile.isFile() && w8File.isFile() && w8File.length() > 1024L * 1024L * 1024L) {
            try {
                if (wantedSig.equals(readUtf8(sigFile).trim())) {
                    return;
                }
            } catch (Exception ignored) {
            }
        }
        ensureDitW8DiskSpace(w8File);
        NativeCompiler.nativeResetCancel();
        int n = loras == null ? 0 : loras.size();
        ParcelFileDescriptor rawPfd = null;
        ParcelFileDescriptor[] pfds = new ParcelFileDescriptor[n];
        int[] fds = new int[n];
        float[] strengths = new float[n];
        long startMs = System.currentTimeMillis();
        try {
            rawPfd = ParcelFileDescriptor.open(raw, ParcelFileDescriptor.MODE_READ_ONLY);
            for (int i = 0; i < n; i++) {
                pfds[i] = ParcelFileDescriptor.open(loras.get(i).file, ParcelFileDescriptor.MODE_READ_ONLY);
                fds[i] = pfds[i].getFd();
                strengths[i] = loras.get(i).strength;
            }
            String lbl = n > 0 ? "构建 LoRA 加速缓存" : "构建加速缓存";
            emitCompile(cb, "lora_merge", 0, 1, lbl, startMs);
            String err = NativeCompiler.nativeCompileDitW8CacheFd(
                    rawPfd.getFd(),
                    w8File.getAbsolutePath(),
                    fds,
                    strengths,
                    makeStepListener(cb, "lora_merge", 0, 1, lbl, startMs));
            if (!err.isEmpty()) {
                throw new IOException("NPU W8 缓存构建失败：" + err);
            }
            FileOutputStream fos = new FileOutputStream(sigFile);
            try {
                fos.write(wantedSig.getBytes(StandardCharsets.UTF_8));
            } finally {
                fos.close();
            }
            emitCompile(cb, "lora_merge", 1, 1, "加速缓存就绪", startMs);
        } finally {
            if (rawPfd != null) {
                try {
                    rawPfd.close();
                } catch (Exception ignored) {
                }
            }
            for (int i = 0; i < n; i++) {
                if (pfds[i] != null) {
                    try {
                        pfds[i].close();
                    } catch (Exception ignored) {
                    }
                }
            }
        }
    }

    public void ensureDitLoraOverlay(
            String ckptId,
            String quant,
            String tier,
            List<LoraItem> loras,
            ProgressCb cb,
            AtomicBoolean cancel) throws Exception {
        if (loras == null || loras.isEmpty()) {
            return;
        }
        String q = normalizeQuant(quant);
        String t = normalizeTier(tier);
        int bypassRank = loraBypassRank();
        boolean useBypass = bypassRank > 0 && hasLoraBypassTemplate(q, t);
        String tplVer = templatesIndex != null ? templatesIndex.optString("version", "3.3.0") : "3.3.0";
        StringBuilder sigSb = new StringBuilder();
        sigSb.append(ckptId).append('|').append(q).append('|').append(t)
                .append('|').append(tplVer)
                .append('|').append(useBypass ? ("bypass_r" + bypassRank) : "merge");
        for (int i = 0; i < loras.size(); i++) {
            LoraItem li = loras.get(i);
            sigSb.append('|').append(li.name).append(':').append(li.file.length())
                    .append(':').append(li.file.lastModified()).append(':')
                    .append(String.format(Locale.US, "%.3f", li.strength));
        }
        String wantedSig = sigSb.toString();
        File sigFile = ditLoraSigFile(ckptId, q);
        if (sigFile.isFile()) {
            try {
                if (wantedSig.equals(readUtf8(sigFile).trim())) {
                    boolean allOk = true;
                    for (int i = 0; i < 5; i++) {
                        File f = ditLoraChunkFile(ckptId, q, i);
                        if (!f.isFile() || f.length() <= 1024) {
                            allOk = false;
                            break;
                        }
                    }
                    if (allOk) {
                        return;
                    }
                }
            } catch (Exception ignored) {
            }
        }
        NativeCompiler.nativeResetCancel();
        int n = loras.size();
        ParcelFileDescriptor[] pfds = new ParcelFileDescriptor[n];
        int[] fds = new int[n];
        float[] strengths = new float[n];
        long startMs = System.currentTimeMillis();
        try {
            for (int i = 0; i < n; i++) {
                pfds[i] = ParcelFileDescriptor.open(loras.get(i).file, ParcelFileDescriptor.MODE_READ_ONLY);
                fds[i] = pfds[i].getFd();
                strengths[i] = loras.get(i).strength;
            }
            boolean fallbackStatic = false;
            if (useBypass) {
                for (int i = 0; i < 5; i++) {
                    checkCancel(cancel);
                    int cnt = DIT_CHUNK_COUNTS[i];
                    int base = DIT_CHUNK_BASES[i];
                    File baseTpl = ensureTemplateExtracted("moss_c" + cnt + "_t" + t + "_" + q + ".at2t.gz");
                    File loraTpl = ensureTemplateExtracted("moss_c" + cnt + "_t" + t + "_" + q + "_lora_r" + bypassRank + ".at2t.gz");
                    File basePte = ditChunkFile(ckptId, q, i);
                    File outPte = ditLoraChunkFile(ckptId, q, i);
                    String lbl = "装配 LoRA 旁路分片 " + (i + 1) + "/5";
                    emitCompile(cb, "lora_merge", i, 5, lbl, startMs);
                    String err = NativeCompiler.nativeCompileDitLoraBypassFromPte(
                            basePte.getAbsolutePath(),
                            baseTpl.getAbsolutePath(),
                            loraTpl.getAbsolutePath(),
                            outPte.getAbsolutePath(),
                            base,
                            fds,
                            strengths,
                            makeStepListener(cb, "lora_merge", i, 5, lbl, startMs));
                    if (err.contains("BYPASS_RANK_EXCEEDED")) {
                        fallbackStatic = true;
                        break;
                    }
                    if (!err.isEmpty()) {
                        throw new IOException("LoRA 旁路装配失败：" + err);
                    }
                }
            }
            if (!useBypass || fallbackStatic) {
                if (fallbackStatic) {
                    wantedSig = wantedSig.replace("|bypass_r" + bypassRank + "|", "|merge|");
                }
                for (int i = 0; i < 5; i++) {
                    checkCancel(cancel);
                    int cnt = DIT_CHUNK_COUNTS[i];
                    int base = DIT_CHUNK_BASES[i];
                    File tpl = ensureTemplateExtracted("moss_c" + cnt + "_t" + t + "_" + q + ".at2t.gz");
                    File basePte = ditChunkFile(ckptId, q, i);
                    File outPte = ditLoraChunkFile(ckptId, q, i);
                    String lbl = "合并 LoRA 分片 " + (i + 1) + "/5";
                    emitCompile(cb, "lora_merge", i, 5, lbl, startMs);
                    String err = NativeCompiler.nativeCompileDitLoraFromPte(
                            basePte.getAbsolutePath(),
                            tpl.getAbsolutePath(),
                            outPte.getAbsolutePath(),
                            base,
                            fds,
                            strengths,
                            makeStepListener(cb, "lora_merge", i, 5, lbl, startMs));
                    if (!err.isEmpty()) {
                        throw new IOException("LoRA 合并失败：" + err);
                    }
                }
            }
            FileOutputStream fos = new FileOutputStream(sigFile);
            try {
                fos.write(wantedSig.getBytes(StandardCharsets.UTF_8));
                fos.getFD().sync();
            } finally {
                fos.close();
            }
        } finally {
            for (int i = 0; i < n; i++) {
                if (pfds[i] != null) {
                    try {
                        pfds[i].close();
                    } catch (Exception ignored) {
                    }
                }
            }
        }
    }

    public boolean tryRepackDitQuant(String ckptId, String srcQuant, String dstQuant, ProgressCb cb, AtomicBoolean cancel) throws Exception {
        String sq = normalizeQuant(srcQuant);
        String dq = normalizeQuant(dstQuant);
        if (sq.equals(dq)) {
            return true;
        }
        String tier;
        synchronized (this) {
            JSONObject ckpt = findCheckpointLocked(ckptId);
            if (ckpt == null || !isDitCompiledLocked(ckpt, sq)) {
                return false;
            }
            tier = ditTierLocked(ckpt, sq);
            if (tier.isEmpty()) {
                tier = currentTier();
            }
        }
        NativeCompiler.nativeResetCancel();
        long startMs = System.currentTimeMillis();
        copyFileSimple(ditStemFile(ckptId, sq), ditStemFile(ckptId, dq));
        copyFileSimple(ditHeadFile(ckptId, sq), ditHeadFile(ckptId, dq));
        for (int i = 0; i < 5; i++) {
            checkCancel(cancel);
            int cnt = DIT_CHUNK_COUNTS[i];
            File srcTpl = ensureTemplateExtracted("moss_c" + cnt + "_t" + tier + "_" + sq + ".at2t.gz");
            File dstTpl = ensureTemplateExtracted("moss_c" + cnt + "_t" + tier + "_" + dq + ".at2t.gz");
            String lbl = "无源转换内核分片 " + (i + 1) + "/5 (" + dq + ")";
            emitCompile(cb, "repack_quant", i, 5, lbl, startMs);
            String err = NativeCompiler.nativeRepackQuant(
                    ditChunkFile(ckptId, sq, i).getAbsolutePath(),
                    srcTpl.getAbsolutePath(),
                    dstTpl.getAbsolutePath(),
                    ditChunkFile(ckptId, dq, i).getAbsolutePath(),
                    makeStepListener(cb, "repack_quant", i, 5, lbl, startMs));
            if (!err.isEmpty()) {
                throw new IOException(err);
            }
        }
        synchronized (this) {
            JSONObject live = findCheckpointLocked(ckptId);
            if (live != null) {
                JSONObject tiers = live.optJSONObject("compiled_tiers");
                if (tiers == null) {
                    tiers = new JSONObject();
                }
                tiers.put(dq, tier);
                live.put("compiled_tiers", tiers);
                live.put("compiled_quant", dq);
                live.put("compiled_tier", tier);
                live.put("compiled_error", "");
                saveStateLocked();
            }
        }
        return true;
    }

    private static void copyFileSimple(File src, File dst) throws IOException {
        File tmp = new File(dst.getParentFile(), dst.getName() + ".part");
        FileInputStream fis = new FileInputStream(src);
        FileOutputStream fos = new FileOutputStream(tmp);
        byte[] buf = new byte[131072];
        try {
            int n;
            while ((n = fis.read(buf)) > 0) {
                fos.write(buf, 0, n);
            }
            fos.getFD().sync();
        } finally {
            fos.close();
            fis.close();
        }
        if (dst.exists()) {
            dst.delete();
        }
        if (!tmp.renameTo(dst)) {
            tmp.delete();
            throw new IOException("无法复制分片：" + dst.getName());
        }
    }

    public synchronized boolean hasDitStemHead(String ckptId, String quant) {
        File stem = ditStemFile(ckptId, quant);
        File head = ditHeadFile(ckptId, quant);
        return stem.isFile() && stem.length() > 1024 && head.isFile() && head.length() > 1024;
    }

    private boolean allDitChunksPresent(String ckptId, String quant) {
        for (int i = 0; i < 5; i++) {
            File c = ditChunkFile(ckptId, quant, i);
            if (!c.isFile() || c.length() <= 1024) {
                return false;
            }
        }
        return true;
    }

    public void ensureDitVulkanChunks(String ckptId, String quant, String tier, ProgressCb cb, AtomicBoolean cancel) throws Exception {
        String q = normalizeQuant(quant);
        String t = normalizeTier(tier);
        JSONObject ckptCopy;
        synchronized (this) {
            JSONObject ckpt = findCheckpointLocked(ckptId);
            if (ckpt == null) {
                throw new IOException("未找到指定的底座模型");
            }
            if (allDitChunksPresent(ckptId, q)) {
                return;
            }
            ckptCopy = new JSONObject(ckpt.toString());
        }
        NativeCompiler.nativeResetCancel();
        long startMs = System.currentTimeMillis();
        boolean hasCr = ckptCopy.optBoolean("has_cr_override", false);
        boolean forceCr = ckptCopy.optBoolean("force_cr", false);
        int crGs = ckptCopy.optInt("cr_gs_override", 256);
        String pfx = ckptCopy.optString("prefix", "");
        ParcelFileDescriptor pfd = openSourcePfd(ckptCopy);
        try {
            for (int i = 0; i < 5; i++) {
                checkCancel(cancel);
                File chunk = ditChunkFile(ckptId, q, i);
                if (chunk.isFile() && chunk.length() > 1024) {
                    continue;
                }
                int cnt = DIT_CHUNK_COUNTS[i];
                int base = DIT_CHUNK_BASES[i];
                File cTpl = ensureTemplateExtracted("moss_c" + cnt + "_t" + t + "_" + q + ".at2t.gz");
                String lbl = "按需补编 Vulkan DiT 分片 " + (i + 1) + "/5";
                emitCompile(cb, "compile", i, 5, lbl, startMs);
                String err = NativeCompiler.nativeCompilePteFd(
                        pfd.getFd(), cTpl.getAbsolutePath(), chunk.getAbsolutePath(),
                        base, pfx, hasCr, forceCr, crGs,
                        makeStepListener(cb, "compile", i, 5, lbl, startMs));
                if (!err.isEmpty()) {
                    throw new IOException(err);
                }
            }
        } finally {
            pfd.close();
        }
    }

    public void ensureDitTier(String ckptId, String quant, String targetTier, ProgressCb cb, AtomicBoolean cancel) throws Exception {
        ensureDitTier(ckptId, quant, targetTier, cb, cancel, true);
    }

    public void ensureDitTier(String ckptId, String quant, String targetTier, ProgressCb cb, AtomicBoolean cancel, boolean repackChunks) throws Exception {
        String q = normalizeQuant(quant);
        String dstTier = normalizeTier(targetTier);
        String srcTier;
        boolean needHeadUpgrade;
        boolean missingChunks;
        synchronized (this) {
            JSONObject ckpt = findCheckpointLocked(ckptId);
            if (ckpt == null) {
                throw new IOException("未找到指定的底座模型");
            }
            boolean stemHead = hasDitStemHead(ckptId, q);
            if (!isDitCompiledLocked(ckpt, q) && !(repackChunks && stemHead)) {
                throw new IOException("当前底座模型尚未针对 " + q + " 内核完成本地预编译，请先在「模型准备」里预编译该内核");
            }
            missingChunks = repackChunks && !allDitChunksPresent(ckptId, q);
            srcTier = ditTierLocked(ckpt, q);
            if (srcTier.isEmpty()) {
                throw new IOException("无法确认 " + q + " 内核已编译分片的分辨率档位，请重新预编译该内核");
            }
            String curTplVer = templatesIndex != null ? templatesIndex.optString("version", "3.1.1") : "3.1.1";
            needHeadUpgrade = ckpt.optInt("head_hw_cap", 4224) < 16384
                    || !curTplVer.equals(ckpt.optString("head_tpl_ver", ""));
            if (!needHeadUpgrade && (!repackChunks || (dstTier.equals(srcTier) && !missingChunks))) {
                return;
            }
        }
        NativeCompiler.nativeResetCancel();
        long startMs = System.currentTimeMillis();
        if (needHeadUpgrade) {
            checkCancel(cancel);
            File headTpl = ensureTemplateExtracted("moss_head_dyn_fp32.at2t.gz");
            File headPte = ditHeadFile(ckptId, q);
            File headNext = new File(headPte.getParentFile(), headPte.getName() + ".repack");
            String hErr = NativeCompiler.nativeRepackDit(
                    headPte.getAbsolutePath(), headTpl.getAbsolutePath(), headTpl.getAbsolutePath(),
                    headNext.getAbsolutePath(), null);
            if (!hErr.isEmpty()) {
                headNext.delete();
                throw new IOException(hErr);
            }
            if (headPte.exists()) {
                headPte.delete();
            }
            if (!headNext.renameTo(headPte)) {
                headNext.delete();
                throw new IOException("升级输出头模板重命名失败：" + headPte.getName());
            }
            synchronized (this) {
                JSONObject live = findCheckpointLocked(ckptId);
                if (live != null) {
                    live.put("head_hw_cap", 16384);
                    live.put("head_tpl_ver", templatesIndex != null ? templatesIndex.optString("version", "3.1.1") : "3.1.1");
                    saveStateLocked();
                }
            }
        }
        if (!repackChunks || dstTier.equals(srcTier)) {
            if (missingChunks) {
                ensureDitVulkanChunks(ckptId, q, srcTier, cb, cancel);
            }
            return;
        }
        if (missingChunks) {
            ensureDitVulkanChunks(ckptId, q, srcTier, cb, cancel);
        }
        for (int i = 0; i < 5; i++) {
            checkCancel(cancel);
            int cnt = DIT_CHUNK_COUNTS[i];
            File srcTpl = ensureTemplateExtracted("moss_c" + cnt + "_t" + srcTier + "_" + q + ".at2t.gz");
            File dstTpl = ensureTemplateExtracted("moss_c" + cnt + "_t" + dstTier + "_" + q + ".at2t.gz");
            File pte = ditChunkFile(ckptId, q, i);
            File next = new File(pte.getParentFile(), pte.getName() + ".repack");
            String lbl = "正在切换分辨率分片 " + (i + 1) + "/5 (" + dstTier + ")";
            emitCompile(cb, "repack", i, 5, lbl, startMs);
            String err = NativeCompiler.nativeRepackDit(
                    pte.getAbsolutePath(), srcTpl.getAbsolutePath(), dstTpl.getAbsolutePath(), next.getAbsolutePath(),
                    makeStepListener(cb, "repack", i, 5, lbl, startMs));
            if (!err.isEmpty()) {
                next.delete();
                throw new IOException(err);
            }
            if (pte.exists()) {
                pte.delete();
            }
            if (!next.renameTo(pte)) {
                next.delete();
                throw new IOException("切换分辨率重命名失败：" + pte.getName());
            }
        }
        synchronized (this) {
            JSONObject live = findCheckpointLocked(ckptId);
            if (live != null) {
                JSONObject tiers = live.optJSONObject("compiled_tiers");
                if (tiers == null) {
                    tiers = new JSONObject();
                }
                tiers.put(q, dstTier);
                live.put("compiled_tiers", tiers);
                if (q.equals(normalizeQuant(live.optString("compiled_quant", "")))) {
                    live.put("compiled_tier", dstTier);
                }
                saveStateLocked();
            }
        }
    }

    private static HttpURLConnection openFollowRedirects(String urlStr, long existingBytes) throws IOException {
        String current = urlStr;
        for (int hop = 0; hop < 6; hop++) {
            HttpURLConnection conn = (HttpURLConnection) new URL(current).openConnection();
            conn.setConnectTimeout(30000);
            conn.setReadTimeout(60000);
            conn.setInstanceFollowRedirects(false);
            if (existingBytes > 0L) {
                conn.setRequestProperty("Range", "bytes=" + existingBytes + "-");
            }
            int code = conn.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String loc = conn.getHeaderField("Location");
                conn.disconnect();
                if (loc == null || loc.trim().isEmpty()) {
                    throw new IOException("下载重定向缺少 Location 头");
                }
                current = new URL(new URL(current), loc.trim()).toString();
                continue;
            }
            return conn;
        }
        throw new IOException("下载重定向次数过多");
    }

    public void downloadMissingOfficial(ProgressCb cb, AtomicBoolean cancel) throws Exception {
        downloadMissingOfficial(currentQuant(), currentTier(), cb, cancel);
    }

    public void downloadMissingOfficial(String quant, String tier, ProgressCb cb, AtomicBoolean cancel) throws Exception {
        final String q = normalizeQuant(quant);
        final String t = normalizeTier(tier);
        List<OfficialEntry> queue = new ArrayList<OfficialEntry>();
        long totalBytes = 0L;
        synchronized (this) {
            for (OfficialEntry e : officialEntries) {
                if (isRoleReady(e.role, q) || isRoleBound(e.role, q)) {
                    continue;
                }
                queue.add(e);
                totalBytes += e.sizeBytes;
            }
        }
        if (queue.isEmpty()) {
            compileMissingOrDirty(q, t, cb, cancel, true);
            return;
        }
        NativeCompiler.nativeResetCancel();
        long startMs = System.currentTimeMillis();
        long doneGlobal = 0L;
        for (int i = 0; i < queue.size(); i++) {
            checkCancel(cancel);
            OfficialEntry e = queue.get(i);
            File dst = "tokenizer".equals(e.role) ? tokenizerFile() : new File(rawDir, safeName(e.file));
            File part = new File(dst.getParentFile(), dst.getName() + ".part");
            long existing = part.isFile() ? part.length() : 0L;
            long remaining = e.sizeBytes > existing ? (e.sizeBytes - existing) : e.sizeBytes;
            long free = freeBytes();
            if (free > 0 && remaining > 0 && free < remaining + 512L * 1024L * 1024L) {
                throw new IOException("内部存储空间不足，下载 " + e.label + " 约需 " + (remaining / (1024L * 1024L)) + " MB，当前可用 " + (free / (1024L * 1024L)) + " MB");
            }
            HttpURLConnection conn = openFollowRedirects(e.url, existing);
            int code = conn.getResponseCode();
            if (code == 416) {
                part.delete();
                existing = 0L;
                conn.disconnect();
                conn = openFollowRedirects(e.url, 0L);
                code = conn.getResponseCode();
            }
            if (code != 200 && code != 206) {
                conn.disconnect();
                throw new IOException("下载 " + e.label + " 失败（HTTP " + code + "）");
            }
            boolean append = (code == 206 && existing > 0);
            long curDone = append ? existing : 0L;
            long expected = e.sizeBytes > 0 ? e.sizeBytes : (conn.getContentLengthLong() + curDone);
            InputStream in = conn.getInputStream();
            FileOutputStream fos = new FileOutputStream(part, append);
            byte[] buf = new byte[65536];
            long lastReport = 0L;
            try {
                int n;
                while ((n = in.read(buf)) >= 0) {
                    checkCancel(cancel);
                    if (n > 0) {
                        fos.write(buf, 0, n);
                        curDone += n;
                        long now = System.currentTimeMillis();
                        if (cb != null && (now - lastReport >= 250L || curDone >= expected)) {
                            lastReport = now;
                            long overall = doneGlobal + curDone;
                            int pct = totalBytes > 0 ? (int) Math.min(99L, (overall * 100L) / totalBytes) : 0;
                            long elapsedMs = Math.max(1000L, now - startMs);
                            long eta = overall > 0 && totalBytes > overall
                                    ? ((totalBytes - overall) * elapsedMs) / (overall * 1000L) : 0L;
                            String msg = "(" + (i + 1) + "/" + queue.size() + ") " + e.label + " "
                                    + (curDone / (1024L * 1024L)) + "/" + (expected / (1024L * 1024L)) + " MB";
                            cb.onProgress("download", "downloading", pct, msg, eta);
                        }
                    }
                }
                fos.getFD().sync();
            } finally {
                fos.close();
                in.close();
                conn.disconnect();
            }
            if (e.sizeBytes > 0 && part.length() != e.sizeBytes) {
                part.delete();
                throw new IOException("下载体积不匹配：" + e.file);
            }
            if (cb != null) {
                cb.onProgress("download", "verify", 99, "正在校验 SHA-256：" + e.file, 0L);
            }
            String sha;
            ParcelFileDescriptor pfd = ParcelFileDescriptor.open(part, ParcelFileDescriptor.MODE_READ_ONLY);
            try {
                sha = NativeCompiler.nativeSha256Fd(pfd.getFd(), null);
            } finally {
                pfd.close();
            }
            if (sha == null || sha.startsWith("ERR:") || (!e.sha256.isEmpty() && !sha.equals(e.sha256))) {
                part.delete();
                throw new IOException("下载文件 SHA-256 校验失败：" + e.file);
            }
            if (dst.exists()) {
                dst.delete();
            }
            if (!part.renameTo(dst)) {
                part.delete();
                throw new IOException("无法写入目标文件：" + e.file);
            }
            if ("tokenizer".equals(e.role)) {
                synchronized (this) {
                    JSONObject tok = new JSONObject();
                    tok.put("display_name", e.file);
                    tok.put("size_bytes", dst.length());
                    tok.put("sha256", sha);
                    tok.put("compiled_ok", true);
                    state.getJSONObject("sources").put("tokenizer", tok);
                    saveStateLocked();
                }
            } else {
                ParcelFileDescriptor rpfd = ParcelFileDescriptor.open(dst, ParcelFileDescriptor.MODE_READ_ONLY);
                String insp;
                try {
                    insp = NativeCompiler.nativeInspectFd(rpfd.getFd(), e.file, dst.length());
                } finally {
                    rpfd.close();
                }
                JSONObject info = new JSONObject(insp);
                if (!info.optBoolean("ok", false)) {
                    throw new IOException(info.optString("error", "模型校验失败"));
                }
                String role = info.optString("role", "unsupported");
                if (!e.role.equals(role) && !"moss_aio".equals(role)) {
                    throw new IOException("下载的 " + e.file + " 未被识别为 " + e.label + "（识别结果：" + role + "）");
                }
                boolean risk = info.optBoolean("unmarked_convrot_risk", false);
                boolean forceCr = risk && e.file.toLowerCase(Locale.US).contains("convrot");
                JSONObject reg = registerInspectedSource("", dst.getName(), e.file, dst.length(), info, risk, forceCr, 256);
                if (!reg.optBoolean("ok", false)) {
                    throw new IOException(reg.optString("error", "模型登记失败"));
                }
                synchronized (this) {
                    if (!isRoleBound(e.role, q)) {
                        throw new IOException("下载的 " + e.file + " 未能登记为 " + e.label);
                    }
                }
                compileMissingOrDirty(q, t, cb, cancel, false);
                if (dst.isFile() && isRoleReady(e.role, q)) {
                    dst.delete();
                }
            }
            doneGlobal += e.sizeBytes > 0 ? e.sizeBytes : dst.length();
        }
        compileMissingOrDirty(q, t, cb, cancel, true);
    }

    private static NativeCompiler.ProgressListener makeStepListener(
            final ProgressCb cb,
            final String mode,
            final int doneSteps,
            final int totalSteps,
            final String label,
            final long startMs) {
        return new NativeCompiler.ProgressListener() {
            private long lastTs = 0L;

            @Override
            public void onProgress(long done, long total, String message) {
                if (cb == null) {
                    return;
                }
                long now = System.currentTimeMillis();
                if (now - lastTs < 250L && done < total) {
                    return;
                }
                lastTs = now;
                double frac = total > 0 ? ((double) done / (double) total) : 0.0;
                double overall = (doneSteps + frac) / Math.max(1, totalSteps);
                int pct = (int) Math.min(99, Math.round(overall * 100.0));
                long elapsedSec = Math.max(1L, (now - startMs) / 1000L);
                long eta = overall > 0.02 ? Math.max(0L, Math.round(elapsedSec * (1.0 - overall) / overall)) : 0L;
                String detail = "正在预编译：" + label + " (" + done + "/" + total + ")";
                cb.onProgress(mode, "compiling", pct, detail, eta);
            }
        };
    }

    private static void emitCompile(ProgressCb cb, String phase, int done, int total, String detail, long startMs) {
        if (cb == null) {
            return;
        }
        double overall = (double) done / Math.max(1, total);
        int pct = (int) Math.min(99, Math.round(overall * 100.0));
        long elapsedSec = Math.max(1L, (System.currentTimeMillis() - startMs) / 1000L);
        long eta = overall > 0.05 ? Math.max(0L, Math.round(elapsedSec * (1.0 - overall) / overall)) : 0L;
        cb.onProgress("compile", phase, pct, detail, eta);
    }

    private static void checkCancel(AtomicBoolean cancel) throws InterruptedException {
        if (cancel != null && cancel.get()) {
            throw new InterruptedException("已取消");
        }
    }

    private long freeBytes() {
        try {
            StatFs sf = new StatFs(rootDir.getAbsolutePath());
            return sf.getAvailableBytes();
        } catch (Exception e) {
            return -1L;
        }
    }

    private static long dirBytes(File dir) {
        long sum = 0L;
        File[] list = dir.listFiles();
        if (list == null) {
            return 0L;
        }
        for (File f : list) {
            if (f.isDirectory()) {
                sum += dirBytes(f);
            } else {
                sum += f.length();
            }
        }
        return sum;
    }

    private static void deleteRecursive(File target) {
        if (target == null || !target.exists()) {
            return;
        }
        if (target.isDirectory()) {
            File[] kids = target.listFiles();
            if (kids != null) {
                for (File k : kids) {
                    deleteRecursive(k);
                }
            }
        }
        target.delete();
    }

    private static String sanitizeId(String raw) {
        String s = raw.toLowerCase(Locale.US).replace(".safetensors", "");
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length() && sb.length() < 32; i++) {
            char c = s.charAt(i);
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_') {
                sb.append(c);
            } else if (c == ' ' || c == '.') {
                sb.append('-');
            }
        }
        return sb.toString();
    }

    private String readAssetText(String path) throws IOException {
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
        return new String(out.toByteArray(), StandardCharsets.UTF_8);
    }

    public static float[][] loadVaeBn(File file) throws IOException {
        byte[] raw = readBytes(file);
        if (raw.length < 1024) {
            throw new IOException("vae_bn.bin 长度异常：" + raw.length);
        }
        ByteBuffer bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        float[] mean = new float[128];
        float[] var = new float[128];
        for (int i = 0; i < 128; i++) {
            mean[i] = bb.getFloat();
        }
        for (int i = 0; i < 128; i++) {
            var[i] = bb.getFloat();
        }
        return new float[][]{mean, var};
    }

    public static String readUtf8(File file) throws IOException {
        return new String(readBytes(file), StandardCharsets.UTF_8);
    }

    public static byte[] readBytes(File file) throws IOException {
        FileInputStream fis = new FileInputStream(file);
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[16384];
        try {
            int n;
            while ((n = fis.read(buf)) >= 0) {
                out.write(buf, 0, n);
            }
        } finally {
            fis.close();
        }
        return out.toByteArray();
    }
}
