package com.at2i.nodevk;

import android.content.Context;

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
import java.util.List;

public final class ModelPack {

    public static final class FileEntry {
        public final String name;
        public final String file;
        public final long bytes;
        public final String sha256;
        public final String url;
        public final boolean skipOnUncond;

        FileEntry(String name, String file, long bytes, String sha256, String url, boolean skipOnUncond) {
            this.name = name;
            this.file = file;
            this.bytes = bytes;
            this.sha256 = sha256 == null ? "" : sha256.trim().toLowerCase();
            this.url = url == null ? "" : url.trim();
            this.skipOnUncond = skipOnUncond;
        }
    }

    public static final class Manifest {
        public final String id;
        public final String name;
        public final String quant;
        public final int width;
        public final int height;
        public final int textLen;
        public final int latentChannels;
        public final int dim;
        public final int headDim;
        public final int teHidden;
        public final int teConvrotGs;
        public final int vaeTileUnp;
        public final int vaeStrideUnp;
        public final int vaeTilePx;
        public final int vaeOverlapPx;
        public final float vaeBnEps;
        public final int defaultSteps;
        public final float defaultCfg;
        public final float shift;
        public final float trainingShift;
        public final int numTrainTimesteps;
        public final FileEntry tokenizer;
        public final FileEntry teEmbed;
        public final List<FileEntry> teChunks;
        public final FileEntry ditStem;
        public final List<FileEntry> ditChunks;
        public final FileEntry ditHead;
        public final FileEntry vaeTile;
        public final FileEntry vaeBn;
        public final List<FileEntry> allFiles;

        Manifest(JSONObject o) throws Exception {
            this.id = o.getString("id");
            this.name = o.optString("name", this.id);
            this.quant = o.optString("quant", "int4_wo_g128");
            this.width = o.getInt("width");
            this.height = o.getInt("height");
            this.textLen = o.getInt("text_len");
            this.latentChannels = o.optInt("latent_channels", 128);
            this.dim = o.optInt("dim", 3072);
            this.headDim = o.optInt("head_dim", 128);
            this.teHidden = o.optInt("te_hidden", 4096);
            this.teConvrotGs = o.optInt("te_convrot_gs", 256);
            this.vaeTileUnp = o.optInt("vae_tile_unp", 32);
            this.vaeStrideUnp = o.optInt("vae_stride_unp", 16);
            this.vaeTilePx = o.optInt("vae_tile_px", 256);
            this.vaeOverlapPx = o.optInt("vae_overlap_px", 128);
            this.vaeBnEps = (float) o.optDouble("vae_bn_eps", 1e-4);
            this.defaultSteps = o.optInt("default_steps", 12);
            this.defaultCfg = (float) o.optDouble("default_cfg", 3.0);
            this.shift = (float) o.optDouble("shift", 5.0);
            this.trainingShift = (float) o.optDouble("training_shift", 1.0);
            this.numTrainTimesteps = o.optInt("num_train_timesteps", 1000);
            this.tokenizer = parseEntry(o.getJSONObject("tokenizer"), "tokenizer");
            this.teEmbed = parseEntry(o.getJSONObject("te_embed"), "te_embed");
            this.teChunks = parseList(o.getJSONArray("te_chunks"));
            this.ditStem = parseEntry(o.getJSONObject("dit_stem"), "moss_stem");
            this.ditChunks = parseList(o.getJSONArray("dit_chunks"));
            this.ditHead = parseEntry(o.getJSONObject("dit_head"), "moss_head");
            this.vaeTile = parseEntry(o.getJSONObject("vae_tile"), "flux2_vae");
            this.vaeBn = parseEntry(o.getJSONObject("vae_bn"), "vae_bn");
            List<FileEntry> all = new ArrayList<>();
            all.add(tokenizer);
            all.add(teEmbed);
            all.addAll(teChunks);
            all.add(ditStem);
            all.addAll(ditChunks);
            all.add(ditHead);
            all.add(vaeTile);
            all.add(vaeBn);
            this.allFiles = all;
        }
    }

    public interface Progress {
        void onFile(int index, int total, String name, long done, long expected);
    }

    private final Context context;

    public ModelPack(Context context) {
        this.context = context;
    }

    public File rootDir() {
        File ext = context.getExternalFilesDir("models");
        File dir = ext != null ? ext : new File(context.getFilesDir(), "models");
        if (!dir.exists()) {
            dir.mkdirs();
        }
        return dir;
    }

    public File galleryDir() {
        File dir = new File(context.getFilesDir(), "gallery");
        if (!dir.exists()) {
            dir.mkdirs();
        }
        return dir;
    }

    public File manifestFile() {
        return new File(rootDir(), "vk_manifest.json");
    }

    public File fileFor(FileEntry entry) {
        return new File(rootDir(), entry.file);
    }

    public Manifest loadManifest() throws Exception {
        File mf = manifestFile();
        if (!mf.isFile()) {
            return null;
        }
        return new Manifest(new JSONObject(readUtf8(mf)));
    }

    public void saveManifestText(String jsonText) throws Exception {
        new Manifest(new JSONObject(jsonText));
        File tmp = new File(rootDir(), "vk_manifest.json.tmp");
        FileOutputStream fos = new FileOutputStream(tmp);
        fos.write(jsonText.getBytes(StandardCharsets.UTF_8));
        fos.close();
        File dst = manifestFile();
        if (dst.exists()) {
            dst.delete();
        }
        if (!tmp.renameTo(dst)) {
            throw new IOException("Cannot write vk_manifest.json");
        }
    }

    public List<String> missingFiles(Manifest m) {
        List<String> miss = new ArrayList<>();
        if (m == null) {
            miss.add("vk_manifest.json");
            return miss;
        }
        for (FileEntry e : m.allFiles) {
            File f = fileFor(e);
            if (!f.isFile() || (e.bytes > 0 && f.length() != e.bytes)) {
                miss.add(e.file);
            }
        }
        return miss;
    }

    public boolean verifyAllSha256(Manifest m) throws Exception {
        if (m == null) {
            return false;
        }
        for (FileEntry e : m.allFiles) {
            File f = fileFor(e);
            if (!f.isFile()) {
                return false;
            }
            if (e.bytes > 0 && f.length() != e.bytes) {
                return false;
            }
            if (!e.sha256.isEmpty() && !sha256Hex(f).equals(e.sha256)) {
                return false;
            }
        }
        return true;
    }

    public void verifyEntrySha256(FileEntry e) throws Exception {
        File f = fileFor(e);
        if (!f.isFile()) {
            throw new IOException("Missing file: " + e.file);
        }
        if (e.bytes > 0 && f.length() != e.bytes) {
            throw new IOException("Size mismatch for " + e.file + ": got " + f.length() + " expected " + e.bytes);
        }
        if (!e.sha256.isEmpty()) {
            String got = sha256Hex(f);
            if (!got.equals(e.sha256)) {
                throw new IOException("SHA-256 mismatch for " + e.file);
            }
        }
    }

    public void downloadAll(Manifest m, Progress progress) throws Exception {
        int total = m.allFiles.size();
        for (int i = 0; i < total; i++) {
            FileEntry e = m.allFiles.get(i);
            File dst = fileFor(e);
            if (dst.isFile() && (e.bytes <= 0 || dst.length() == e.bytes)) {
                if (e.sha256.isEmpty() || sha256Hex(dst).equals(e.sha256)) {
                    if (progress != null) {
                        progress.onFile(i, total, e.file, dst.length(), Math.max(e.bytes, dst.length()));
                    }
                    continue;
                }
                dst.delete();
            }
            if (e.url.isEmpty()) {
                throw new IOException("Missing local file without download URL: " + e.file);
            }
            downloadOne(e, dst, i, total, progress);
        }
    }

    private void downloadOne(FileEntry e, File dst, int idx, int total, Progress progress) throws Exception {
        File part = new File(dst.getParentFile(), dst.getName() + ".part");
        long existing = part.isFile() ? part.length() : 0L;
        HttpURLConnection conn = (HttpURLConnection) new URL(e.url).openConnection();
        conn.setConnectTimeout(30000);
        conn.setReadTimeout(60000);
        conn.setInstanceFollowRedirects(true);
        if (existing > 0) {
            conn.setRequestProperty("Range", "bytes=" + existing + "-");
        }
        int code = conn.getResponseCode();
        if (code == 416) {
            part.delete();
            existing = 0;
            conn.disconnect();
            conn = (HttpURLConnection) new URL(e.url).openConnection();
            conn.setConnectTimeout(30000);
            conn.setReadTimeout(60000);
            conn.setInstanceFollowRedirects(true);
            code = conn.getResponseCode();
        }
        if (code != 200 && code != 206) {
            conn.disconnect();
            throw new IOException("HTTP " + code + " downloading " + e.file);
        }
        boolean append = (code == 206 && existing > 0);
        long done = append ? existing : 0L;
        long expected = e.bytes > 0 ? e.bytes : (conn.getContentLengthLong() + done);
        InputStream in = conn.getInputStream();
        FileOutputStream fos = new FileOutputStream(part, append);
        byte[] buf = new byte[65536];
        try {
            int n;
            while ((n = in.read(buf)) >= 0) {
                fos.write(buf, 0, n);
                done += n;
                if (progress != null) {
                    progress.onFile(idx, total, e.file, done, expected);
                }
            }
        } finally {
            fos.close();
            in.close();
            conn.disconnect();
        }
        if (e.bytes > 0 && part.length() != e.bytes) {
            part.delete();
            throw new IOException("Downloaded size mismatch for " + e.file);
        }
        if (!e.sha256.isEmpty()) {
            String got = sha256Hex(part);
            if (!got.equals(e.sha256)) {
                part.delete();
                throw new IOException("Downloaded SHA-256 mismatch for " + e.file);
            }
        }
        if (dst.exists()) {
            dst.delete();
        }
        if (!part.renameTo(dst)) {
            throw new IOException("Cannot finalize " + e.file);
        }
    }

    public static float[][] loadVaeBn(File file) throws IOException {
        byte[] raw = readBytes(file);
        if (raw.length < 1024) {
            throw new IOException("vae_bn.bin too short: " + raw.length);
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

    public static String sha256Hex(File file) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        FileInputStream fis = new FileInputStream(file);
        byte[] buf = new byte[65536];
        try {
            int n;
            while ((n = fis.read(buf)) >= 0) {
                if (n > 0) {
                    md.update(buf, 0, n);
                }
            }
        } finally {
            fis.close();
        }
        byte[] dig = md.digest();
        char[] hex = new char[dig.length * 2];
        final char[] chars = "0123456789abcdef".toCharArray();
        for (int i = 0; i < dig.length; i++) {
            int v = dig[i] & 0xFF;
            hex[i * 2] = chars[v >>> 4];
            hex[i * 2 + 1] = chars[v & 0x0F];
        }
        return new String(hex);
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

    private static FileEntry parseEntry(JSONObject o, String fallbackName) throws Exception {
        return new FileEntry(
                o.optString("name", fallbackName),
                o.getString("file"),
                o.optLong("bytes", 0L),
                o.optString("sha256", ""),
                o.optString("url", ""),
                o.optBoolean("skip_on_uncond", false));
    }

    private static List<FileEntry> parseList(JSONArray arr) throws Exception {
        List<FileEntry> list = new ArrayList<>(arr.length());
        for (int i = 0; i < arr.length(); i++) {
            list.add(parseEntry(arr.getJSONObject(i), "chunk_" + i));
        }
        return list;
    }
}
