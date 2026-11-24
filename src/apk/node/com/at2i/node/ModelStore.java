package com.at2i.node;

import android.content.Context;
import android.content.SharedPreferences;
import android.util.Log;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.security.MessageDigest;

public class ModelStore {

    public static final String TAG = "at2i";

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

    public File out() {
        File dir = new File(root(), "out");
        if (!dir.isDirectory() && !dir.mkdirs()) {
            Log.e(TAG, "could not make " + dir);
        }
        return dir;
    }

    public File openclVendors() {
        File dir = new File(root(), "ocl");
        if (!dir.isDirectory() && !dir.mkdirs()) {
            Log.e(TAG, "could not make " + dir);
        }
        return dir;
    }

    public void ensureOpenclDriver() {
        File target = new File(openclVendors(), "libOpenCL_adreno.so");
        if (target.isFile()) {
            return;
        }
        File source = new File("/vendor/lib64/libOpenCL_adreno.so");
        if (!source.isFile()) {
            Log.e(TAG, "the adreno opencl driver is not on this device");
            return;
        }
        try {
            java.io.InputStream input = new java.io.FileInputStream(source);
            java.io.FileOutputStream output = new java.io.FileOutputStream(target);
            byte[] buffer = new byte[65536];
            int read;
            while ((read = input.read(buffer)) > 0) {
                output.write(buffer, 0, read);
            }
            output.close();
            input.close();
            target.setReadable(true, false);
            Log.i(TAG, "the adreno opencl driver was copied to " + target);
        } catch (Exception error) {
            Log.e(TAG, "the adreno opencl driver could not be copied", error);
        }
    }

    public void writeOpenclRegistry() {
        try {
            File file = new File(openclVendors(), "adreno.icd");
            java.io.PrintWriter writer = new java.io.PrintWriter(file, "UTF-8");
            writer.println("libOpenCL_adreno.so");
            writer.close();
            File absolute = new File(openclVendors(), "adreno-abs.icd");
            java.io.PrintWriter second = new java.io.PrintWriter(absolute, "UTF-8");
            second.println(new File(openclVendors(), "libOpenCL_adreno.so").getAbsolutePath());
            second.close();
        } catch (Exception error) {
            Log.e(TAG, "the opencl registry could not be written", error);
        }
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

    public File checkpointQ8() {
        return new File(models(), "v1-5-pruned_Q8_0.gguf");
    }

    public File checkpointQ4() {
        return new File(models(), "stable-diffusion-v1-5-Q4_0.gguf");
    }

    public File checkpoint() {
        if ("sd15q8".equals(model())) {
            return checkpointQ8();
        }
        return checkpointQ4();
    }

    public static final String[] MODELS = {"moss", "sd15", "sd15q8"};

    public static final String[] QUALITIES = {"quick", "good", "fine"};

    public String quality() {
        return getPreferences().getString("quality", "good");
    }

    public void setQuality(String quality) {
        getPreferences().edit().putString("quality", quality).apply();
    }

    public String nextQuality() {
        int at = 0;
        for (int i = 0; i < QUALITIES.length; i++) {
            if (QUALITIES[i].equals(quality())) {
                at = i;
            }
        }
        return QUALITIES[(at + 1) % QUALITIES.length];
    }

    public String qualityName() {
        String model = model();
        int steps = stepsFor(model);
        int side = sideFor(model);
        int seconds = secondsFor(model, steps, side);
        String label = "quick".equals(quality()) ? "快" : ("good".equals(quality()) ? "好" : "精细");
        if (seconds < 90) {
            return label + "（" + side + " px，" + steps + " 步，约 " + seconds + " 秒）";
        }
        return label + "（" + side + " px，" + steps + " 步，约 " + ((seconds + 59) / 60) + " 分）";
    }

    private boolean quick() {
        return "quick".equals(quality());
    }

    private boolean fine() {
        return "fine".equals(quality());
    }

    private int secondsFor(String model, int steps, int side) {
        if ("moss".equals(model)) {
            if (fine()) {
                return 1015;
            }
            return side >= 512 ? 592 : 175;
        }
        if (fine()) {
            return 88;
        }
        return side >= 512 ? 41 : 7;
    }

    public int stepsFor(String model) {
        if (fine()) {
            return 25;
        }
        if ("moss".equals(model)) {
            return 4;
        }
        return quick() ? 2 : 4;
    }

    public int sideFor(String model) {
        if (fine()) {
            return 256;
        }
        return quick() ? 256 : 512;
    }

    public String nextModel() {
        int at = 0;
        for (int i = 0; i < MODELS.length; i++) {
            if (MODELS[i].equals(model())) {
                at = i;
            }
        }
        return MODELS[(at + 1) % MODELS.length];
    }

    public String modelName() {
        if ("moss".equals(model())) {
            return "MOSS";
        }
        if ("sd15q8".equals(model())) {
            return "SD1.5-Q8";
        }
        return "SD1.5";
    }

    public File vae() {
        return new File(models(), "diffusion_pytorch_model.safetensors");
    }

    public String model() {
        return getPreferences().getString("model", "moss");
    }

    public void setModel(String model) {
        getPreferences().edit().putString("model", model).apply();
    }

    public String backend() {
        return getPreferences().getString("backend", "cpu");
    }

    public void setBackend(String backend) {
        getPreferences().edit().putString("backend", backend).apply();
    }

    public static final String[] BACKENDS = {"cpu", "Vulkan0", "OpenCL0"};

    public String nextBackend() {
        int at = 0;
        for (int i = 0; i < BACKENDS.length; i++) {
            if (BACKENDS[i].equals(backend())) {
                at = i;
            }
        }
        return BACKENDS[(at + 1) % BACKENDS.length];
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

    public File loraDir() {
        return new File(root(), "loras");
    }

    public File lora() {
        File dir = new File(models(), "loras");
        if (!dir.isDirectory() && !dir.mkdirs()) {
            Log.e(TAG, "could not make " + dir);
        }
        return new File(dir, "lcm-lora-sdv1-5.safetensors");
    }

    public boolean ready() {
        if ("moss".equals(model())) {
            return mossReady() && binary().isFile();
        }
        return checkpoint().isFile() && vae().isFile() && binary().isFile();
    }

    public boolean mossReady() {
        return moss().isFile() && textEncoder().isFile() && mossVae().isFile();
    }

    public String missing() {
        StringBuilder gaps = new StringBuilder();
        if ("moss".equals(model())) {
            if (!moss().isFile()) {
                gaps.append(moss().getName()).append(' ');
            }
            if (!textEncoder().isFile()) {
                gaps.append(textEncoder().getName()).append(' ');
            }
            if (!mossVae().isFile()) {
                gaps.append(mossVae().getName()).append(' ');
            }
        } else {
            if (!checkpoint().isFile()) {
                gaps.append(checkpoint().getName()).append(' ');
            }
            if (!vae().isFile()) {
                gaps.append(vae().getName()).append(' ');
            }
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
        HttpURLConnection connection = (HttpURLConnection) new URL(url).openConnection();
        connection.setConnectTimeout(30000);
        connection.setReadTimeout(60000);
        connection.setInstanceFollowRedirects(true);
        long total = connection.getContentLengthLong();
        InputStream input = connection.getInputStream();
        OutputStream output = new FileOutputStream(part);
        byte[] buffer = new byte[65536];
        long done = 0;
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
