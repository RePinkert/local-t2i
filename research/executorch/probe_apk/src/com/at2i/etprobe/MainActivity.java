package com.at2i.etprobe;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;
import org.pytorch.executorch.DType;
import org.pytorch.executorch.EValue;
import org.pytorch.executorch.Module;
import org.pytorch.executorch.Tensor;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.ShortBuffer;
import java.nio.charset.StandardCharsets;
import java.io.RandomAccessFile;

public class MainActivity extends Activity {
    private TextView statusView;
    private TextView outputView;
    private Button runBtn;
    private Button copyBtn;
    private String lastJson = "";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = dp(16);
        root.setPadding(pad, dp(40), pad, pad);

        TextView title = new TextView(this);
        title.setText("ExecuTorch Vulkan 探针");
        title.setTextSize(20);
        root.addView(title);

        statusView = new TextView(this);
        statusView.setText("点击运行：测试 MOSS-Image / Krea 2 架构子图在 Vulkan GPU 上的加载、编译、延迟与 MAE。");
        statusView.setTextSize(13);
        statusView.setPadding(0, dp(8), 0, dp(12));
        root.addView(statusView);

        LinearLayout btnRow = new LinearLayout(this);
        btnRow.setOrientation(LinearLayout.HORIZONTAL);
        runBtn = new Button(this);
        runBtn.setText("运行探针");
        copyBtn = new Button(this);
        copyBtn.setText("复制 JSON");
        copyBtn.setEnabled(false);
        LinearLayout.LayoutParams lp1 = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.0f);
        LinearLayout.LayoutParams lp2 = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.0f);
        btnRow.addView(runBtn, lp1);
        btnRow.addView(copyBtn, lp2);
        root.addView(btnRow);

        ScrollView scroll = new ScrollView(this);
        outputView = new TextView(this);
        outputView.setTextSize(11);
        outputView.setTextIsSelectable(true);
        outputView.setTypeface(android.graphics.Typeface.MONOSPACE);
        outputView.setPadding(0, dp(12), 0, dp(24));
        scroll.addView(outputView);
        root.addView(scroll, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1.0f));

        setContentView(root);

        runBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                startProbe();
            }
        });
        copyBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                if (lastJson.isEmpty()) {
                    return;
                }
                ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                cm.setPrimaryClip(ClipData.newPlainText("et_vk_probe", lastJson));
                Toast.makeText(MainActivity.this, "JSON 报告已复制", Toast.LENGTH_SHORT).show();
            }
        });
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private void startProbe() {
        runBtn.setEnabled(false);
        copyBtn.setEnabled(false);
        statusView.setText("正在运行...");
        outputView.setText("");
        new Thread(new Runnable() {
            @Override
            public void run() {
                final String report = executeSuite();
                runOnUiThread(new Runnable() {
                    @Override
                    public void run() {
                        lastJson = report;
                        outputView.setText(report);
                        statusView.setText("完成，可点「复制 JSON」贴回对话。");
                        runBtn.setEnabled(true);
                        copyBtn.setEnabled(true);
                    }
                });
            }
        }).start();
    }

    private String readAssetText(String path) throws Exception {
        InputStream in = getAssets().open(path);
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        int n;
        while ((n = in.read(buf)) >= 0) {
            out.write(buf, 0, n);
        }
        in.close();
        return new String(out.toByteArray(), StandardCharsets.UTF_8);
    }

    private byte[] readAssetBytes(String path) throws Exception {
        InputStream in = getAssets().open(path);
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[16384];
        int n;
        while ((n = in.read(buf)) >= 0) {
            out.write(buf, 0, n);
        }
        in.close();
        return out.toByteArray();
    }

    private File copyAssetToFiles(String assetPath, String name) throws Exception {
        File dir = new File(getFilesDir(), "probe");
        if (!dir.exists()) {
            dir.mkdirs();
        }
        File dst = new File(dir, name);
        byte[] data = readAssetBytes(assetPath);
        if (dst.exists() && dst.length() == data.length) {
            return dst;
        }
        FileOutputStream fos = new FileOutputStream(dst);
        fos.write(data);
        fos.close();
        return dst;
    }

    private String readProcLine(String path, String prefix) {
        try {
            RandomAccessFile raf = new RandomAccessFile(path, "r");
            String line;
            while ((line = raf.readLine()) != null) {
                if (line.startsWith(prefix)) {
                    raf.close();
                    return line.trim();
                }
            }
            raf.close();
        } catch (Exception ignored) {
        }
        return "";
    }

    private long parseKb(String line) {
        String[] parts = line.trim().split("\\s+");
        if (parts.length >= 2) {
            try {
                return Long.parseLong(parts[1]);
            } catch (Exception ignored) {
            }
        }
        return -1L;
    }

    private int[] defaultDimOrder(int rank) {
        int[] order = new int[rank];
        for (int i = 0; i < rank; i++) {
            order[i] = i;
        }
        return order;
    }

    private long[] toLongArray(JSONArray arr) throws Exception {
        long[] out = new long[arr.length()];
        for (int i = 0; i < arr.length(); i++) {
            out[i] = arr.getLong(i);
        }
        return out;
    }

    private static final class BoolTensor extends Tensor {
        private final ByteBuffer data;

        BoolTensor(ByteBuffer data, long[] shape, int[] dimOrder) {
            super(shape, dimOrder);
            this.data = data;
        }

        @Override
        public DType dtype() {
            return DType.BOOL;
        }

        @Override
        public java.nio.Buffer getRawDataBuffer() {
            return data;
        }
    }

    private Tensor loadTensor(JSONObject spec) throws Exception {
        String file = spec.getString("file");
        String dtype = spec.getString("dtype");
        long[] shape = toLongArray(spec.getJSONArray("shape"));
        int[] dimOrder = defaultDimOrder(shape.length);
        byte[] raw = readAssetBytes("probe/" + file);
        ByteBuffer bb = ByteBuffer.allocateDirect(raw.length);
        bb.order(ByteOrder.LITTLE_ENDIAN);
        bb.put(raw);
        bb.flip();
        if ("float32".equals(dtype)) {
            FloatBuffer fb = bb.asFloatBuffer();
            float[] arr = new float[fb.remaining()];
            fb.get(arr);
            return Tensor.fromBlob(arr, shape, dimOrder);
        }
        if ("float16".equals(dtype)) {
            ShortBuffer sb = bb.asShortBuffer();
            short[] arr = new short[sb.remaining()];
            sb.get(arr);
            return Tensor.fromBlob(arr, shape, dimOrder);
        }
        if ("bool".equals(dtype)) {
            return new BoolTensor(bb, shape, dimOrder);
        }
        return Tensor.fromBlobUnsigned(raw, shape, dimOrder);
    }

    private float[] bytesToFloats(byte[] raw) {
        ByteBuffer bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        FloatBuffer fb = bb.asFloatBuffer();
        float[] out = new float[fb.remaining()];
        fb.get(out);
        return out;
    }

    private double computeMae(float[] a, float[] b) {
        int n = Math.min(a.length, b.length);
        if (n == 0) {
            return -1.0;
        }
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            double d = Math.abs((double) a[i] - (double) b[i]);
            if (Double.isNaN(d) || Double.isInfinite(d)) {
                return 999.0;
            }
            sum += d;
        }
        return sum / (double) n;
    }

    private String executeSuite() {
        JSONObject root = new JSONObject();
        try {
            root.put("ctx", "app");
            root.put("manufacturer", Build.MANUFACTURER);
            root.put("model", Build.MODEL);
            root.put("hardware", Build.HARDWARE);
            root.put("sdk", Build.VERSION.SDK_INT);
            if (Build.VERSION.SDK_INT >= 31) {
                root.put("soc_model", Build.SOC_MODEL);
            }
            root.put("mem_total_kb", parseKb(readProcLine("/proc/meminfo", "MemTotal:")));
            root.put("mem_avail_kb_before", parseKb(readProcLine("/proc/meminfo", "MemAvailable:")));

            JSONObject manifest = new JSONObject(readAssetText("probe/manifest.json"));
            JSONArray cases = manifest.getJSONArray("cases");
            JSONArray results = new JSONArray();
            for (int i = 0; i < cases.length(); i++) {
                JSONObject item = cases.getJSONObject(i);
                JSONObject res = runCase(item);
                results.put(res);
            }
            root.put("results", results);
            root.put("vm_hwm_kb", parseKb(readProcLine("/proc/self/status", "VmHWM:")));
            root.put("mem_avail_kb_after", parseKb(readProcLine("/proc/meminfo", "MemAvailable:")));
        } catch (Throwable t) {
            try {
                root.put("fatal", t.getClass().getName() + ": " + String.valueOf(t.getMessage()));
            } catch (Exception ignored) {
            }
        }
        try {
            return root.toString(2);
        } catch (Exception e) {
            return String.valueOf(e);
        }
    }

    private JSONObject runCase(JSONObject item) {
        JSONObject res = new JSONObject();
        Module mod = null;
        try {
            String name = item.getString("name");
            String pteName = item.getString("pte");
            res.put("name", name);
            res.put("pte", pteName);
            File pteFile = copyAssetToFiles("probe/" + pteName, pteName);
            res.put("pte_bytes", pteFile.length());

            long t0 = System.nanoTime();
            mod = Module.load(pteFile.getAbsolutePath(), Module.LOAD_MODE_MMAP);
            long t1 = System.nanoTime();
            res.put("load_ms", Math.round((t1 - t0) / 1e5) / 10.0);

            JSONArray inSpecs = item.getJSONArray("inputs");
            EValue[] evs = new EValue[inSpecs.length()];
            for (int i = 0; i < inSpecs.length(); i++) {
                evs[i] = EValue.from(loadTensor(inSpecs.getJSONObject(i)));
            }

            long f0 = System.nanoTime();
            EValue[] firstOut = mod.forward(evs);
            long f1 = System.nanoTime();
            res.put("first_ms", Math.round((f1 - f0) / 1e5) / 10.0);

            int runs = 5;
            double sumMs = 0.0;
            double minMs = 1e9;
            for (int r = 0; r < runs; r++) {
                long r0 = System.nanoTime();
                firstOut = mod.forward(evs);
                long r1 = System.nanoTime();
                double dt = (r1 - r0) / 1e6;
                sumMs += dt;
                if (dt < minMs) {
                    minMs = dt;
                }
            }
            res.put("warm_avg_ms", Math.round((sumMs / runs) * 10.0) / 10.0);
            res.put("warm_min_ms", Math.round(minMs * 10.0) / 10.0);

            JSONArray refFiles = item.getJSONArray("outputs");
            double maxMae = 0.0;
            for (int j = 0; j < refFiles.length() && j < firstOut.length; j++) {
                float[] ref = bytesToFloats(readAssetBytes("probe/" + refFiles.getString(j)));
                float[] got = firstOut[j].toTensor().getDataAsFloatArray();
                double mae = computeMae(ref, got);
                if (mae > maxMae) {
                    maxMae = mae;
                }
            }
            res.put("mae", maxMae);
            res.put("status", "ok");
        } catch (Throwable t) {
            try {
                res.put("status", "err");
                res.put("error", t.getClass().getName() + ": " + String.valueOf(t.getMessage()));
            } catch (Exception ignored) {
            }
        } finally {
            if (mod != null) {
                try {
                    String[] logs = mod.readLogBuffer();
                    if (logs != null && logs.length > 0) {
                        JSONArray arr = new JSONArray();
                        int start = Math.max(0, logs.length - 8);
                        for (int k = start; k < logs.length; k++) {
                            arr.put(logs[k]);
                        }
                        res.put("logs", arr);
                    }
                } catch (Exception ignored) {
                }
                try {
                    mod.destroy();
                } catch (Exception ignored) {
                }
            }
        }
        return res;
    }
}
