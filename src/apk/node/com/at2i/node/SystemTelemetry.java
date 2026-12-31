package com.at2i.node;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.PowerManager;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.util.Locale;

public class SystemTelemetry {

    private static final String NPU_DIR = "/vendor/lib/rfsa/adsp";

    private static long[] prevCoreTotal = new long[0];
    private static long[] prevCoreIdle = new long[0];
    private static long prevProcPid = -1;
    private static long prevProcTicks = 0;
    private static long prevProcWallMs = 0;

    public static synchronized String sampleJson(
            Context context,
            long childPid,
            long rssKb,
            long peakRssKb,
            String activeBackend,
            int segments,
            boolean running,
            String phase) {
        int cores = Math.max(1, Runtime.getRuntime().availableProcessors());
        int[] corePct = new int[cores];
        int[] curMhz = new int[cores];
        int[] maxMhz = new int[cores];
        for (int i = 0; i < cores; i++) {
            corePct[i] = -1;
            curMhz[i] = readFreqMhz("/sys/devices/system/cpu/cpu" + i + "/cpufreq/scaling_cur_freq");
            maxMhz[i] = readFreqMhz("/sys/devices/system/cpu/cpu" + i + "/cpufreq/cpuinfo_max_freq");
        }
        boolean statRead = readProcStat(cores, corePct);
        String cpuSource = statRead ? "proc_stat" : "cpufreq";
        if (!statRead) {
            for (int i = 0; i < cores; i++) {
                if (curMhz[i] > 0 && maxMhz[i] > 0) {
                    corePct[i] = Math.max(0, Math.min(100, (int) Math.round((curMhz[i] * 100.0) / maxMhz[i])));
                } else {
                    corePct[i] = -1;
                }
            }
        }
        int cpuTotalPct = -1;
        int sum = 0;
        int valid = 0;
        for (int i = 0; i < cores; i++) {
            if (corePct[i] >= 0) {
                sum += corePct[i];
                valid++;
            }
        }
        if (valid > 0) {
            cpuTotalPct = Math.round((float) sum / valid);
        }
        double procCpuPct = readProcessCpuPct(childPid);

        GpuInfo gpu = readGpuInfo(running, activeBackend, phase);
        NpuInfo npu = readNpuInfo(context, running, phase);
        BatteryInfo battery = readBattery(context);
        ThermalInfo thermal = readThermal(context);
        MemInfo mem = readMemInfo(context);
        double[] psi = readMemoryPsi();
        long swapUsedMb = Math.max(0L, mem.swapTotalMb - mem.swapFreeMb);
        long usedMb = Math.max(0L, mem.totalMb - mem.availMb);
        int usedPct = mem.totalMb > 0 ? (int) Math.round((usedMb * 100.0) / mem.totalMb) : 0;
        String pressure = "normal";
        if (mem.lowMemory || mem.availMb < 1024 || (psi[1] >= 0 && psi[1] > 5.0)) {
            pressure = "danger";
        } else if (mem.availMb < 2048 || usedPct >= 85 || (psi[0] >= 0 && psi[0] > 10.0)) {
            pressure = "high";
        } else if (mem.availMb < 3584 || usedPct >= 70 || (psi[0] >= 0 && psi[0] > 2.0)) {
            pressure = "moderate";
        }

        String socModel = Build.VERSION.SDK_INT >= 31 ? Build.SOC_MODEL : Build.HARDWARE;
        if (socModel == null || socModel.isEmpty()) {
            socModel = Build.HARDWARE;
        }
        StringBuilder sb = new StringBuilder(2048);
        sb.append('{');
        sb.append("\"ctx\":\"app\"");
        sb.append(",\"ts\":").append(System.currentTimeMillis());
        sb.append(",\"soc_model\":\"").append(escape(socModel)).append("\"");
        sb.append(",\"device_model\":\"").append(escape(Build.MODEL)).append("\"");
        sb.append(",\"npu_available\":").append(hasUsableNpu(context) ? "true" : "false");
        sb.append(",\"running\":").append(running ? "true" : "false");
        sb.append(",\"cpu\":{");
        sb.append("\"total_pct\":").append(cpuTotalPct);
        sb.append(",\"cores\":").append(cores);
        sb.append(",\"source\":\"").append(cpuSource).append("\"");
        sb.append(",\"proc_pct\":").append(String.format(Locale.US, "%.1f", procCpuPct));
        sb.append(",\"per_core\":[");
        for (int i = 0; i < cores; i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append("{\"id\":").append(i)
                    .append(",\"pct\":").append(corePct[i])
                    .append(",\"cur_mhz\":").append(curMhz[i])
                    .append(",\"max_mhz\":").append(maxMhz[i])
                    .append('}');
        }
        sb.append("]}");

        sb.append(",\"gpu\":{");
        sb.append("\"model\":\"").append(escape(gpu.model)).append("\"");
        sb.append(",\"readable\":").append(gpu.readable ? "true" : "false");
        sb.append(",\"source\":\"").append(gpu.source).append("\"");
        sb.append(",\"phase\":\"").append(escape(phase == null ? "idle" : phase)).append("\"");
        sb.append(",\"load_pct\":").append(gpu.loadPct);
        sb.append(",\"cur_mhz\":").append(gpu.curMhz);
        sb.append(",\"max_mhz\":").append(gpu.maxMhz);
        sb.append(",\"temp_c\":").append(gpu.tempC);
        sb.append(",\"backend\":\"").append(escape(activeBackend)).append("\"");
        sb.append(",\"segments\":").append(segments);
        sb.append('}');

        sb.append(",\"npu\":{");
        sb.append("\"present\":").append(npu.present ? "true" : "false");
        sb.append(",\"arch\":\"").append(escape(npu.arch)).append("\"");
        sb.append(",\"skel\":\"").append(escape(npu.skel)).append("\"");
        sb.append(",\"vendor_qnn\":").append(npu.vendorQnn ? "true" : "false");
        sb.append(",\"fastrpc\":\"").append(npu.fastrpc).append("\"");
        sb.append(",\"source\":\"").append(npu.source).append("\"");
        sb.append(",\"load_pct\":").append(npu.loadPct);
        sb.append(",\"cur_mhz\":").append(npu.curMhz);
        sb.append(",\"max_mhz\":").append(npu.maxMhz);
        sb.append(",\"status\":\"").append(escape(npu.status)).append("\"");
        sb.append('}');

        sb.append(",\"battery\":{");
        sb.append("\"current_ma\":").append(battery.currentMa);
        sb.append(",\"voltage_mv\":").append(battery.voltageMv);
        sb.append(",\"power_mw\":").append(battery.powerMw);
        sb.append(",\"temp_c\":").append(battery.tempC);
        sb.append(",\"capacity_pct\":").append(battery.capacityPct);
        sb.append(",\"plugged\":").append(battery.plugged ? "true" : "false");
        sb.append(",\"status\":\"").append(battery.status).append("\"");
        sb.append(",\"source\":\"").append(battery.source).append("\"");
        sb.append('}');

        sb.append(",\"thermal\":{");
        sb.append("\"status\":").append(thermal.status);
        sb.append('}');

        sb.append(",\"mem\":{");
        sb.append("\"total_mb\":").append(mem.totalMb);
        sb.append(",\"avail_mb\":").append(mem.availMb);
        sb.append(",\"used_mb\":").append(usedMb);
        sb.append(",\"used_pct\":").append(usedPct);
        sb.append(",\"cached_mb\":").append(mem.cachedMb);
        sb.append(",\"swap_total_mb\":").append(mem.swapTotalMb);
        sb.append(",\"swap_used_mb\":").append(swapUsedMb);
        sb.append(",\"rss_mb\":").append(rssKb / 1024);
        sb.append(",\"peak_rss_mb\":").append(peakRssKb / 1024);
        sb.append(",\"low_memory\":").append(mem.lowMemory ? "true" : "false");
        sb.append(",\"psi_some\":").append(String.format(Locale.US, "%.2f", psi[0]));
        sb.append(",\"psi_full\":").append(String.format(Locale.US, "%.2f", psi[1]));
        sb.append(",\"pressure\":\"").append(pressure).append("\"");
        sb.append('}');

        sb.append('}');
        return sb.toString();
    }

    private static boolean readProcStat(int cores, int[] outPct) {
        if (prevCoreTotal.length != cores) {
            prevCoreTotal = new long[cores];
            prevCoreIdle = new long[cores];
        }
        boolean foundAny = false;
        try {
            BufferedReader reader = new BufferedReader(new FileReader("/proc/stat"));
            try {
                String line;
                while ((line = reader.readLine()) != null) {
                    if (!line.startsWith("cpu")) {
                        continue;
                    }
                    String[] parts = line.trim().split("\\s+");
                    if (parts.length < 5 || "cpu".equals(parts[0])) {
                        continue;
                    }
                    int idx;
                    try {
                        idx = Integer.parseInt(parts[0].substring(3));
                    } catch (NumberFormatException ignored) {
                        continue;
                    }
                    if (idx < 0 || idx >= cores) {
                        continue;
                    }
                    long user = parseLong(parts, 1);
                    long nice = parseLong(parts, 2);
                    long sys = parseLong(parts, 3);
                    long idle = parseLong(parts, 4);
                    long iowait = parseLong(parts, 5);
                    long irq = parseLong(parts, 6);
                    long softirq = parseLong(parts, 7);
                    long steal = parseLong(parts, 8);
                    long idleAll = idle + iowait;
                    long total = user + nice + sys + idleAll + irq + softirq + steal;
                    long dTotal = total - prevCoreTotal[idx];
                    long dIdle = idleAll - prevCoreIdle[idx];
                    if (prevCoreTotal[idx] > 0 && dTotal > 0) {
                        int pct = (int) Math.round(((dTotal - dIdle) * 100.0) / dTotal);
                        outPct[idx] = Math.max(0, Math.min(100, pct));
                    } else {
                        outPct[idx] = 0;
                    }
                    prevCoreTotal[idx] = total;
                    prevCoreIdle[idx] = idleAll;
                    foundAny = true;
                }
            } finally {
                reader.close();
            }
        } catch (Exception ignored) {
            return false;
        }
        return foundAny;
    }

    private static double readProcessCpuPct(long pid) {
        if (pid <= 0) {
            prevProcPid = -1;
            prevProcTicks = 0;
            prevProcWallMs = 0;
            return 0.0;
        }
        String line = readFirstLine("/proc/" + pid + "/stat");
        if (line.isEmpty()) {
            return 0.0;
        }
        int close = line.lastIndexOf(')');
        if (close < 0 || close + 2 >= line.length()) {
            return 0.0;
        }
        String[] fields = line.substring(close + 2).trim().split("\\s+");
        if (fields.length < 13) {
            return 0.0;
        }
        long utime = parseLong(fields, 11);
        long stime = parseLong(fields, 12);
        long totalTicks = utime + stime;
        long now = System.currentTimeMillis();
        double pct = 0.0;
        if (prevProcPid == pid && prevProcWallMs > 0 && now > prevProcWallMs) {
            long dTicks = totalTicks - prevProcTicks;
            double dSec = (now - prevProcWallMs) / 1000.0;
            if (dTicks >= 0 && dSec > 0.05) {
                pct = (dTicks / (100.0 * dSec)) * 100.0;
            }
        }
        prevProcPid = pid;
        prevProcTicks = totalTicks;
        prevProcWallMs = now;
        return Math.max(0.0, Math.min(800.0, pct));
    }

    private static GpuInfo readGpuInfo(boolean running, String activeBackend, String phase) {
        GpuInfo info = new GpuInfo();
        info.loadPct = -1;
        info.curMhz = -1;
        info.maxMhz = -1;
        info.tempC = -1.0;
        info.model = readFirstLine("/sys/class/kgsl/kgsl-3d0/gpu_model");
        if (info.model.isEmpty()) {
            String soc = Build.VERSION.SDK_INT >= 31 ? Build.SOC_MODEL : Build.HARDWARE;
            String socUp = (soc == null ? "" : soc).toUpperCase(Locale.US);
            String hwUp = (Build.HARDWARE == null ? "" : Build.HARDWARE).toUpperCase(Locale.US);
            if (socUp.contains("MT6991") || hwUp.contains("MT6991")) {
                info.model = "Immortalis-G925 (MT6991)";
            } else if (socUp.contains("MT") || hwUp.contains("MT")) {
                info.model = "ARM Mali / Immortalis (" + (socUp.isEmpty() ? hwUp : socUp) + ")";
            } else {
                info.model = "Adreno GPU";
            }
        }
        int busy = readGpuBusyPct();
        int cur = readFreqMhzFromHz("/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq");
        if (cur <= 0) {
            cur = readFreqMhzFromHz("/sys/class/kgsl/kgsl-3d0/gpuclk");
        }
        int max = readFreqMhzFromHz("/sys/class/kgsl/kgsl-3d0/devfreq/max_freq");
        if (max <= 0) {
            max = readFreqMhzFromHz("/sys/class/kgsl/kgsl-3d0/max_gpuclk");
        }
        String rawTemp = readFirstLine("/sys/class/kgsl/kgsl-3d0/temp");
        if (!rawTemp.isEmpty()) {
            try {
                double v = Double.parseDouble(rawTemp.trim());
                info.tempC = v > 1000.0 ? v / 1000.0 : v;
            } catch (NumberFormatException ignored) {
            }
        }
        info.curMhz = cur;
        info.maxMhz = max;
        if (busy >= 0) {
            info.loadPct = busy;
            info.source = "kgsl";
            info.readable = true;
        } else if (cur > 0 && max > 0) {
            info.source = "kgsl_freq";
            info.readable = true;
        } else {
            info.source = "unavailable";
            info.readable = false;
        }
        if (info.loadPct < 0 && info.source.equals("unavailable")) {
            boolean onGpu = running && activeBackend != null && activeBackend.startsWith("Vulkan");
            if (onGpu && ("diffusion".equals(phase) || "vae_decode".equals(phase))) {
                info.source = "phase_only";
            }
        }
        return info;
    }

    private static NpuInfo readNpuInfo(Context context, boolean running, String phase) {
        NpuInfo info = new NpuInfo();
        info.loadPct = -1;
        info.curMhz = -1;
        info.maxMhz = -1;
        info.arch = "";
        info.skel = "";
        info.fastrpc = "unknown";
        info.vendorQnn = false;
        if (!isQualcommSoC()) {
            info.present = false;
            info.source = "unavailable";
            info.status = "当前芯片无高通 Hexagon HTP（自动走 Vulkan GPU）";
            return info;
        }
        String appLibDir = context != null && context.getApplicationInfo() != null
                ? context.getApplicationInfo().nativeLibraryDir : "";
        if (appLibDir != null && !appLibDir.isEmpty()) {
            String[] bundled = listDir(appLibDir);
            for (int i = 0; i < bundled.length; i++) {
                String name = bundled[i];
                if (name.startsWith("libQnnHtpV") && name.endsWith("Skel.so")) {
                    String digits = name.substring("libQnnHtpV".length(), name.length() - "Skel.so".length());
                    info.skel = name;
                    info.arch = "v" + digits;
                    info.vendorQnn = true;
                    break;
                }
            }
            if (info.arch.isEmpty()) {
                for (int i = 0; i < bundled.length; i++) {
                    String name = bundled[i];
                    if (name.startsWith("libggml-htp-v") && name.endsWith(".so")) {
                        info.skel = name;
                        info.arch = "v" + name.substring("libggml-htp-v".length(), name.length() - ".so".length());
                        break;
                    }
                }
            }
        }
        if (info.arch.isEmpty()) {
            String[] skels = listDir(NPU_DIR);
            for (int i = 0; i < skels.length; i++) {
                String name = skels[i];
                if (name.startsWith("libQnnHtpV") && name.endsWith("Skel.so")) {
                    String digits = name.substring("libQnnHtpV".length(), name.length() - "Skel.so".length());
                    info.skel = name;
                    info.arch = "v" + digits;
                    break;
                }
            }
        }
        if (!info.vendorQnn) {
            String[] vendor = listDir("/vendor/lib64");
            for (int i = 0; i < vendor.length; i++) {
                if (vendor[i].startsWith("libQnnHtp") && vendor[i].endsWith(".so") && !vendor[i].endsWith("Stub.so")) {
                    info.vendorQnn = true;
                    break;
                }
            }
        }
        File cdsp = new File("/dev/fastrpc-cdsp");
        File adsprpc = new File("/dev/adsprpc-smd");
        boolean nodeSeen = false;
        try {
            nodeSeen = cdsp.exists() || adsprpc.exists();
        } catch (SecurityException ignored) {
        }
        info.fastrpc = nodeSeen ? "node_locked" : "node_hidden";
        File devfreq = new File("/sys/class/devfreq");
        String[] entries = listDir("/sys/class/devfreq");
        if (entries.length > 0) {
            info.source = "devfreq";
        } else if (!info.skel.isEmpty()) {
            info.source = "bundled_htp";
        } else {
            info.source = "unavailable";
        }
        for (int i = 0; i < entries.length; i++) {
            String name = entries[i].toLowerCase(Locale.US);
            if (name.contains("cdsp") || name.contains("npu") || name.contains("htp") || name.contains("nsp")) {
                String base = devfreq.getAbsolutePath() + "/" + entries[i];
                int cur = readFreqMhzFromHz(base + "/cur_freq");
                int max = readFreqMhzFromHz(base + "/max_freq");
                if (cur > 0) {
                    info.curMhz = cur;
                }
                if (max > 0) {
                    info.maxMhz = max;
                }
                if (cur > 0 && max > 0) {
                    info.loadPct = (int) Math.max(0, Math.min(100, Math.round((cur * 100.0) / max)));
                }
                break;
            }
        }
        info.present = !info.skel.isEmpty() || info.vendorQnn;
        if (!info.present) {
            info.status = "未找到 Hexagon HTP 骨架库或 QNN 运行时";
        } else if (running) {
            info.status = "HTP " + info.arch + " 推理活跃（系统限制 devfreq 百分比读取，可参考整机功耗变化）";
        } else if (info.loadPct < 0) {
            info.status = "HTP " + info.arch + " 就绪待命（免 root 无法读取 NPU 硬件占用率）";
        } else {
            info.status = "HTP " + info.arch + " 运行中";
        }
        return info;
    }

    private static BatteryInfo readBattery(Context context) {
        BatteryInfo info = new BatteryInfo();
        info.currentMa = -1;
        info.voltageMv = -1;
        info.powerMw = -1;
        info.tempC = -1.0;
        info.capacityPct = -1;
        info.plugged = false;
        info.status = "unknown";
        info.source = "unavailable";
        try {
            boolean hasCurrent = false;
            BatteryManager manager = (BatteryManager) context.getSystemService(Context.BATTERY_SERVICE);
            if (manager != null) {
                int rawNow = manager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW);
                int rawAvg = manager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_AVERAGE);
                int chosen = Integer.MIN_VALUE;
                if (rawNow != Integer.MIN_VALUE && rawNow != 0) {
                    chosen = rawNow;
                } else if (rawAvg != Integer.MIN_VALUE && rawAvg != 0) {
                    chosen = rawAvg;
                } else if (rawNow == 0 || rawAvg == 0) {
                    chosen = 0;
                }
                if (chosen != Integer.MIN_VALUE) {
                    info.currentMa = (int) Math.round(chosen / 1000.0);
                    if (info.currentMa == 0 && chosen != 0) {
                        info.currentMa = chosen > 0 ? 1 : -1;
                    }
                    hasCurrent = true;
                }
                int cap = manager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY);
                if (cap >= 0 && cap <= 100) {
                    info.capacityPct = cap;
                }
            }
            Intent intent = context.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (intent != null) {
                info.voltageMv = intent.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1);
                int plugged = intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0);
                info.plugged = plugged != 0;
                int st = intent.getIntExtra(BatteryManager.EXTRA_STATUS, BatteryManager.BATTERY_STATUS_UNKNOWN);
                if (st == BatteryManager.BATTERY_STATUS_FULL) {
                    info.status = "full";
                } else if (st == BatteryManager.BATTERY_STATUS_CHARGING) {
                    info.status = "charging";
                } else if (st == BatteryManager.BATTERY_STATUS_DISCHARGING || st == BatteryManager.BATTERY_STATUS_NOT_CHARGING) {
                    info.status = "discharging";
                }
                int tenths = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1);
                if (tenths > 0) {
                    info.tempC = tenths / 10.0;
                }
                if (info.capacityPct <= 0) {
                    int level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
                    int scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1);
                    if (level >= 0 && scale > 0) {
                        info.capacityPct = Math.round(level * 100f / scale);
                    }
                }
            }
            if (hasCurrent && info.voltageMv > 0) {
                if (info.currentMa != 0) {
                    long powerMw = Math.abs((long) info.currentMa) * info.voltageMv / 1000L;
                    info.powerMw = powerMw > 0 ? powerMw : 1L;
                } else {
                    info.powerMw = 0L;
                }
            }
            if (hasCurrent || info.voltageMv > 0) {
                info.source = "battery_manager";
            }
        } catch (Exception ignored) {
        }
        return info;
    }

    private static ThermalInfo readThermal(Context context) {
        ThermalInfo info = new ThermalInfo();
        info.status = -1;
        try {
            PowerManager power = (PowerManager) context.getSystemService(Context.POWER_SERVICE);
            if (power != null && Build.VERSION.SDK_INT >= 29) {
                info.status = power.getCurrentThermalStatus();
            }
        } catch (Exception ignored) {
        }
        return info;
    }

    private static MemInfo readMemInfo(Context context) {
        MemInfo info = new MemInfo();
        try {
            BufferedReader reader = new BufferedReader(new FileReader("/proc/meminfo"));
            try {
                String line;
                while ((line = reader.readLine()) != null) {
                    if (line.startsWith("MemTotal:")) {
                        info.totalMb = parseKbLine(line) / 1024;
                    } else if (line.startsWith("MemAvailable:")) {
                        info.availMb = parseKbLine(line) / 1024;
                    } else if (line.startsWith("Cached:")) {
                        info.cachedMb = parseKbLine(line) / 1024;
                    } else if (line.startsWith("SwapTotal:")) {
                        info.swapTotalMb = parseKbLine(line) / 1024;
                    } else if (line.startsWith("SwapFree:")) {
                        info.swapFreeMb = parseKbLine(line) / 1024;
                    }
                }
            } finally {
                reader.close();
            }
        } catch (Exception ignored) {
        }
        try {
            ActivityManager am = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
            if (am != null) {
                ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
                am.getMemoryInfo(mi);
                info.lowMemory = mi.lowMemory;
                if (info.totalMb <= 0) {
                    info.totalMb = mi.totalMem / (1024 * 1024);
                }
                if (info.availMb <= 0) {
                    info.availMb = mi.availMem / (1024 * 1024);
                }
            }
        } catch (Exception ignored) {
        }
        return info;
    }

    private static double[] readMemoryPsi() {
        double[] out = new double[]{-1.0, -1.0};
        try {
            BufferedReader reader = new BufferedReader(new FileReader("/proc/pressure/memory"));
            try {
                String line;
                while ((line = reader.readLine()) != null) {
                    if (line.startsWith("some ")) {
                        out[0] = parsePsiAvg10(line);
                    } else if (line.startsWith("full ")) {
                        out[1] = parsePsiAvg10(line);
                    }
                }
            } finally {
                reader.close();
            }
        } catch (Exception ignored) {
        }
        return out;
    }

    private static double parsePsiAvg10(String line) {
        int idx = line.indexOf("avg10=");
        if (idx < 0) {
            return 0.0;
        }
        int start = idx + 6;
        int end = line.indexOf(' ', start);
        String token = end > start ? line.substring(start, end) : line.substring(start);
        try {
            return Double.parseDouble(token.trim());
        } catch (NumberFormatException ignored) {
            return 0.0;
        }
    }

    private static int readGpuBusyPct() {
        String raw = readFirstLine("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage");
        if (!raw.isEmpty()) {
            String digits = raw.replaceAll("[^0-9]", "");
            if (!digits.isEmpty()) {
                try {
                    return Math.max(0, Math.min(100, Integer.parseInt(digits)));
                } catch (NumberFormatException ignored) {
                }
            }
        }
        String busyLine = readFirstLine("/sys/class/kgsl/kgsl-3d0/gpubusy");
        if (!busyLine.isEmpty()) {
            String[] parts = busyLine.trim().split("\\s+");
            if (parts.length >= 2) {
                long busy = parseLong(parts, 0);
                long total = parseLong(parts, 1);
                if (total > 0) {
                    return (int) Math.max(0, Math.min(100, Math.round((busy * 100.0) / total)));
                }
            }
        }
        return -1;
    }

    private static int readFreqMhz(String path) {
        String raw = readFirstLine(path);
        if (raw.isEmpty()) {
            return -1;
        }
        try {
            long khz = Long.parseLong(raw.trim());
            return (int) (khz / 1000L);
        } catch (NumberFormatException ignored) {
            return -1;
        }
    }

    private static int readFreqMhzFromHz(String path) {
        String raw = readFirstLine(path);
        if (raw.isEmpty()) {
            return -1;
        }
        try {
            long hz = Long.parseLong(raw.trim());
            return (int) (hz / 1000000L);
        } catch (NumberFormatException ignored) {
            return -1;
        }
    }

    private static long parseKbLine(String line) {
        String digits = line.replaceAll("[^0-9]", "");
        if (digits.isEmpty()) {
            return 0;
        }
        try {
            return Long.parseLong(digits);
        } catch (NumberFormatException ignored) {
            return 0;
        }
    }

    private static long parseLong(String[] parts, int idx) {
        if (idx >= parts.length) {
            return 0;
        }
        try {
            return Long.parseLong(parts[idx]);
        } catch (NumberFormatException ignored) {
            return 0;
        }
    }

    private static String[] listDir(String path) {
        try {
            String[] names = new File(path).list();
            return names == null ? new String[0] : names;
        } catch (Exception ignored) {
            return new String[0];
        }
    }

    private static String readFirstLine(String path) {
        try {
            BufferedReader reader = new BufferedReader(new FileReader(path));
            try {
                String line = reader.readLine();
                return line == null ? "" : line.trim();
            } finally {
                reader.close();
            }
        } catch (Exception ignored) {
            return "";
        }
    }

    private static String escape(String text) {
        if (text == null) {
            return "";
        }
        return text.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", " ").replace("\r", " ");
    }

    public static boolean isDimensity9400Class() {
        String soc = Build.VERSION.SDK_INT >= 31 ? Build.SOC_MODEL : Build.HARDWARE;
        String combined = ((soc == null ? "" : soc) + " " + (Build.HARDWARE == null ? "" : Build.HARDWARE)).toUpperCase(Locale.US);
        return combined.contains("MT6991") || combined.contains("MT6989") || combined.contains("DIMENSITY");
    }

    public static String recommendedQuantLabel() {
        if (isDimensity9400Class()) {
            return "检测到天玑平台：自动优先 W4A8 极速内核（实测快约 1.7 倍）";
        }
        return "默认使用 INT4 稳定内核（Adreno / 通用 Vulkan 兼容性最佳）";
    }

    public static boolean isQualcommSoC() {
        String soc = Build.VERSION.SDK_INT >= 31 ? Build.SOC_MODEL : Build.HARDWARE;
        String combined = ((soc == null ? "" : soc) + " " + (Build.HARDWARE == null ? "" : Build.HARDWARE)).toUpperCase(Locale.US);
        if (combined.contains("MT") || combined.contains("EXYNOS") || combined.contains("KIRIN") || combined.contains("TENSOR")) {
            return false;
        }
        return combined.contains("QCOM") || combined.contains("SM8") || combined.contains("SM7") || combined.contains("KALAMA") || combined.contains("PINEAPPLE") || combined.contains("SUN");
    }

    public static boolean hasUsableNpu(Context context) {
        if (!isQualcommSoC()) {
            return false;
        }
        NpuInfo npu = readNpuInfo(context, false, "idle");
        return npu.present && !npu.arch.isEmpty();
    }

    private static class MemInfo {
        long totalMb;
        long availMb;
        long cachedMb;
        long swapTotalMb;
        long swapFreeMb;
        boolean lowMemory;
    }

    private static class GpuInfo {
        String model;
        String source;
        int loadPct;
        int curMhz;
        int maxMhz;
        double tempC;
        boolean readable;
    }

    private static class NpuInfo {
        boolean present;
        boolean vendorQnn;
        String arch;
        String skel;
        String fastrpc;
        String source;
        int loadPct;
        int curMhz;
        int maxMhz;
        String status;
    }

    private static class BatteryInfo {
        int currentMa;
        int voltageMv;
        long powerMw;
        double tempC;
        int capacityPct;
        boolean plugged;
        String status;
        String source;
    }

    private static class ThermalInfo {
        int status;
    }
}