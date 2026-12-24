package com.at2i.nodevk;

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

    private static long[] prevCoreTotal = new long[0];
    private static long[] prevCoreIdle = new long[0];
    private static long prevProcTicks = 0;
    private static long prevProcWallMs = 0;

    public static synchronized String sampleJson(
            Context context,
            long rssKb,
            long peakRssKb,
            String quantScheme,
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
        double procCpuPct = readSelfCpuPct();

        GpuInfo gpu = readGpuInfo(running, quantScheme, phase);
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
        sb.append(",\"running\":").append(running ? "true" : "false");
        sb.append(",\"soc_model\":\"").append(escape(socModel)).append("\"");
        sb.append(",\"device_model\":\"").append(escape(Build.MODEL)).append("\"");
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
        sb.append("\"vendor\":\"").append(escape(gpu.vendor)).append("\"");
        sb.append(",\"model\":\"").append(escape(gpu.model)).append("\"");
        sb.append(",\"readable\":").append(gpu.readable ? "true" : "false");
        sb.append(",\"source\":\"").append(gpu.source).append("\"");
        sb.append(",\"phase\":\"").append(escape(phase == null ? "idle" : phase)).append("\"");
        sb.append(",\"load_pct\":").append(gpu.loadPct);
        sb.append(",\"cur_mhz\":").append(gpu.curMhz);
        sb.append(",\"max_mhz\":").append(gpu.maxMhz);
        sb.append(",\"temp_c\":").append(String.format(Locale.US, "%.1f", gpu.tempC));
        sb.append(",\"backend\":\"ExecuTorch Vulkan 1.7.0\"");
        sb.append(",\"quant\":\"").append(escape(quantScheme == null ? "int4_wo_g128" : quantScheme)).append("\"");
        sb.append(",\"status\":\"").append(escape(gpu.status)).append("\"");
        sb.append('}');

        sb.append(",\"battery\":{");
        sb.append("\"current_ma\":").append(battery.currentMa);
        sb.append(",\"voltage_mv\":").append(battery.voltageMv);
        sb.append(",\"power_mw\":").append(battery.powerMw);
        sb.append(",\"temp_c\":").append(String.format(Locale.US, "%.1f", battery.tempC));
        sb.append(",\"capacity_pct\":").append(battery.capacityPct);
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

    public static boolean isDimensity9400Class() {
        String soc = (Build.VERSION.SDK_INT >= 31 ? Build.SOC_MODEL : Build.HARDWARE);
        String combined = ((soc == null ? "" : soc) + " " + (Build.HARDWARE == null ? "" : Build.HARDWARE)).toUpperCase(Locale.US);
        return combined.contains("MT6991") || combined.contains("MT6989") || combined.contains("DIMENSITY");
    }

    public static String recommendedQuantLabel() {
        if (isDimensity9400Class()) {
            return "检测到天玑平台：可在高级选项开启 W4A8 极速内核（实测快约 1.7 倍）";
        }
        return "默认使用 INT4 稳定内核（Adreno / 通用 Vulkan 兼容性最佳）";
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

    private static double readSelfCpuPct() {
        String line = readFirstLine("/proc/self/stat");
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
        if (prevProcWallMs > 0 && now > prevProcWallMs) {
            long dTicks = totalTicks - prevProcTicks;
            double dSec = (now - prevProcWallMs) / 1000.0;
            if (dTicks >= 0 && dSec > 0.05) {
                pct = (dTicks / (100.0 * dSec)) * 100.0;
            }
        }
        prevProcTicks = totalTicks;
        prevProcWallMs = now;
        return Math.max(0.0, Math.min(800.0, pct));
    }

    private static GpuInfo readGpuInfo(boolean running, String quantScheme, String phase) {
        GpuInfo info = new GpuInfo();
        info.loadPct = -1;
        info.curMhz = -1;
        info.maxMhz = -1;
        info.tempC = -1.0;

        String soc = (Build.VERSION.SDK_INT >= 31 ? Build.SOC_MODEL : Build.HARDWARE);
        String socUp = (soc == null ? "" : soc).toUpperCase(Locale.US);
        String hwUp = (Build.HARDWARE == null ? "" : Build.HARDWARE).toUpperCase(Locale.US);

        String kgslModel = readFirstLine("/sys/class/kgsl/kgsl-3d0/gpu_model");
        if (!kgslModel.isEmpty()) {
            info.vendor = "Qualcomm Adreno";
            info.model = kgslModel;
        } else if (socUp.contains("MT6991") || hwUp.contains("MT6991")) {
            info.vendor = "ARM Immortalis";
            info.model = "Immortalis-G925 (MT6991)";
        } else if (socUp.contains("SM8475")) {
            info.vendor = "Qualcomm Adreno";
            info.model = "Adreno 730 (SM8475)";
        } else if (socUp.contains("MT") || hwUp.contains("MT")) {
            info.vendor = "ARM Mali / Immortalis";
            info.model = socUp.isEmpty() ? hwUp : socUp;
        } else if (socUp.contains("SM") || hwUp.contains("QCOM")) {
            info.vendor = "Qualcomm Adreno";
            info.model = socUp.isEmpty() ? "Adreno GPU" : socUp;
        } else {
            info.vendor = "Vulkan GPU";
            info.model = socUp.isEmpty() ? Build.MODEL : socUp;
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
        if (cur <= 0) {
            String[] entries = listDir("/sys/class/devfreq");
            for (int i = 0; i < entries.length; i++) {
                String n = entries[i].toLowerCase(Locale.US);
                if (n.contains("gpufreq") || n.contains("mali") || n.contains("gpu")) {
                    String base = "/sys/class/devfreq/" + entries[i];
                    int c = readFreqMhzFromHz(base + "/cur_freq");
                    int m = readFreqMhzFromHz(base + "/max_freq");
                    if (c > 0) {
                        cur = c;
                    }
                    if (m > 0) {
                        max = m;
                    }
                    break;
                }
            }
        }

        info.curMhz = cur;
        info.maxMhz = max;
        if (busy >= 0) {
            info.loadPct = busy;
            info.source = "kgsl";
            info.readable = true;
        } else if (cur > 0 && max > 0) {
            info.source = "devfreq";
            info.readable = true;
        } else {
            info.source = "unavailable";
            info.readable = false;
        }

        String kernel = "w4a8_g128".equals(quantScheme) ? "W4A8" : "INT4";
        if (running) {
            info.status = info.model + " 推理活跃（" + kernel + " · " + (phase == null ? "running" : phase) + "）";
        } else if (info.readable) {
            info.status = info.model + " 就绪待命（" + kernel + "）";
        } else {
            info.status = info.model + " 就绪待命（免 root 限制底层占用率读取，可参考整机功耗）";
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
        info.source = "unavailable";
        try {
            BatteryManager manager = (BatteryManager) context.getSystemService(Context.BATTERY_SERVICE);
            if (manager != null) {
                info.currentMa = manager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW) / 1000;
                info.capacityPct = manager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY);
            }
            Intent intent = context.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (intent != null) {
                info.voltageMv = intent.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1);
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
            if (info.currentMa != 0 && info.voltageMv > 0) {
                long powerMw = Math.abs((long) info.currentMa) * info.voltageMv / 1000L;
                info.powerMw = powerMw > 0 ? powerMw : -1;
            }
            if (info.currentMa != 0 || info.voltageMv > 0) {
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

    private static class MemInfo {
        long totalMb;
        long availMb;
        long cachedMb;
        long swapTotalMb;
        long swapFreeMb;
        boolean lowMemory;
    }

    private static class GpuInfo {
        String vendor;
        String model;
        String source;
        int loadPct;
        int curMhz;
        int maxMhz;
        double tempC;
        boolean readable;
        String status;
    }

    private static class BatteryInfo {
        int currentMa;
        int voltageMv;
        long powerMw;
        double tempC;
        int capacityPct;
        String source;
    }

    private static class ThermalInfo {
        int status;
    }
}
