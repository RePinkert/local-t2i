package com.at2i.node;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

public class ModelCheck {

    public static final class Verdict {
        public final boolean ok;
        public final boolean w8a16;
        public final String quantSummary;
        public final String reason;
        public final int layers;

        Verdict(boolean ok, boolean w8a16, String quantSummary, String reason, int layers) {
            this.ok = ok;
            this.w8a16 = w8a16;
            this.quantSummary = quantSummary;
            this.reason = reason;
            this.layers = layers;
        }
    }

    private static final int GGML_TYPE_F32 = 0;
    private static final int GGML_TYPE_F16 = 1;
    private static final int GGML_TYPE_Q4_0 = 2;
    private static final int GGML_TYPE_Q4_1 = 3;
    private static final int GGML_TYPE_Q5_0 = 6;
    private static final int GGML_TYPE_Q5_1 = 7;
    private static final int GGML_TYPE_Q8_0 = 8;
    private static final int GGML_TYPE_Q8_1 = 9;
    private static final int GGML_TYPE_Q2_K = 10;
    private static final int GGML_TYPE_Q3_K = 11;
    private static final int GGML_TYPE_Q4_K = 12;
    private static final int GGML_TYPE_Q5_K = 13;
    private static final int GGML_TYPE_Q6_K = 14;
    private static final int GGML_TYPE_Q8_K = 15;
    private static final int GGML_TYPE_BF16 = 30;

    private ModelCheck() {
    }

    public static Verdict check(File gguf) {
        if (gguf == null || !gguf.isFile() || gguf.length() < 32) {
            return new Verdict(false, false, "", "文件不存在或不是有效的 GGUF 模型", 0);
        }
        try {
            return inspectGguf(gguf);
        } catch (Exception error) {
            return new Verdict(false, false, "", "无法解析 GGUF 文件头：" + error.getMessage(), 0);
        }
    }

    private static Verdict inspectGguf(File file) throws IOException {
        DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(file), 65536));
        try {
            byte[] magic = new byte[4];
            in.readFully(magic);
            if (magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' || magic[3] != 'F') {
                return new Verdict(false, false, "", "这不是 GGUF 格式的模型文件", 0);
            }
            int version = readIntLE(in);
            if (version < 2 || version > 3) {
                return new Verdict(false, false, "", "不支持的 GGUF 版本：" + version, 0);
            }
            long tensorCount = readLongLE(in);
            long kvCount = readLongLE(in);
            if (tensorCount <= 0 || tensorCount > 200000 || kvCount < 0 || kvCount > 100000) {
                return new Verdict(false, false, "", "GGUF 元数据数量异常", 0);
            }
            for (long i = 0; i < kvCount; i++) {
                readString(in);
                int type = readIntLE(in);
                skipValue(in, type);
            }
            int layerLinearCount = 0;
            int w8LinearCount = 0;
            int maxLayer = -1;
            boolean hasDim3072 = false;
            Map<String, Integer> linearTypes = new HashMap<String, Integer>();
            for (long i = 0; i < tensorCount; i++) {
                String name = readString(in);
                int nDims = readIntLE(in);
                if (nDims < 0 || nDims > 8) {
                    return new Verdict(false, false, "", "张量维度异常：" + name, 0);
                }
                long[] dims = new long[nDims];
                for (int d = 0; d < nDims; d++) {
                    dims[d] = readLongLE(in);
                }
                int ggmlType = readIntLE(in);
                readLongLE(in);

                int layerIdx = layerIndexOf(name);
                if (layerIdx >= 0) {
                    if (layerIdx > maxLayer) {
                        maxLayer = layerIdx;
                    }
                    if (nDims == 2 && name.endsWith(".weight")) {
                        if (dims[0] == 3072 || dims[1] == 3072) {
                            hasDim3072 = true;
                        }
                        layerLinearCount++;
                        if (isW8Type(ggmlType)) {
                            w8LinearCount++;
                        }
                        String typeName = ggmlTypeName(ggmlType);
                        Integer prev = linearTypes.get(typeName);
                        linearTypes.put(typeName, prev == null ? 1 : prev + 1);
                    }
                }
            }
            if (layerLinearCount == 0 || !hasDim3072) {
                return new Verdict(false, false, "", "这不是 MOSS-Image 底座模型（未找到 3072 维的 DiT 线性层）", 0);
            }
            String dominant = dominantType(linearTypes);
            boolean isW8A16 = w8LinearCount * 10 >= layerLinearCount * 8;
            int layers = maxLayer + 1;
            if (!isW8A16) {
                String warn = "检测到该模型的主权重为 " + dominant + "，并非 W8A16（Q8_0/Q8_K）量化版本，可能存在兼容性或画质异常风险。是否仍要坚持使用？";
                return new Verdict(true, false, dominant, warn, layers);
            }
            return new Verdict(true, true, "W8A16 (" + dominant + ")", "", layers);
        } finally {
            in.close();
        }
    }

    private static boolean isW8Type(int ggmlType) {
        return ggmlType == GGML_TYPE_Q8_0 || ggmlType == GGML_TYPE_Q8_1 || ggmlType == GGML_TYPE_Q8_K;
    }

    private static String dominantType(Map<String, Integer> counts) {
        String best = "UNKNOWN";
        int bestCount = -1;
        for (Map.Entry<String, Integer> entry : counts.entrySet()) {
            if (entry.getValue() > bestCount) {
                bestCount = entry.getValue();
                best = entry.getKey();
            }
        }
        return best;
    }

    private static String ggmlTypeName(int type) {
        switch (type) {
            case GGML_TYPE_F32:
                return "F32";
            case GGML_TYPE_F16:
                return "F16";
            case GGML_TYPE_Q4_0:
                return "Q4_0";
            case GGML_TYPE_Q4_1:
                return "Q4_1";
            case GGML_TYPE_Q5_0:
                return "Q5_0";
            case GGML_TYPE_Q5_1:
                return "Q5_1";
            case GGML_TYPE_Q8_0:
                return "Q8_0";
            case GGML_TYPE_Q8_1:
                return "Q8_1";
            case GGML_TYPE_Q2_K:
                return "Q2_K";
            case GGML_TYPE_Q3_K:
                return "Q3_K";
            case GGML_TYPE_Q4_K:
                return "Q4_K";
            case GGML_TYPE_Q5_K:
                return "Q5_K";
            case GGML_TYPE_Q6_K:
                return "Q6_K";
            case GGML_TYPE_Q8_K:
                return "Q8_K";
            case GGML_TYPE_BF16:
                return "BF16";
            default:
                return "TYPE_" + type;
        }
    }

    private static int layerIndexOf(String name) {
        int idx = name.indexOf("layers.");
        if (idx < 0) {
            return -1;
        }
        int start = idx + "layers.".length();
        int end = start;
        while (end < name.length() && Character.isDigit(name.charAt(end))) {
            end++;
        }
        if (end == start) {
            return -1;
        }
        try {
            return Integer.parseInt(name.substring(start, end));
        } catch (Exception ignored) {
            return -1;
        }
    }

    private static int readIntLE(DataInputStream in) throws IOException {
        int b0 = in.readUnsignedByte();
        int b1 = in.readUnsignedByte();
        int b2 = in.readUnsignedByte();
        int b3 = in.readUnsignedByte();
        return (b0) | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }

    private static long readLongLE(DataInputStream in) throws IOException {
        long lo = readIntLE(in) & 0xFFFFFFFFL;
        long hi = readIntLE(in) & 0xFFFFFFFFL;
        return lo | (hi << 32);
    }

    private static String readString(DataInputStream in) throws IOException {
        long len = readLongLE(in);
        if (len < 0 || len > 1048576L) {
            throw new IOException("string length out of range: " + len);
        }
        byte[] buf = new byte[(int) len];
        in.readFully(buf);
        return new String(buf, StandardCharsets.UTF_8);
    }

    private static void skipBytesExact(DataInputStream in, long n) throws IOException {
        long remaining = n;
        while (remaining > 0) {
            long skipped = in.skip(remaining);
            if (skipped <= 0) {
                if (in.read() < 0) {
                    throw new EOFException();
                }
                remaining--;
            } else {
                remaining -= skipped;
            }
        }
    }

    private static void skipValue(DataInputStream in, int type) throws IOException {
        switch (type) {
            case 0:
            case 1:
            case 7:
                skipBytesExact(in, 1);
                return;
            case 2:
            case 3:
                skipBytesExact(in, 2);
                return;
            case 4:
            case 5:
            case 6:
                skipBytesExact(in, 4);
                return;
            case 8:
                readString(in);
                return;
            case 9:
                int elemType = readIntLE(in);
                long count = readLongLE(in);
                if (count < 0 || count > 10000000L) {
                    throw new IOException("array length out of range: " + count);
                }
                for (long i = 0; i < count; i++) {
                    skipValue(in, elemType);
                }
                return;
            case 10:
            case 11:
            case 12:
                skipBytesExact(in, 8);
                return;
            default:
                throw new IOException("unknown gguf value type: " + type);
        }
    }
}
