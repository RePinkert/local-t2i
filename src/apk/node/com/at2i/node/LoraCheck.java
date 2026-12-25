package com.at2i.node;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class LoraCheck {

    public static final class Verdict {
        public final boolean ok;
        public final String reason;
        public final int modules;
        public final int rank;

        Verdict(boolean ok, String reason, int modules, int rank) {
            this.ok = ok;
            this.reason = reason;
            this.modules = modules;
            this.rank = rank;
        }
    }

    private static final String PREFIX = "diffusion_model.";

    private LoraCheck() {
    }

    public static Verdict checkUniversal(File lora) {
        Map<String, long[]> loraTensors;
        try {
            loraTensors = readSafetensors(lora);
        } catch (Exception error) {
            return new Verdict(false, "读不出 LoRA 文件头：" + error.getMessage(), 0, 0);
        }
        Map<String, long[]> downs = new LinkedHashMap<String, long[]>();
        Map<String, long[]> ups = new LinkedHashMap<String, long[]>();
        for (Map.Entry<String, long[]> entry : loraTensors.entrySet()) {
            String module = moduleOfAny(entry.getKey());
            if (module == null) {
                continue;
            }
            if (entry.getKey().endsWith(".lora_down.weight") || entry.getKey().endsWith(".lora_A.weight")) {
                downs.put(module, entry.getValue());
            } else if (entry.getKey().endsWith(".lora_up.weight") || entry.getKey().endsWith(".lora_B.weight")) {
                ups.put(module, entry.getValue());
            }
        }
        if (downs.isEmpty() || ups.isEmpty()) {
            return new Verdict(false, "未识别为 MOSS-Image LoRA（支持 diffusion_model / Kohya / PEFT 命名）", 0, 0);
        }
        int rank = 0;
        for (Map.Entry<String, long[]> entry : downs.entrySet()) {
            String module = entry.getKey();
            long[] down = entry.getValue();
            long[] up = ups.get(module);
            if (up == null || down.length != 2 || up.length != 2 || down[0] != up[1]) {
                return new Verdict(false, "模块 " + module + " 权重形状不匹配", 0, 0);
            }
            rank = (int) down[0];
            long inDim = down[1];
            long outDim = up[0];
            boolean okDims = (inDim == 3072 && (outDim == 3072 || outDim == 9216 || outDim == 16384))
                    || (inDim == 8192 && outDim == 3072);
            if (!okDims) {
                return new Verdict(false, "模块 " + module + " 维度 (" + outDim + "x" + inDim + ") 与 MOSS-Image 不符", 0, 0);
            }
        }
        return new Verdict(true, "", downs.size(), rank);
    }

    static String moduleOfAny(String name) {
        String std = moduleOf(name);
        if (std != null) {
            return std;
        }
        String rest = name;
        if (rest.startsWith("model.diffusion_model.")) {
            rest = rest.substring("model.diffusion_model.".length());
        } else if (rest.startsWith("lora_unet_layers_")) {
            String tail = rest.substring("lora_unet_layers_".length());
            int u = tail.indexOf('_');
            if (u > 0 && tail.substring(u + 1).startsWith("proj_")) {
                rest = "layers." + tail.substring(0, u) + ".proj." + tail.substring(u + 6);
            } else {
                return null;
            }
        } else if (!rest.startsWith("layers.")) {
            return null;
        }
        String[] suffixes = {".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight", ".alpha"};
        for (int i = 0; i < suffixes.length; i++) {
            if (rest.endsWith(suffixes[i])) {
                return rest.substring(0, rest.length() - suffixes[i].length());
            }
        }
        return null;
    }

    public static Verdict check(File lora, File base) {
        Map<String, long[]> baseTensors;
        try {
            baseTensors = readGguf(base);
        } catch (Exception error) {
            return new Verdict(false, "读不出底座权重的张量表：" + error.getMessage(), 0, 0);
        }
        Map<String, long[]> loraTensors;
        try {
            loraTensors = readSafetensors(lora);
        } catch (Exception error) {
            return new Verdict(false, "读不出 LoRA 文件头：" + error.getMessage(), 0, 0);
        }
        return compare(loraTensors, baseTensors);
    }

    static Verdict compare(Map<String, long[]> loraTensors, Map<String, long[]> baseTensors) {
        Map<String, long[]> downs = new LinkedHashMap<String, long[]>();
        Map<String, long[]> ups = new LinkedHashMap<String, long[]>();
        List<String> strangers = new ArrayList<String>();
        for (Map.Entry<String, long[]> entry : loraTensors.entrySet()) {
            String name = entry.getKey();
            String module = moduleOf(name);
            if (module == null) {
                strangers.add(name);
            } else if (name.endsWith(".lora_down.weight") || name.endsWith(".lora_A.weight")) {
                downs.put(module, entry.getValue());
            } else if (name.endsWith(".lora_up.weight") || name.endsWith(".lora_B.weight")) {
                ups.put(module, entry.getValue());
            }
        }
        if (downs.isEmpty() || ups.isEmpty()) {
            String sample = strangers.isEmpty() ? "" : "，例如 " + strangers.get(0);
            return new Verdict(false, "这不是 MOSS-Image 的 LoRA：张量名里没有 diffusion_model.layers.N 形式的模块" + sample
                    + "。别的模型的 LoRA 会出白图或崩溃，已拒绝", 0, 0);
        }
        Map<String, long[]> fused = new HashMap<String, long[]>();
        List<String> missing = new ArrayList<String>();
        int rank = 0;
        for (Map.Entry<String, long[]> entry : downs.entrySet()) {
            String module = entry.getKey();
            long[] down = entry.getValue();
            long[] up = ups.get(module);
            if (up == null || down.length != 2 || up.length != 2) {
                return new Verdict(false, "模块 " + module + " 缺 lora_up 或形状不是二维", 0, 0);
            }
            if (down[0] != up[1]) {
                return new Verdict(false, "模块 " + module + " 的秩对不上：lora_down " + down[0] + "，lora_up " + up[1], 0, 0);
            }
            rank = (int) down[0];
            String target = targetOf(module);
            long[] shape = baseTensors.get(target + ".weight");
            if (shape == null || shape.length != 2) {
                missing.add(module);
                continue;
            }
            if (shape[0] != down[1]) {
                return new Verdict(false, "模块 " + module + " 的输入维度 " + down[1] + " 与底座的 " + shape[0] + " 不一致", 0, 0);
            }
            if (target.endsWith(".qkv")) {
                long[] seen = fused.get(target);
                long out = (seen == null ? 0L : seen[0]) + up[0];
                fused.put(target, new long[]{out, shape[1]});
            } else if (shape[1] != up[0]) {
                return new Verdict(false, "模块 " + module + " 的输出维度 " + up[0] + " 与底座的 " + shape[1] + " 不一致", 0, 0);
            }
        }
        if (!missing.isEmpty()) {
            return new Verdict(false, "底座里找不到 " + missing.size() + " 个目标模块，例如 " + missing.get(0)
                    + "。这是别的模型或别的版本的 LoRA，已拒绝", 0, 0);
        }
        for (Map.Entry<String, long[]> entry : fused.entrySet()) {
            long[] shape = baseTensors.get(entry.getKey() + ".weight");
            if (shape != null && entry.getValue()[0] > shape[1]) {
                return new Verdict(false, "模块 " + entry.getKey() + " 的 q/k/v 输出之和 " + entry.getValue()[0]
                        + " 超过底座的 " + shape[1], 0, 0);
            }
        }
        return new Verdict(true, "", downs.size(), rank);
    }

    static String moduleOf(String name) {
        if (!name.startsWith(PREFIX)) {
            return null;
        }
        String rest = name.substring(PREFIX.length());
        String[] suffixes = {".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight", ".alpha"};
        for (int i = 0; i < suffixes.length; i++) {
            if (rest.endsWith(suffixes[i])) {
                return rest.substring(0, rest.length() - suffixes[i].length());
            }
        }
        return null;
    }

    static String targetOf(String module) {
        if (module.endsWith(".proj.q") || module.endsWith(".proj.k") || module.endsWith(".proj.v")) {
            return module.substring(0, module.length() - 1) + "qkv";
        }
        return module;
    }

    static Map<String, long[]> readGguf(File file) throws IOException {
        DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(file), 1 << 16));
        try {
            byte[] magic = new byte[4];
            in.readFully(magic);
            if (magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' || magic[3] != 'F') {
                throw new IOException("不是 GGUF 文件");
            }
            readInt(in);
            long tensors = readLong(in);
            long pairs = readLong(in);
            for (long i = 0; i < pairs; i++) {
                readString(in);
                skipValue(in, readInt(in));
            }
            Map<String, long[]> out = new HashMap<String, long[]>();
            for (long i = 0; i < tensors; i++) {
                String name = readString(in);
                int dims = readInt(in);
                long[] shape = new long[dims];
                for (int d = 0; d < dims; d++) {
                    shape[d] = readLong(in);
                }
                readInt(in);
                readLong(in);
                out.put(name, shape);
            }
            return out;
        } finally {
            in.close();
        }
    }

    private static int readInt(DataInputStream in) throws IOException {
        return Integer.reverseBytes(in.readInt());
    }

    private static long readLong(DataInputStream in) throws IOException {
        return Long.reverseBytes(in.readLong());
    }

    private static String readString(DataInputStream in) throws IOException {
        long length = readLong(in);
        if (length < 0 || length > (1 << 24)) {
            throw new IOException("字符串长度异常");
        }
        byte[] raw = new byte[(int) length];
        in.readFully(raw);
        return new String(raw, StandardCharsets.UTF_8);
    }

    private static void skipValue(DataInputStream in, int type) throws IOException {
        switch (type) {
            case 0:
            case 1:
            case 7:
                skipFully(in, 1);
                return;
            case 2:
            case 3:
                skipFully(in, 2);
                return;
            case 4:
            case 5:
            case 6:
                skipFully(in, 4);
                return;
            case 8:
                readString(in);
                return;
            case 9:
                int inner = readInt(in);
                long count = readLong(in);
                for (long i = 0; i < count; i++) {
                    skipValue(in, inner);
                }
                return;
            case 10:
            case 11:
            case 12:
                skipFully(in, 8);
                return;
            default:
                throw new IOException("未知的 GGUF 值类型 " + type);
        }
    }

    private static void skipFully(DataInputStream in, long count) throws IOException {
        long left = count;
        while (left > 0) {
            long skipped = in.skip(left);
            if (skipped <= 0) {
                if (in.read() < 0) {
                    throw new EOFException();
                }
                skipped = 1;
            }
            left -= skipped;
        }
    }

    static Map<String, long[]> readSafetensors(File file) throws IOException {
        DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(file), 1 << 16));
        try {
            long length = readLong(in);
            if (length <= 0 || length > (64L << 20)) {
                throw new IOException("文件头长度异常，不是 safetensors");
            }
            byte[] raw = new byte[(int) length];
            in.readFully(raw);
            String json = new String(raw, StandardCharsets.UTF_8);
            Map<String, long[]> out = new LinkedHashMap<String, long[]>();
            new Scanner(json, out).parse();
            return out;
        } finally {
            in.close();
        }
    }

    private static final class Scanner {
        private final String text;
        private final Map<String, long[]> out;
        private int at = 0;

        Scanner(String text, Map<String, long[]> out) {
            this.text = text;
            this.out = out;
        }

        void parse() throws IOException {
            skipSpace();
            expect('{');
            skipSpace();
            if (peek() == '}') {
                return;
            }
            while (true) {
                skipSpace();
                String key = string();
                skipSpace();
                expect(':');
                skipSpace();
                if (peek() == '{' && !"__metadata__".equals(key)) {
                    long[] shape = entry();
                    if (shape != null) {
                        out.put(key, shape);
                    }
                } else {
                    skipValue();
                }
                skipSpace();
                if (peek() == ',') {
                    at++;
                    continue;
                }
                expect('}');
                return;
            }
        }

        private long[] entry() throws IOException {
            expect('{');
            long[] shape = null;
            skipSpace();
            if (peek() == '}') {
                at++;
                return null;
            }
            while (true) {
                skipSpace();
                String key = string();
                skipSpace();
                expect(':');
                skipSpace();
                if ("shape".equals(key)) {
                    shape = numbers();
                } else {
                    skipValue();
                }
                skipSpace();
                if (peek() == ',') {
                    at++;
                    continue;
                }
                expect('}');
                return shape;
            }
        }

        private long[] numbers() throws IOException {
            expect('[');
            List<Long> values = new ArrayList<Long>();
            skipSpace();
            while (peek() != ']') {
                int start = at;
                while (at < text.length() && (Character.isDigit(text.charAt(at)) || text.charAt(at) == '-')) {
                    at++;
                }
                if (start == at) {
                    throw new IOException("形状里有非数字");
                }
                values.add(Long.valueOf(Long.parseLong(text.substring(start, at))));
                skipSpace();
                if (peek() == ',') {
                    at++;
                    skipSpace();
                }
            }
            at++;
            long[] shape = new long[values.size()];
            for (int i = 0; i < shape.length; i++) {
                shape[i] = values.get(i).longValue();
            }
            return shape;
        }

        private void skipValue() throws IOException {
            char c = peek();
            if (c == '"') {
                string();
                return;
            }
            if (c == '{' || c == '[') {
                char open = c;
                char close = c == '{' ? '}' : ']';
                int depth = 0;
                while (at < text.length()) {
                    char d = text.charAt(at);
                    if (d == '"') {
                        string();
                        continue;
                    }
                    if (d == open) {
                        depth++;
                    } else if (d == close) {
                        depth--;
                        if (depth == 0) {
                            at++;
                            return;
                        }
                    }
                    at++;
                }
                throw new IOException("JSON 不完整");
            }
            while (at < text.length() && ",}]".indexOf(text.charAt(at)) < 0) {
                at++;
            }
        }

        private String string() throws IOException {
            expect('"');
            StringBuilder sb = new StringBuilder();
            while (at < text.length()) {
                char c = text.charAt(at++);
                if (c == '"') {
                    return sb.toString();
                }
                if (c == '\\' && at < text.length()) {
                    sb.append(text.charAt(at++));
                } else {
                    sb.append(c);
                }
            }
            throw new IOException("JSON 字符串不完整");
        }

        private void expect(char c) throws IOException {
            if (peek() != c) {
                throw new IOException("JSON 在位置 " + at + " 应为 " + c);
            }
            at++;
        }

        private char peek() {
            return at < text.length() ? text.charAt(at) : '\0';
        }

        private void skipSpace() {
            while (at < text.length() && Character.isWhitespace(text.charAt(at))) {
                at++;
            }
        }
    }
}
