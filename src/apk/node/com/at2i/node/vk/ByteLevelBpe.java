package com.at2i.node.vk;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public final class ByteLevelBpe {

    private static final String SPLIT_REGEX =
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

    private final Map<String, Integer> vocab;
    private final Map<Long, Integer> mergeRanks;
    private final AddedToken[] addedTokens;
    private final String[] byteToChar;
    private final Pattern splitPattern;

    private static final class AddedToken {
        final String content;
        final int id;

        AddedToken(String content, int id) {
            this.content = content;
            this.id = id;
        }
    }

    private ByteLevelBpe(
            Map<String, Integer> vocab,
            Map<Long, Integer> mergeRanks,
            AddedToken[] addedTokens) {
        this.vocab = vocab;
        this.mergeRanks = mergeRanks;
        this.addedTokens = addedTokens;
        this.byteToChar = buildByteToChar();
        this.splitPattern = Pattern.compile(SPLIT_REGEX);
    }

    private static String[] buildByteToChar() {
        boolean[] keep = new boolean[256];
        for (int b = 33; b <= 126; b++) {
            keep[b] = true;
        }
        for (int b = 161; b <= 172; b++) {
            keep[b] = true;
        }
        for (int b = 174; b <= 255; b++) {
            keep[b] = true;
        }
        String[] table = new String[256];
        int extra = 0;
        for (int b = 0; b < 256; b++) {
            if (keep[b]) {
                table[b] = String.valueOf((char) b);
            } else {
                table[b] = String.valueOf((char) (256 + extra));
                extra++;
            }
        }
        return table;
    }

    private static long pairKey(int left, int right) {
        return (((long) left) << 32) | (right & 0xFFFFFFFFL);
    }

    public static ByteLevelBpe load(File file) throws IOException {
        FileInputStream fis = new FileInputStream(file);
        try {
            return load(fis);
        } finally {
            fis.close();
        }
    }

    public static ByteLevelBpe load(InputStream in) throws IOException {
        JsonStream jr = new JsonStream(new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8), 65536));
        Map<String, Integer> vocab = new HashMap<>(300000, 0.75f);
        List<AddedToken> addedList = new ArrayList<>();
        List<String[]> rawMerges = new ArrayList<>(260000);

        jr.expect('{');
        if (jr.peek() != '}') {
            while (true) {
                String key = jr.readString();
                jr.expect(':');
                if ("added_tokens".equals(key)) {
                    readAddedTokens(jr, addedList, vocab);
                } else if ("model".equals(key)) {
                    readModel(jr, vocab, rawMerges);
                } else {
                    jr.skipValue();
                }
                int sep = jr.nextNonWs();
                if (sep == ',') {
                    continue;
                }
                if (sep == '}') {
                    break;
                }
                throw new IOException("Expected , or } in tokenizer root, got: " + (char) sep);
            }
        } else {
            jr.nextNonWs();
        }

        Map<Long, Integer> mergeRanks = new HashMap<>(rawMerges.size() * 2, 0.75f);
        for (int i = 0; i < rawMerges.size(); i++) {
            String[] pair = rawMerges.get(i);
            Integer aId = vocab.get(pair[0]);
            Integer bId = vocab.get(pair[1]);
            if (aId != null && bId != null) {
                mergeRanks.put(pairKey(aId, bId), i);
            }
        }

        AddedToken[] added = addedList.toArray(new AddedToken[0]);
        Arrays.sort(added, new Comparator<AddedToken>() {
            @Override
            public int compare(AddedToken x, AddedToken y) {
                return Integer.compare(y.content.length(), x.content.length());
            }
        });
        return new ByteLevelBpe(vocab, mergeRanks, added);
    }

    private static void readAddedTokens(JsonStream jr, List<AddedToken> added, Map<String, Integer> vocab) throws IOException {
        jr.expect('[');
        if (jr.peek() == ']') {
            jr.nextNonWs();
            return;
        }
        while (true) {
            jr.expect('{');
            int id = -1;
            String content = null;
            if (jr.peek() != '}') {
                while (true) {
                    String k = jr.readString();
                    jr.expect(':');
                    if ("id".equals(k)) {
                        id = (int) jr.readLong();
                    } else if ("content".equals(k)) {
                        content = jr.readString();
                    } else {
                        jr.skipValue();
                    }
                    int s = jr.nextNonWs();
                    if (s == ',') {
                        continue;
                    }
                    if (s == '}') {
                        break;
                    }
                    throw new IOException("Bad added_token object");
                }
            } else {
                jr.nextNonWs();
            }
            if (content != null && id >= 0) {
                added.add(new AddedToken(content, id));
                vocab.put(content, id);
            }
            int sep = jr.nextNonWs();
            if (sep == ',') {
                continue;
            }
            if (sep == ']') {
                break;
            }
            throw new IOException("Bad added_tokens array");
        }
    }

    private static void readModel(JsonStream jr, Map<String, Integer> vocab, List<String[]> rawMerges) throws IOException {
        jr.expect('{');
        if (jr.peek() == '}') {
            jr.nextNonWs();
            return;
        }
        while (true) {
            String key = jr.readString();
            jr.expect(':');
            if ("vocab".equals(key)) {
                jr.expect('{');
                if (jr.peek() != '}') {
                    while (true) {
                        String tok = jr.readString();
                        jr.expect(':');
                        int id = (int) jr.readLong();
                        vocab.put(tok, id);
                        int s = jr.nextNonWs();
                        if (s == ',') {
                            continue;
                        }
                        if (s == '}') {
                            break;
                        }
                        throw new IOException("Bad vocab object");
                    }
                } else {
                    jr.nextNonWs();
                }
            } else if ("merges".equals(key)) {
                jr.expect('[');
                if (jr.peek() != ']') {
                    while (true) {
                        int ch = jr.peek();
                        if (ch == '[') {
                            jr.nextNonWs();
                            String a = jr.readString();
                            jr.expect(',');
                            String b = jr.readString();
                            jr.expect(']');
                            rawMerges.add(new String[]{a, b});
                        } else {
                            String line = jr.readString();
                            int sp = line.indexOf(' ');
                            if (sp > 0) {
                                rawMerges.add(new String[]{line.substring(0, sp), line.substring(sp + 1)});
                            }
                        }
                        int s = jr.nextNonWs();
                        if (s == ',') {
                            continue;
                        }
                        if (s == ']') {
                            break;
                        }
                        throw new IOException("Bad merges array");
                    }
                } else {
                    jr.nextNonWs();
                }
            } else {
                jr.skipValue();
            }
            int sep = jr.nextNonWs();
            if (sep == ',') {
                continue;
            }
            if (sep == '}') {
                break;
            }
            throw new IOException("Bad model object");
        }
    }

    public int[] encode(String text) {
        List<Integer> out = new ArrayList<>(64);
        int pos = 0;
        int len = text.length();
        while (pos < len) {
            int bestIdx = -1;
            int bestLen = 0;
            for (int i = 0; i < addedTokens.length; i++) {
                AddedToken at = addedTokens[i];
                if (text.startsWith(at.content, pos)) {
                    bestIdx = at.id;
                    bestLen = at.content.length();
                    break;
                }
            }
            if (bestIdx >= 0) {
                out.add(bestIdx);
                pos += bestLen;
                continue;
            }
            int nextSpecial = len;
            for (int i = 0; i < addedTokens.length; i++) {
                int hit = text.indexOf(addedTokens[i].content, pos);
                if (hit >= 0 && hit < nextSpecial) {
                    nextSpecial = hit;
                }
            }
            String chunk = text.substring(pos, nextSpecial);
            encodeNormalChunk(chunk, out);
            pos = nextSpecial;
        }
        int[] ids = new int[out.size()];
        for (int i = 0; i < out.size(); i++) {
            ids[i] = out.get(i);
        }
        return ids;
    }

    private void encodeNormalChunk(String chunk, List<Integer> out) {
        if (chunk.isEmpty()) {
            return;
        }
        String norm = Normalizer.normalize(chunk, Normalizer.Form.NFC);
        Matcher m = splitPattern.matcher(norm);
        while (m.find()) {
            String piece = m.group();
            byte[] utf8 = piece.getBytes(StandardCharsets.UTF_8);
            if (utf8.length == 0) {
                continue;
            }
            StringBuilder full = new StringBuilder(utf8.length * 2);
            for (int i = 0; i < utf8.length; i++) {
                full.append(byteToChar[utf8[i] & 0xFF]);
            }
            Integer direct = vocab.get(full.toString());
            if (direct != null) {
                out.add(direct);
                continue;
            }
            String[] syms = new String[utf8.length];
            int[] ids = new int[utf8.length];
            int n = 0;
            for (int i = 0; i < utf8.length; i++) {
                String s = byteToChar[utf8[i] & 0xFF];
                Integer id = vocab.get(s);
                if (id != null) {
                    syms[n] = s;
                    ids[n] = id;
                    n++;
                }
            }
            while (n > 1) {
                int bestRank = Integer.MAX_VALUE;
                int bestPos = -1;
                for (int i = 0; i < n - 1; i++) {
                    Integer rank = mergeRanks.get(pairKey(ids[i], ids[i + 1]));
                    if (rank != null && rank < bestRank) {
                        bestRank = rank;
                        bestPos = i;
                    }
                }
                if (bestPos < 0) {
                    break;
                }
                String merged = syms[bestPos] + syms[bestPos + 1];
                Integer mergedId = vocab.get(merged);
                if (mergedId == null) {
                    break;
                }
                syms[bestPos] = merged;
                ids[bestPos] = mergedId;
                for (int i = bestPos + 1; i < n - 1; i++) {
                    syms[i] = syms[i + 1];
                    ids[i] = ids[i + 1];
                }
                n--;
            }
            for (int i = 0; i < n; i++) {
                out.add(ids[i]);
            }
        }
    }

    public static String formatMossPrompt(String prompt) {
        return "<|im_start|>user\n" + (prompt == null ? "" : prompt.trim()) + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
    }

    public int[] encodeMossPrompt(String prompt, int maxTokens) {
        int[] prefix = encode("<|im_start|>user\n");
        int[] suffix = encode("<|im_end|>\n<|im_start|>assistant\n<think>\n");
        int[] body = encode(prompt == null ? "" : prompt.trim());
        int total = prefix.length + body.length + suffix.length;
        int bodyKeep = body.length;
        if (maxTokens > 0 && total > maxTokens) {
            bodyKeep = Math.max(0, maxTokens - prefix.length - suffix.length);
        }
        int outLen = prefix.length + bodyKeep + suffix.length;
        if (maxTokens > 0 && outLen > maxTokens) {
            outLen = maxTokens;
        }
        int[] out = new int[outLen];
        int p = 0;
        for (int i = 0; i < prefix.length && p < outLen; i++) {
            out[p++] = prefix[i];
        }
        for (int i = 0; i < bodyKeep && p < outLen; i++) {
            out[p++] = body[i];
        }
        for (int i = 0; i < suffix.length && p < outLen; i++) {
            out[p++] = suffix[i];
        }
        return out;
    }

    private static final class JsonStream {
        private final Reader r;
        private int buf = -2;

        JsonStream(Reader r) {
            this.r = r;
        }

        private int readChar() throws IOException {
            if (buf != -2) {
                int c = buf;
                buf = -2;
                return c;
            }
            return r.read();
        }

        private void unread(int c) {
            buf = c;
        }

        int nextNonWs() throws IOException {
            while (true) {
                int c = readChar();
                if (c < 0) {
                    return -1;
                }
                if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                    return c;
                }
            }
        }

        int peek() throws IOException {
            int c = nextNonWs();
            unread(c);
            return c;
        }

        void expect(char expected) throws IOException {
            int c = nextNonWs();
            if (c != expected) {
                throw new IOException("Expected '" + expected + "' got '" + (char) c + "' (" + c + ")");
            }
        }

        String readString() throws IOException {
            int first = nextNonWs();
            if (first != '"') {
                throw new IOException("Expected '\"' got '" + (char) first + "'");
            }
            StringBuilder sb = new StringBuilder(16);
            while (true) {
                int c = readChar();
                if (c < 0) {
                    throw new IOException("EOF in string");
                }
                if (c == '"') {
                    return sb.toString();
                }
                if (c == '\\') {
                    int e = readChar();
                    if (e == '"' || e == '\\' || e == '/') {
                        sb.append((char) e);
                    } else if (e == 'b') {
                        sb.append('\b');
                    } else if (e == 'f') {
                        sb.append('\f');
                    } else if (e == 'n') {
                        sb.append('\n');
                    } else if (e == 'r') {
                        sb.append('\r');
                    } else if (e == 't') {
                        sb.append('\t');
                    } else if (e == 'u') {
                        int val = 0;
                        for (int i = 0; i < 4; i++) {
                            int h = readChar();
                            int d = Character.digit(h, 16);
                            if (d < 0) {
                                throw new IOException("Bad hex escape");
                            }
                            val = (val << 4) | d;
                        }
                        sb.append((char) val);
                    } else {
                        throw new IOException("Bad escape: \\" + (char) e);
                    }
                } else {
                    sb.append((char) c);
                }
            }
        }

        long readLong() throws IOException {
            int c = nextNonWs();
            boolean neg = false;
            if (c == '-') {
                neg = true;
                c = readChar();
            }
            long val = 0;
            while (c >= '0' && c <= '9') {
                val = val * 10 + (c - '0');
                c = readChar();
            }
            unread(c);
            return neg ? -val : val;
        }

        void skipValue() throws IOException {
            int c = nextNonWs();
            if (c == '"') {
                unread(c);
                readString();
            } else if (c == '{') {
                if (peek() == '}') {
                    nextNonWs();
                    return;
                }
                while (true) {
                    readString();
                    expect(':');
                    skipValue();
                    int s = nextNonWs();
                    if (s == ',') {
                        continue;
                    }
                    if (s == '}') {
                        return;
                    }
                    throw new IOException("Bad object skip");
                }
            } else if (c == '[') {
                if (peek() == ']') {
                    nextNonWs();
                    return;
                }
                while (true) {
                    skipValue();
                    int s = nextNonWs();
                    if (s == ',') {
                        continue;
                    }
                    if (s == ']') {
                        return;
                    }
                    throw new IOException("Bad array skip");
                }
            } else {
                while (true) {
                    int n = readChar();
                    if (n < 0 || n == ',' || n == '}' || n == ']' || n == ' ' || n == '\t' || n == '\r' || n == '\n') {
                        unread(n);
                        return;
                    }
                }
            }
        }
    }
}
