package com.at2i.node.vk;

import java.util.LinkedHashMap;
import java.util.Map;

public final class Flux2VaeTile {

    public static final int DEFAULT_TILE_UNP = 32;
    public static final int DEFAULT_STRIDE_UNP = 16;
    public static final int DEFAULT_TILE_PX = 256;
    public static final int DEFAULT_OVERLAP_PX = (DEFAULT_TILE_UNP - DEFAULT_STRIDE_UNP) * 8;

    private static final int FEATHER_CACHE_MAX = 64;
    private static final int FINALIZE_PARALLEL_MIN_PIXELS = 262144;
    private static final int FINALIZE_MAX_THREADS = 4;

    private static final LinkedHashMap<String, float[]> FEATHER_CACHE =
            new LinkedHashMap<String, float[]>(32, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<String, float[]> eldest) {
                    return size() > FEATHER_CACHE_MAX;
                }
            };

    private Flux2VaeTile() {
    }

    public static int overlapPxFor(int tileUnp, int strideUnp) {
        return Math.max(0, (tileUnp - strideUnp) * 8);
    }

    public static int featherCacheSize() {
        synchronized (FEATHER_CACHE) {
            return FEATHER_CACHE.size();
        }
    }

    public static void clearFeatherCache() {
        synchronized (FEATHER_CACHE) {
            FEATHER_CACHE.clear();
        }
    }

    public static float[] denormAndUnpatchify(
            float[] zRaw,
            int hLat,
            int wLat,
            float[] bnMean,
            float[] bnVar,
            float eps) {
        int c = 128;
        int cOut = 32;
        int hOut = hLat * 2;
        int wOut = wLat * 2;
        int hwLat = hLat * wLat;
        int hwOut = hOut * wOut;
        float[] out = new float[cOut * hwOut];
        for (int ch = 0; ch < c; ch++) {
            float std = (float) Math.sqrt((double) bnVar[ch] + (double) eps);
            float mean = bnMean[ch];
            int oc = ch / 4;
            int sub = ch % 4;
            int py = sub / 2;
            int px = sub % 2;
            int srcBase = ch * hwLat;
            int dstBase = oc * hwOut;
            for (int y = 0; y < hLat; y++) {
                int dy = (y * 2 + py) * wOut;
                int sy = y * wLat;
                for (int x = 0; x < wLat; x++) {
                    float val = zRaw[srcBase + sy + x] * std + mean;
                    out[dstBase + dy + x * 2 + px] = val;
                }
            }
        }
        return out;
    }

    public static float[] extractTile(float[] zUnp, int hUnp, int wUnp, int y0, int x0, int tileUnp) {
        int c = 32;
        int srcHw = hUnp * wUnp;
        int dstHw = tileUnp * tileUnp;
        float[] tile = new float[c * dstHw];
        for (int ch = 0; ch < c; ch++) {
            int sBase = ch * srcHw;
            int dBase = ch * dstHw;
            for (int y = 0; y < tileUnp; y++) {
                int sy = Math.min(Math.max(y0 + y, 0), hUnp - 1);
                System.arraycopy(zUnp, sBase + sy * wUnp + x0, tile, dBase + y * tileUnp, tileUnp);
            }
        }
        return tile;
    }

    public static int[] computeStarts(int total) {
        return computeStarts(total, DEFAULT_TILE_UNP, DEFAULT_STRIDE_UNP);
    }

    public static int[] computeStarts(int total, int tile, int stride) {
        if (total <= tile) {
            return new int[]{0};
        }
        int last = total - tile;
        int count = ((last + stride - 1) / stride) + 1;
        int[] starts = new int[count];
        for (int i = 0; i < count; i++) {
            int s = i * stride;
            starts[i] = Math.min(s, last);
        }
        return starts;
    }

    public static float[] buildFeatherWeights(int tilePx, int overlapPx, boolean top, boolean bottom, boolean left, boolean right) {
        int topOv = top ? overlapPx : 0;
        int bottomOv = bottom ? overlapPx : 0;
        int leftOv = left ? overlapPx : 0;
        int rightOv = right ? overlapPx : 0;
        return buildFeatherWeights(tilePx, tilePx, topOv, bottomOv, leftOv, rightOv);
    }

    public static float[] buildFeatherWeights(
            int tileH,
            int tileW,
            int topOverlap,
            int bottomOverlap,
            int leftOverlap,
            int rightOverlap) {
        int topOv = Math.max(0, topOverlap);
        int botOv = Math.max(0, bottomOverlap);
        int leftOv = Math.max(0, leftOverlap);
        int rightOv = Math.max(0, rightOverlap);
        String key = tileH + ":" + tileW + ":" + topOv + ":" + botOv + ":" + leftOv + ":" + rightOv;
        synchronized (FEATHER_CACHE) {
            float[] cached = FEATHER_CACHE.get(key);
            if (cached != null) {
                return cached;
            }
        }
        float[] wyArr = new float[tileH];
        for (int y = 0; y < tileH; y++) {
            float wy = 1.0f;
            if (topOv > 0 && y < topOv) {
                wy = Math.min(wy, (y + 0.5f) / (float) topOv);
            }
            if (botOv > 0 && y >= tileH - botOv) {
                wy = Math.min(wy, ((tileH - y) - 0.5f) / (float) botOv);
            }
            wyArr[y] = wy;
        }
        float[] wxArr = new float[tileW];
        for (int x = 0; x < tileW; x++) {
            float wx = 1.0f;
            if (leftOv > 0 && x < leftOv) {
                wx = Math.min(wx, (x + 0.5f) / (float) leftOv);
            }
            if (rightOv > 0 && x >= tileW - rightOv) {
                wx = Math.min(wx, ((tileW - x) - 0.5f) / (float) rightOv);
            }
            wxArr[x] = wx;
        }
        float[] w = new float[tileH * tileW];
        for (int y = 0; y < tileH; y++) {
            float wy = wyArr[y];
            int row = y * tileW;
            for (int x = 0; x < tileW; x++) {
                float val = wxArr[x] * wy;
                w[row + x] = val > 1e-4f ? val : 1e-4f;
            }
        }
        synchronized (FEATHER_CACHE) {
            float[] existing = FEATHER_CACHE.get(key);
            if (existing != null) {
                return existing;
            }
            FEATHER_CACHE.put(key, w);
        }
        return w;
    }

    public static void accumulateTile(
            float[] rgbAcc,
            float[] wAcc,
            int outH,
            int outW,
            float[] tileChw,
            int tilePx,
            int y0Px,
            int x0Px,
            float[] weights) {
        int outHw = outH * outW;
        int outHw2 = outHw << 1;
        int tileHw = tilePx * tilePx;
        int tileHw2 = tileHw << 1;
        int yStart = y0Px < 0 ? -y0Px : 0;
        int yEnd = Math.min(tilePx, outH - y0Px);
        int xStart = x0Px < 0 ? -x0Px : 0;
        int xEnd = Math.min(tilePx, outW - x0Px);
        for (int y = yStart; y < yEnd; y++) {
            int rowDst = (y0Px + y) * outW + x0Px;
            int rowSrc = y * tilePx;
            for (int x = xStart; x < xEnd; x++) {
                int sIdx = rowSrc + x;
                float wt = weights[sIdx];
                int dIdx = rowDst + x;
                wAcc[dIdx] += wt;
                rgbAcc[dIdx] += tileChw[sIdx] * wt;
                rgbAcc[outHw + dIdx] += tileChw[tileHw + sIdx] * wt;
                rgbAcc[outHw2 + dIdx] += tileChw[tileHw2 + sIdx] * wt;
            }
        }
    }

    public static int[] finalizeArgb(final float[] rgbAcc, final float[] wAcc, int outH, int outW) {
        final int hw = outH * outW;
        final int[] argb = new int[hw];
        int workers = Math.min(FINALIZE_MAX_THREADS, Math.max(1, Runtime.getRuntime().availableProcessors()));
        if (hw < FINALIZE_PARALLEL_MIN_PIXELS || workers <= 1 || outH < workers) {
            finalizeRange(rgbAcc, wAcc, argb, hw, 0, hw);
            return argb;
        }
        final int rowsPerBand = (outH + workers - 1) / workers;
        Thread[] threads = new Thread[workers - 1];
        final int[] starts = new int[workers - 1];
        final int[] ends = new int[workers - 1];
        final boolean[] completed = new boolean[workers - 1];
        for (int t = 0; t < workers - 1; t++) {
            final int bandIdx = t;
            final int y0 = t * rowsPerBand;
            final int y1 = Math.min(outH, y0 + rowsPerBand);
            final int startIdx = y0 * outW;
            final int endIdx = y1 * outW;
            starts[bandIdx] = startIdx;
            ends[bandIdx] = endIdx;
            threads[bandIdx] = new Thread(new Runnable() {
                @Override
                public void run() {
                    finalizeRange(rgbAcc, wAcc, argb, hw, startIdx, endIdx);
                    completed[bandIdx] = true;
                }
            });
            threads[bandIdx].start();
        }
        int lastY0 = (workers - 1) * rowsPerBand;
        if (lastY0 < outH) {
            finalizeRange(rgbAcc, wAcc, argb, hw, lastY0 * outW, hw);
        }
        boolean interrupted = false;
        for (int t = 0; t < threads.length; t++) {
            try {
                threads[t].join();
            } catch (InterruptedException ie) {
                interrupted = true;
            }
            if (!completed[t]) {
                finalizeRange(rgbAcc, wAcc, argb, hw, starts[t], ends[t]);
            }
        }
        if (interrupted) {
            Thread.currentThread().interrupt();
        }
        return argb;
    }

    private static void finalizeRange(float[] rgbAcc, float[] wAcc, int[] argb, int hw, int start, int end) {
        int gOff = hw;
        int bOff = hw << 1;
        for (int i = start; i < end; i++) {
            float w = wAcc[i];
            float inv = w > 0.0f ? (1.0f / w) : 1.0f;
            int r = Math.round((rgbAcc[i] * inv + 1.0f) * 127.5f);
            if (r < 0) {
                r = 0;
            } else if (r > 255) {
                r = 255;
            }
            int g = Math.round((rgbAcc[gOff + i] * inv + 1.0f) * 127.5f);
            if (g < 0) {
                g = 0;
            } else if (g > 255) {
                g = 255;
            }
            int b = Math.round((rgbAcc[bOff + i] * inv + 1.0f) * 127.5f);
            if (b < 0) {
                b = 0;
            } else if (b > 255) {
                b = 255;
            }
            argb[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
        }
    }

    public static int clampByte(float v) {
        int iv = Math.round(v);
        if (iv < 0) {
            return 0;
        }
        if (iv > 255) {
            return 255;
        }
        return iv;
    }

    public static boolean checkPixelHealth(int[] argb) {
        if (argb == null || argb.length == 0) {
            return false;
        }
        double sum = 0.0;
        double sumSq = 0.0;
        int min = 255;
        int max = 0;
        for (int i = 0; i < argb.length; i++) {
            int p = argb[i];
            int r = (p >> 16) & 0xFF;
            int g = (p >> 8) & 0xFF;
            int b = p & 0xFF;
            double l = (r + g + b) / 3.0;
            sum += l;
            sumSq += l * l;
            if (r < min) min = r;
            if (g < min) min = g;
            if (b < min) min = b;
            if (r > max) max = r;
            if (g > max) max = g;
            if (b > max) max = b;
        }
        double mean = sum / argb.length;
        double var = Math.max(0.0, sumSq / argb.length - mean * mean);
        double std = Math.sqrt(var);
        return (max - min) >= 8 && std >= 2.0;
    }
}
