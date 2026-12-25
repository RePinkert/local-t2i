package com.at2i.node.vk;

public final class Flux2VaeTile {

    private Flux2VaeTile() {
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
        float[] w = new float[tilePx * tilePx];
        for (int y = 0; y < tilePx; y++) {
            float wy = 1.0f;
            if (top && y < overlapPx) {
                wy = Math.min(wy, (y + 0.5f) / (float) overlapPx);
            }
            if (bottom && y >= tilePx - overlapPx) {
                wy = Math.min(wy, ((tilePx - y) - 0.5f) / (float) overlapPx);
            }
            for (int x = 0; x < tilePx; x++) {
                float wx = 1.0f;
                if (left && x < overlapPx) {
                    wx = Math.min(wx, (x + 0.5f) / (float) overlapPx);
                }
                if (right && x >= tilePx - overlapPx) {
                    wx = Math.min(wx, ((tilePx - x) - 0.5f) / (float) overlapPx);
                }
                w[y * tilePx + x] = Math.max(wx * wy, 1e-4f);
            }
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
        int tileHw = tilePx * tilePx;
        for (int y = 0; y < tilePx; y++) {
            int oy = y0Px + y;
            if (oy >= outH) {
                continue;
            }
            int rowDst = oy * outW;
            int rowSrc = y * tilePx;
            for (int x = 0; x < tilePx; x++) {
                int ox = x0Px + x;
                if (ox >= outW) {
                    continue;
                }
                float wt = weights[rowSrc + x];
                int dIdx = rowDst + ox;
                int sIdx = rowSrc + x;
                wAcc[dIdx] += wt;
                rgbAcc[dIdx] += tileChw[sIdx] * wt;
                rgbAcc[outHw + dIdx] += tileChw[tileHw + sIdx] * wt;
                rgbAcc[2 * outHw + dIdx] += tileChw[2 * tileHw + sIdx] * wt;
            }
        }
    }

    public static int[] finalizeArgb(float[] rgbAcc, float[] wAcc, int outH, int outW) {
        int hw = outH * outW;
        int[] argb = new int[hw];
        for (int i = 0; i < hw; i++) {
            float inv = wAcc[i] > 0.0f ? (1.0f / wAcc[i]) : 1.0f;
            int r = clampByte((rgbAcc[i] * inv + 1.0f) * 127.5f);
            int g = clampByte((rgbAcc[hw + i] * inv + 1.0f) * 127.5f);
            int b = clampByte((rgbAcc[2 * hw + i] * inv + 1.0f) * 127.5f);
            argb[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
        }
        return argb;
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
