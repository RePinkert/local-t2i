package com.at2i.node.vk;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public final class MossScheduler {

    public static final class Schedule {
        public final float[] sigmas;
        public final float[] timesteps;

        public Schedule(float[] sigmas, float[] timesteps) {
            this.sigmas = sigmas;
            this.timesteps = timesteps;
        }
    }

    private MossScheduler() {
    }

    private static float[] buildGrid(int count, float shift, int total) {
        double lower = shift / (total + shift - 1.0);
        float[] out = new float[count];
        for (int i = 0; i < count; i++) {
            double frac = count > 1 ? ((double) i / (double) (count - 1)) : 0.0;
            double v = 1.0 + (lower - 1.0) * frac;
            out[i] = (float) ((shift * v) / (1.0 + (shift - 1.0) * v));
        }
        return out;
    }

    public static Schedule build(int numSteps, int total, float shift, float trainingShift) {
        float[] sigmas = buildGrid(numSteps, shift, total);
        float[] trainDesc = buildGrid(total, trainingShift, total);
        float[] training = new float[total];
        for (int i = 0; i < total; i++) {
            training[i] = trainDesc[total - 1 - i];
        }
        List<Float> snapped = new ArrayList<>(numSteps);
        for (int i = 0; i < sigmas.length; i++) {
            float s = sigmas[i];
            int lo = 0;
            int hi = total;
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                if (training[mid] < s) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            int upper = Math.min(lo, total - 1);
            int lower = Math.max(upper - 1, 0);
            int nearest = (Math.abs(s - training[lower]) <= Math.abs(training[upper] - s)) ? lower : upper;
            float val = training[nearest];
            if (snapped.isEmpty() || snapped.get(snapped.size() - 1) != val) {
                snapped.add(val);
            }
        }
        int n = snapped.size();
        float[] sigExt = new float[n + 1];
        float[] ts = new float[n];
        for (int i = 0; i < n; i++) {
            float v = snapped.get(i);
            sigExt[i] = v;
            ts[i] = v * (float) total;
        }
        sigExt[n] = 0.0f;
        return new Schedule(sigExt, ts);
    }

    public static float[] buildMossRope(int height, int width, int textLen, int headDim, double base) {
        return buildMossRope(height, width, textLen, textLen, headDim, base);
    }

    public static float[] buildMossRope(int height, int width, int textLen, int validTextLen, int headDim, double base) {
        int numBands = headDim / 8;
        float[] bands = new float[numBands];
        for (int i = 0; i < numBands; i++) {
            bands[i] = (float) (1.0 / Math.pow(base, (double) i / (double) numBands));
        }
        int hw = height * width;
        int totalSeq = hw + textLen;
        int half = headDim / 2;
        float[] out = new float[totalSeq * headDim];
        float hMid = (height - 1) / 2.0f;
        float wMid = (width - 1) / 2.0f;
        float imgF = (float) Math.max(0, Math.min(validTextLen, textLen));
        int idx = 0;
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                float[] pos = new float[]{0.0f, imgF, h - hMid, w - wMid};
                writeRopeRow(out, idx * headDim, pos, bands, half);
                idx++;
            }
        }
        for (int t = 0; t < textLen; t++) {
            float[] pos = new float[]{0.0f, (float) t, 0.0f, 0.0f};
            writeRopeRow(out, idx * headDim, pos, bands, half);
            idx++;
        }
        return out;
    }

    private static void writeRopeRow(float[] out, int offset, float[] pos, float[] bands, int half) {
        int k = 0;
        for (int d = 0; d < 4; d++) {
            float p = pos[d];
            for (int b = 0; b < bands.length; b++) {
                double phase = (double) p * (double) bands[b];
                out[offset + k] = (float) Math.sin(phase);
                out[offset + half + k] = (float) Math.cos(phase);
                k++;
            }
        }
    }

    public static float[] sliceTextRope(float[] fullRope, int hw, int textLen, int headDim) {
        float[] out = new float[textLen * headDim];
        System.arraycopy(fullRope, hw * headDim, out, 0, textLen * headDim);
        return out;
    }

    public static float[] initialNoise(int size, long seed) {
        Random rng = new Random(seed);
        float[] out = new float[size];
        for (int i = 0; i < size; i++) {
            out[i] = (float) rng.nextGaussian();
        }
        return out;
    }

    public static byte[] buildAttnMask(int hw, int textLen, int validTextLen) {
        byte[] mask = new byte[hw + textLen];
        int limit = hw + Math.min(validTextLen, textLen);
        for (int i = 0; i < limit; i++) {
            mask[i] = 1;
        }
        return mask;
    }
}
