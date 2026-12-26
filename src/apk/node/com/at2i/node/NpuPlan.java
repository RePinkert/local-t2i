package com.at2i.node;

public final class NpuPlan {

    public static final double FORWARD_SECONDS_1K = 12.3;
    public static final double LORA_SECONDS_PER_STEP_1K = 3.35;
    public static final double VAE_SECONDS_1K = 90.0;
    public static final double QNN_VAE_SECONDS_1K = 2.5;
    public static final double VAE_TILED_FACTOR = 2.2;
    public static final double FIXED_SECONDS = 5.5;
    public static final double TEXT_BASE_SECONDS = 4.0;
    public static final double TEXT_SECONDS_PER_CHAR = 0.0045;
    public static final long UNTILED_PIXEL_LIMIT = 1100000L;
    public static final int TARGET_SECONDS = 400;

    private static final double ONE_K = 1048576.0;

    private NpuPlan() {
    }

    public static int guidedSteps(String accel, int steps) {
        if ("turbo".equals(accel)) {
            return 0;
        }
        if ("full".equals(accel) || steps < 8) {
            return steps;
        }
        return Math.max(1, (int) Math.round(steps * 7.0 / 16.0));
    }

    public static String guidanceSchedule(String accel, int steps) {
        int guided = guidedSteps(accel, steps);
        if (guided <= 0 || guided >= steps) {
            return "";
        }
        return "3x" + guided + "+1x" + (steps - guided);
    }

    public static int forwards(String accel, int steps) {
        if ("turbo".equals(accel)) {
            return steps;
        }
        int guided = guidedSteps(accel, steps);
        return guided * 2 + (steps - guided);
    }

    public static boolean needsTiling(int width, int height) {
        return (long) width * (long) height > UNTILED_PIXEL_LIMIT;
    }

    public static int textSeconds(int promptChars) {
        return (int) Math.round(TEXT_BASE_SECONDS + TEXT_SECONDS_PER_CHAR * Math.max(0, promptChars));
    }

    public static int loraSeconds(int steps, int width, int height) {
        double scale = Math.pow((double) width * (double) height / ONE_K, 1.05);
        return (int) Math.round(LORA_SECONDS_PER_STEP_1K * scale * steps);
    }

    public static int seconds(String accel, int steps, int width, int height, int promptChars, boolean lora) {
        return seconds(accel, steps, width, height, promptChars, lora, false);
    }

    public static int seconds(String accel, int steps, int width, int height, int promptChars, boolean lora, boolean qnnVae) {
        double pixels = (double) width * (double) height;
        double scale = Math.pow(pixels / ONE_K, 1.05);
        double sampling = forwards(accel, steps) * FORWARD_SECONDS_1K * scale;
        double vae = qnnVae
                ? QNN_VAE_SECONDS_1K * Math.max(0.25, pixels / ONE_K)
                : VAE_SECONDS_1K * Math.pow(pixels / ONE_K, 1.2) * (needsTiling(width, height) ? VAE_TILED_FACTOR : 1.0);
        double adapter = lora ? loraSeconds(steps, width, height) : 0.0;
        double total = FIXED_SECONDS + textSeconds(promptChars) + sampling + adapter + vae + 0.5;
        return (int) Math.max(20.0, Math.min(86400.0, Math.round(total)));
    }
}
