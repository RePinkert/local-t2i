package com.at2i.node.vk;

public final class NativeCompiler {

    static {
        System.loadLibrary("at2i_compiler");
    }

    public interface ProgressListener {
        void onProgress(long done, long total, String message);
    }

    private NativeCompiler() {
    }

    public static native void nativeResetCancel();

    public static native void nativeCancel();

    public static native String nativeInspectFd(int fd, String displayName, long knownSize);

    public static native String nativeCompilePteFd(
            int srcFd,
            String at2tGzPath,
            String outPtePath,
            int layerBase,
            String prefixOverride,
            boolean hasConvrotOverride,
            boolean forceConvrot,
            int convrotGsOverride,
            ProgressListener listener);

    public static native String nativeCompileEmbedBinFd(
            int srcFd,
            String outBinPath,
            String embedPrefixOverride,
            boolean hasConvrotOverride,
            boolean forceConvrot,
            int convrotGsOverride,
            ProgressListener listener);

    public static native String nativeCompileVaeBnFd(
            int srcFd,
            String outBinPath,
            String vaePrefixOverride);

    public static native String nativeRepackDit(
            String srcPtePath,
            String srcAt2tGz,
            String dstAt2tGz,
            String dstPtePath,
            ProgressListener listener);

    public static native String nativeCompilePteWithLorasFd(
            int srcFd,
            String at2tGzPath,
            String outPtePath,
            int layerBase,
            String prefixOverride,
            boolean hasConvrotOverride,
            boolean forceConvrot,
            int convrotGsOverride,
            int[] loraFds,
            float[] loraStrengths,
            ProgressListener listener);

    public static native String nativeCompileDitLoraFromPte(
            String basePtePath,
            String at2tGzPath,
            String outPtePath,
            int layerBase,
            int[] loraFds,
            float[] loraStrengths,
            ProgressListener listener);

    public static native String nativeCompileDitLoraBypassFromPte(
            String basePtePath,
            String baseAt2tGzPath,
            String loraAt2tGzPath,
            String outPtePath,
            int layerBase,
            int[] loraFds,
            float[] loraStrengths,
            ProgressListener listener);

    public static native String nativeCompileDitW8CacheFd(
            int srcFd,
            String outW8Path,
            int[] loraFds,
            float[] loraStrengths,
            ProgressListener listener);

    public static native String nativeRepackQuant(
            String srcPtePath,
            String srcAt2tGz,
            String dstAt2tGz,
            String dstPtePath,
            ProgressListener listener);

    public static native String nativeSha256Fd(int fd, ProgressListener listener);
}
