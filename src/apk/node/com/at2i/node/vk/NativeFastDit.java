package com.at2i.node.vk;

import java.nio.Buffer;
import java.nio.ByteBuffer;

public final class NativeFastDit {

    private static volatile boolean loaded = false;
    private static volatile Boolean cachedAvailable = null;

    static {
        try {
            System.loadLibrary("c++_shared");
        } catch (Throwable ignored) {
        }
        try {
            System.loadLibrary("at2i_fast_dit");
            loaded = true;
        } catch (Throwable ignored) {
            loaded = false;
        }
    }

    public interface ProgressListener {
        void onProgress(int done, int total, String message);
    }

    private NativeFastDit() {
    }

    public static boolean isLoaded() {
        return loaded;
    }

    public static boolean isAvailable() {
        if (!loaded) {
            return false;
        }
        Boolean c = cachedAvailable;
        if (c != null) {
            return c.booleanValue();
        }
        boolean ok = false;
        try {
            ok = nativeIsAvailable();
        } catch (Throwable ignored) {
            ok = false;
        }
        cachedAvailable = Boolean.valueOf(ok);
        return ok;
    }

    public static native boolean nativeIsAvailable();

    public static native ByteBuffer nativeAllocDirect(long bytes);

    public static native void nativeFreeDirect(ByteBuffer buf);

    public static native void nativeResetCancel();

    public static native void nativeCancel();

    public static native long nativeOpen(String w8Path);

    public static native void nativeClose(long handle);

    public static native String nativeSwitchWeights(long handle, String w8Path);

    public static native String nativePrepare(long handle, int hw, int validText);

    public static native String nativeRunPass(
            long handle,
            Buffer xDirectBuf,
            float[] rope,
            Buffer modDirectBuf,
            int hw,
            int validText,
            ProgressListener listener);
}
