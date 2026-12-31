package com.at2i.node;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;

import java.io.File;

public class PictureCheck {

    public static final String TAG = "at2i";

    private static final int BLOCKS = 16;

    private PictureCheck() {
    }

    public static boolean looksWrong(int[] argb, int width, int height) {
        if (argb == null || width < 64 || height < 64) {
            return false;
        }
        if ((long) width * (long) height > (long) argb.length) {
            return false;
        }
        if (looksLikeNoise(argb, width, height)) {
            return true;
        }
        return tooFewColors(argb, width, height);
    }

    public static boolean looksWrong(File file) {
        Bitmap bitmap = BitmapFactory.decodeFile(file.getAbsolutePath());
        if (bitmap == null) {
            return false;
        }
        try {
            int width = bitmap.getWidth();
            int height = bitmap.getHeight();
            if (width < 64 || height < 64) {
                return false;
            }
            int[] pixels = new int[width * height];
            bitmap.getPixels(pixels, 0, width, 0, 0, width, height);
            return looksWrong(pixels, width, height);
        } finally {
            bitmap.recycle();
        }
    }

    private static boolean tooFewColors(int[] pixels, int width, int height) {
        final java.util.HashSet<Integer> seen = new java.util.HashSet<>();
        int stepX = Math.max(1, width / 128);
        int stepY = Math.max(1, height / 128);
        for (int y = 0; y < height; y += stepY) {
            int row = y * width;
            for (int x = 0; x < width; x += stepX) {
                seen.add(pixels[row + x]);
            }
        }
        return seen.size() < 2000;
    }

    public static boolean looksLikeNoise(File file) {
        Bitmap bitmap = BitmapFactory.decodeFile(file.getAbsolutePath());
        if (bitmap == null) {
            return false;
        }
        try {
            int width = bitmap.getWidth();
            int height = bitmap.getHeight();
            if (width < BLOCKS || height < BLOCKS) {
                return false;
            }
            int[] pixels = new int[width * height];
            bitmap.getPixels(pixels, 0, width, 0, 0, width, height);
            return looksLikeNoise(pixels, width, height);
        } finally {
            bitmap.recycle();
        }
    }

    private static boolean looksLikeNoise(int[] pixels, int width, int height) {
        double full = deviation(pixels, width, height, 128);
        double small = deviation(pixels, width, height, BLOCKS);
        if (full < 1.0) {
            return false;
        }
        return small / full < 0.6;
    }

    private static double deviation(int[] pixels, int width, int height, int blocks) {
        int stepX = Math.max(1, width / blocks);
        int stepY = Math.max(1, height / blocks);
        double sum = 0.0;
        double squares = 0.0;
        long count = 0;
        for (int y = 0; y < height; y += stepY) {
            int row = y * width;
            for (int x = 0; x < width; x += stepX) {
                int pixel = pixels[row + x];
                int gray = (int) (0.299 * ((pixel >> 16) & 0xFF) + 0.587 * ((pixel >> 8) & 0xFF) + 0.114 * (pixel & 0xFF));
                sum += gray;
                squares += (double) gray * gray;
                count++;
            }
        }
        if (count == 0) {
            return 0.0;
        }
        double mean = sum / count;
        double variance = squares / count - mean * mean;
        return variance > 0.0 ? Math.sqrt(variance) : 0.0;
    }
}
