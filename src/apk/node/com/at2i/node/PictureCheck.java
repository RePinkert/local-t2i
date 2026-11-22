package com.at2i.node;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;

import java.io.File;

public class PictureCheck {

    public static final String TAG = "at2i";

    private static final int BLOCKS = 16;

    private PictureCheck() {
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
            double full = deviation(bitmap, width, height, 1);
            double small = deviation(bitmap, width, height, BLOCKS);
            if (full < 1.0) {
                return false;
            }
            return small / full < 0.6;
        } finally {
            bitmap.recycle();
        }
    }

    private static double deviation(Bitmap bitmap, int width, int height, int blocks) {
        int stepX = Math.max(1, width / blocks);
        int stepY = Math.max(1, height / blocks);
        double sum = 0.0;
        double squares = 0.0;
        long count = 0;
        for (int y = 0; y < height; y += stepY) {
            for (int x = 0; x < width; x += stepX) {
                int pixel = bitmap.getPixel(x, y);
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
