package com.at2i.node.vk;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

public final class HadConvRot {

    private HadConvRot() {
    }

    public static void inverseRegularHadamardInPlace(float[] vec, int offset, int groupSize) {
        if (groupSize < 4 || (groupSize & (groupSize - 1)) != 0) {
            throw new IllegalArgumentException("Bad groupSize: " + groupSize);
        }
        int stride = 1;
        while (stride < groupSize) {
            int step = stride * 4;
            if (step > groupSize) {
                throw new IllegalArgumentException("groupSize must be a power of 4: " + groupSize);
            }
            for (int base = 0; base < groupSize; base += step) {
                for (int j = 0; j < stride; j++) {
                    int i0 = offset + base + j;
                    int i1 = i0 + stride;
                    int i2 = i1 + stride;
                    int i3 = i2 + stride;
                    float a = vec[i0];
                    float b = vec[i1];
                    float c = vec[i2];
                    float d = vec[i3];
                    vec[i0] = a + b + c - d;
                    vec[i1] = a + b - c + d;
                    vec[i2] = a - b + c + d;
                    vec[i3] = -a + b + c + d;
                }
            }
            stride = step;
        }
        float invNorm = (float) (1.0 / Math.sqrt((double) groupSize));
        for (int i = 0; i < groupSize; i++) {
            vec[offset + i] *= invNorm;
        }
    }

    public static float[] lookupEmbedRows(
            File embedFile,
            int[] tokenIds,
            int paddedSeqLen,
            int hiddenSize,
            int convrotGroupSize) throws IOException {
        RandomAccessFile raf = new RandomAccessFile(embedFile, "r");
        try {
            byte[] hdr = new byte[16];
            raf.readFully(hdr);
            ByteBuffer hb = ByteBuffer.wrap(hdr).order(ByteOrder.LITTLE_ENDIAN);
            int magic = hb.getInt();
            int vocabSize = hb.getInt();
            int dim = hb.getInt();
            int gs = hb.getInt();
            if (magic != 0x454D4231) {
                throw new IOException("Bad embed bin magic: " + Integer.toHexString(magic));
            }
            if (dim != hiddenSize) {
                throw new IOException("Embed dim mismatch: got " + dim + " expected " + hiddenSize);
            }
            if (convrotGroupSize > 0 && gs != convrotGroupSize) {
                throw new IOException("Embed convrot gs mismatch: got " + gs + " expected " + convrotGroupSize);
            }
            long scalesOffset = 16L;
            long weightsOffset = scalesOffset + (long) vocabSize * 4L;
            float[] out = new float[paddedSeqLen * hiddenSize];
            byte[] rowBytes = new byte[hiddenSize];
            byte[] scBytes = new byte[4];
            int count = Math.min(tokenIds.length, paddedSeqLen);
            for (int t = 0; t < count; t++) {
                int tid = tokenIds[t];
                if (tid < 0 || tid >= vocabSize) {
                    throw new IOException("Token id out of range: " + tid);
                }
                raf.seek(scalesOffset + (long) tid * 4L);
                raf.readFully(scBytes);
                float scale = ByteBuffer.wrap(scBytes).order(ByteOrder.LITTLE_ENDIAN).getFloat();
                raf.seek(weightsOffset + (long) tid * (long) hiddenSize);
                raf.readFully(rowBytes);
                int dst = t * hiddenSize;
                for (int c = 0; c < hiddenSize; c++) {
                    out[dst + c] = ((float) rowBytes[c]) * scale;
                }
                if (gs >= 4) {
                    for (int g = 0; g < hiddenSize; g += gs) {
                        inverseRegularHadamardInPlace(out, dst + g, gs);
                    }
                }
            }
            return out;
        } finally {
            raf.close();
        }
    }
}
