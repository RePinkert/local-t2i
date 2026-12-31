package com.at2i.node;

import android.content.ContentResolver;
import android.content.ContentUris;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.os.Environment;
import android.provider.MediaStore;

import org.json.JSONObject;

import java.io.FileNotFoundException;
import java.io.OutputStream;
import java.security.MessageDigest;

public final class AlbumStore {

    private static final Object LOCK = new Object();

    private AlbumStore() {
    }

    public static String displayName(byte[] raw) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        byte[] hash = digest.digest(raw);
        StringBuilder hex = new StringBuilder();
        for (int i = 0; i < 8; i++) {
            int value = hash[i] & 0xFF;
            if (value < 16) {
                hex.append('0');
            }
            hex.append(Integer.toHexString(value));
        }
        return "at2i-" + hex.toString() + ".png";
    }

    public static JSONObject save(Context context, byte[] raw) throws Exception {
        if (raw == null || raw.length == 0) {
            throw new IllegalArgumentException("no image");
        }
        String displayName = displayName(raw);
        ContentResolver resolver = context.getContentResolver();
        Uri collection = MediaStore.Images.Media.EXTERNAL_CONTENT_URI;
        synchronized (LOCK) {
            Uri existing = findExisting(resolver, collection, displayName);
            if (existing != null) {
                return result(existing, displayName, raw.length, true);
            }
            ContentValues values = new ContentValues();
            values.put(MediaStore.Images.Media.DISPLAY_NAME, displayName);
            values.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
            values.put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/at2i");
            Uri uri = resolver.insert(collection, values);
            if (uri == null) {
                throw new FileNotFoundException("the album refused the picture");
            }
            OutputStream output = resolver.openOutputStream(uri);
            if (output == null) {
                throw new FileNotFoundException("the album stream is not available");
            }
            try {
                output.write(raw);
                output.flush();
            } finally {
                output.close();
            }
            return result(uri, displayName, raw.length, false);
        }
    }

    private static Uri findExisting(ContentResolver resolver, Uri collection, String displayName) {
        Cursor cursor = null;
        try {
            cursor = resolver.query(collection, new String[]{MediaStore.Images.Media._ID},
                    MediaStore.Images.Media.DISPLAY_NAME + "=?", new String[]{displayName}, null);
            if (cursor != null && cursor.moveToFirst()) {
                long id = cursor.getLong(0);
                return ContentUris.withAppendedId(collection, id);
            }
        } catch (Exception ignored) {
        } finally {
            if (cursor != null) {
                cursor.close();
            }
        }
        return null;
    }

    private static JSONObject result(Uri uri, String displayName, int bytes, boolean alreadyExisted) throws Exception {
        JSONObject out = new JSONObject();
        String folder = Environment.DIRECTORY_PICTURES + "/at2i";
        out.put("ok", true);
        out.put("path", folder + "/" + displayName);
        out.put("uri", uri.toString());
        out.put("display_name", displayName);
        out.put("bytes", bytes);
        out.put("already_existed", alreadyExisted);
        out.put("folder", folder);
        return out;
    }
}
