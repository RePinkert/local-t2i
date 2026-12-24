package com.at2i.nodevk;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.provider.OpenableColumns;
import android.view.View;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.Toast;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;

public class MainActivity extends Activity {

    private static final String LOCAL_URL = "http://127.0.0.1:" + NodeServer.HTTP_PORT + "/";
    private static final int REQ_PICK_PACK_FILE = 4721;

    private WebView web;
    private int reloads = 0;

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(0xFF0F172A);

        web = new WebView(this);
        web.setBackgroundColor(0xFF0F172A);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.setWebViewClient(new WebViewClient() {
            @Override
            public void onPageFinished(WebView view, String url) {
                reloads = 0;
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request != null && !request.isForMainFrame()) {
                    return;
                }
                if (reloads < 12) {
                    reloads++;
                    web.postDelayed(new Runnable() {
                        @Override
                        public void run() {
                            web.loadUrl(LOCAL_URL);
                        }
                    }, 900);
                }
            }
        });
        web.addJavascriptInterface(new Bridge(), "androidVk");
        root.addView(web, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT));

        root.setOnApplyWindowInsetsListener(new View.OnApplyWindowInsetsListener() {
            @Override
            public android.view.WindowInsets onApplyWindowInsets(View v, android.view.WindowInsets insets) {
                v.setPadding(0, insets.getSystemWindowInsetTop(), 0, insets.getSystemWindowInsetBottom());
                return insets;
            }
        });
        setContentView(root);

        try {
            Intent svc = new Intent(this, NodeService.class);
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                startForegroundService(svc);
            } else {
                startService(svc);
            }
        } catch (Throwable t) {
            toast("服务启动失败：" + t.getMessage());
        }

        web.postDelayed(new Runnable() {
            @Override
            public void run() {
                web.loadUrl(LOCAL_URL);
            }
        }, 500);
    }

    private void toast(final String msg) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                Toast.makeText(MainActivity.this, msg, Toast.LENGTH_SHORT).show();
            }
        });
    }

    private String queryDisplayName(Uri uri) {
        String name = "import.bin";
        Cursor c = getContentResolver().query(uri, null, null, null, null);
        if (c != null) {
            try {
                if (c.moveToFirst()) {
                    int idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                    if (idx >= 0) {
                        String found = c.getString(idx);
                        if (found != null && !found.trim().isEmpty()) {
                            name = found.trim();
                        }
                    }
                }
            } finally {
                c.close();
            }
        }
        return name.replace("/", "_").replace("\\", "_");
    }

    private Uri saveGalleryImageToAlbum(String name) throws Exception {
        if (name.contains("/") || name.contains("..") || !name.endsWith(".png")) {
            throw new IllegalArgumentException("Invalid image name");
        }
        ModelPack pack = new ModelPack(this);
        File src = new File(pack.galleryDir(), name);
        if (!src.isFile()) {
            throw new IllegalStateException("Image not found");
        }
        byte[] raw = ModelPack.readBytes(src);
        ContentValues values = new ContentValues();
        values.put(MediaStore.Images.Media.DISPLAY_NAME, name);
        values.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
        if (Build.VERSION.SDK_INT >= 29) {
            values.put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/at2i-vk");
        }
        Uri uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
        if (uri == null) {
            return null;
        }
        OutputStream out = getContentResolver().openOutputStream(uri);
        try {
            out.write(raw);
        } finally {
            out.close();
        }
        return uri;
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, final Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK_PACK_FILE) {
            if (resultCode != RESULT_OK || data == null || data.getData() == null) {
                return;
            }
            final Uri uri = data.getData();
            new Thread(new Runnable() {
                @Override
                public void run() {
                    try {
                        String name = queryDisplayName(uri);
                        ModelPack pack = new ModelPack(MainActivity.this);
                        File dst = new File(pack.rootDir(), name);
                        File tmp = new File(pack.rootDir(), name + ".tmp");
                        InputStream in = getContentResolver().openInputStream(uri);
                        FileOutputStream fos = new FileOutputStream(tmp);
                        byte[] buf = new byte[65536];
                        try {
                            int n;
                            while ((n = in.read(buf)) >= 0) {
                                fos.write(buf, 0, n);
                            }
                        } finally {
                            fos.close();
                            in.close();
                        }
                        if (dst.exists()) {
                            dst.delete();
                        }
                        if (!tmp.renameTo(dst)) {
                            throw new IllegalStateException("rename failed");
                        }
                        toast("已导入 " + name);
                        runOnUiThread(new Runnable() {
                            @Override
                            public void run() {
                                web.evaluateJavascript("window.refreshAll && window.refreshAll()", null);
                            }
                        });
                    } catch (Exception e) {
                        toast("导入失败：" + e.getMessage());
                    }
                }
            }).start();
        }
    }

    private final class Bridge {
        @JavascriptInterface
        public void copyText(String text) {
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            cm.setPrimaryClip(ClipData.newPlainText("at2i_vk", text));
            toast("已复制");
        }

        @JavascriptInterface
        public void saveToAlbum(String fileName) {
            try {
                Uri uri = saveGalleryImageToAlbum(fileName);
                toast(uri != null ? "已保存到相册 Pictures/at2i-vk" : "保存失败");
            } catch (Exception e) {
                toast("保存失败：" + e.getMessage());
            }
        }

        @JavascriptInterface
        public void shareImage(String fileName) {
            try {
                Uri uri = saveGalleryImageToAlbum(fileName);
                if (uri == null) {
                    toast("分享失败");
                    return;
                }
                Intent send = new Intent(Intent.ACTION_SEND);
                send.setType("image/png");
                send.putExtra(Intent.EXTRA_STREAM, uri);
                send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                startActivity(Intent.createChooser(send, "分享图片"));
            } catch (Exception e) {
                toast("分享失败：" + e.getMessage());
            }
        }

        @JavascriptInterface
        public void pickModelFile() {
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("*/*");
            startActivityForResult(intent, REQ_PICK_PACK_FILE);
        }
    }
}
