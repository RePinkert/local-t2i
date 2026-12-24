package com.at2i.nodevk;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.content.res.Configuration;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.DocumentsContract;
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

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public class MainActivity extends Activity {

    private static final int REQ_PICK_FILES = 4721;
    private static final int REQ_PICK_FOLDER = 4722;

    private WebView web;
    private int reloads = 0;
    private boolean pageLoaded = false;
    private final Map<String, Uri> albumUriCache = new HashMap<String, Uri>();

    private boolean isDarkMode() {
        int mask = getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK;
        return mask == Configuration.UI_MODE_NIGHT_YES;
    }

    private String currentLocalUrl() {
        NodeServer srv = NodeService.activeServer;
        int port = NodeService.boundPort;
        if (srv != null) {
            return "http://127.0.0.1:" + port + "/?token=" + srv.sessionToken();
        }
        return "http://127.0.0.1:" + port + "/";
    }

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        int bgColor = isDarkMode() ? 0xFF102A43 : 0xFFF0F4F8;
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(bgColor);

        web = new WebView(this);
        web.setBackgroundColor(bgColor);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.setWebViewClient(new WebViewClient() {
            @Override
            public void onPageFinished(WebView view, String url) {
                reloads = 0;
                pageLoaded = true;
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request != null && !request.isForMainFrame()) {
                    return;
                }
                if (reloads < 20) {
                    reloads++;
                    web.postDelayed(new Runnable() {
                        @Override
                        public void run() {
                            web.loadUrl(currentLocalUrl());
                        }
                    }, 600);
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

        waitAndLoad(0);
    }

    private void waitAndLoad(final int attempt) {
        if (pageLoaded) {
            return;
        }
        if (NodeService.activeServer != null || attempt >= 20) {
            web.loadUrl(currentLocalUrl());
            return;
        }
        web.postDelayed(new Runnable() {
            @Override
            public void run() {
                waitAndLoad(attempt + 1);
            }
        }, 200);
    }

    private void toast(final String msg) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                Toast.makeText(MainActivity.this, msg, Toast.LENGTH_SHORT).show();
            }
        });
    }

    private void callJs(final String script) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                if (web != null) {
                    web.evaluateJavascript(script, null);
                }
            }
        });
    }

    private String queryDisplayName(Uri uri) {
        String name = "";
        try {
            Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null);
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
        } catch (Exception ignored) {
        }
        if (name.isEmpty()) {
            String last = uri.getLastPathSegment();
            if (last != null) {
                int slash = Math.max(last.lastIndexOf('/'), last.lastIndexOf(':'));
                name = slash >= 0 ? last.substring(slash + 1) : last;
            }
        }
        name = CompiledStore.safeName(name.replace("/", "_").replace("\\", "_"));
        return name.isEmpty() ? "model.safetensors" : name;
    }

    private long queryFileSize(Uri uri) {
        try {
            Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.SIZE}, null, null, null);
            if (c != null) {
                try {
                    if (c.moveToFirst()) {
                        int idx = c.getColumnIndex(OpenableColumns.SIZE);
                        if (idx >= 0 && !c.isNull(idx)) {
                            return c.getLong(idx);
                        }
                    }
                } finally {
                    c.close();
                }
            }
        } catch (Exception ignored) {
        }
        return -1L;
    }

    private Uri saveGalleryImageToAlbum(String name) throws Exception {
        File src = CompiledStore.galleryFileIn(CompiledStore.galleryDirFor(this), name);
        if (!src.isFile()) {
            throw new IllegalStateException("找不到图片");
        }
        synchronized (albumUriCache) {
            Uri cached = albumUriCache.get(name);
            if (cached != null) {
                try {
                    Cursor c = getContentResolver().query(cached, new String[]{MediaStore.Images.Media._ID}, null, null, null);
                    if (c != null) {
                        boolean alive = c.moveToFirst();
                        c.close();
                        if (alive) {
                            return cached;
                        }
                    }
                } catch (Exception ignored) {
                }
                albumUriCache.remove(name);
            }
        }
        byte[] raw = CompiledStore.readBytes(src);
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
        if (out == null) {
            return null;
        }
        try {
            out.write(raw);
        } finally {
            out.close();
        }
        synchronized (albumUriCache) {
            albumUriCache.put(name, uri);
        }
        return uri;
    }

    private void collectTreeCandidates(Uri treeUri, String parentDocId, int depth, List<Uri> outUris, List<String> outNames, List<Long> outSizes) {
        if (depth > 2) {
            return;
        }
        Uri childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentDocId);
        String[] proj = new String[]{
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_MIME_TYPE,
                DocumentsContract.Document.COLUMN_SIZE
        };
        Cursor c = null;
        try {
            c = getContentResolver().query(childrenUri, proj, null, null, null);
            if (c == null) {
                return;
            }
            while (c.moveToNext()) {
                String docId = c.getString(0);
                String name = c.getString(1);
                String mime = c.getString(2);
                long size = c.isNull(3) ? -1L : c.getLong(3);
                if (name == null) {
                    continue;
                }
                if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime)) {
                    collectTreeCandidates(treeUri, docId, depth + 1, outUris, outNames, outSizes);
                    continue;
                }
                String lower = name.toLowerCase(Locale.US);
                if (lower.endsWith(".safetensors") || lower.equals("tokenizer.json") || lower.endsWith(".gguf")) {
                    Uri docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId);
                    outUris.add(docUri);
                    outNames.add(name);
                    outSizes.add(size);
                }
            }
        } catch (Exception ignored) {
        } finally {
            if (c != null) {
                c.close();
            }
        }
    }

    private void processPickedList(final List<Uri> uris, final List<String> names, final List<Long> sizes) {
        new Thread(new Runnable() {
            @Override
            public void run() {
                NodeServer srv = NodeService.activeServer;
                if (srv == null) {
                    toast("服务尚未就绪，请稍后重试");
                    callJs("window.at2iImportResult && window.at2iImportResult([])");
                    return;
                }
                CompiledStore store = srv.store();
                JSONArray results = new JSONArray();
                JSONObject needConfirm = null;
                for (int i = 0; i < uris.size(); i++) {
                    Uri u = uris.get(i);
                    String name = (names != null && i < names.size()) ? names.get(i) : queryDisplayName(u);
                    long sz = (sizes != null && i < sizes.size()) ? sizes.get(i) : queryFileSize(u);
                    JSONObject res = store.inspectAndRegisterUri(u, name, sz);
                    try {
                        res.put("display_name", name);
                    } catch (Exception ignored) {
                    }
                    results.put(res);
                    if (res.optBoolean("needs_convrot_confirm", false) && needConfirm == null) {
                        needConfirm = res;
                    }
                }
                if (needConfirm != null) {
                    callJs("window.at2iConvrotConfirm && window.at2iConvrotConfirm(" + needConfirm.toString() + ")");
                }
                callJs("window.at2iImportResult && window.at2iImportResult(" + results.toString() + ")");
            }
        }).start();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null) {
            callJs("window.at2iImportResult && window.at2iImportResult([])");
            return;
        }
        if (requestCode == REQ_PICK_FILES) {
            List<Uri> uris = new ArrayList<Uri>();
            ClipData clip = data.getClipData();
            if (clip != null) {
                for (int i = 0; i < clip.getItemCount(); i++) {
                    Uri u = clip.getItemAt(i).getUri();
                    if (u != null) {
                        uris.add(u);
                    }
                }
            } else if (data.getData() != null) {
                uris.add(data.getData());
            }
            if (!uris.isEmpty()) {
                processPickedList(uris, null, null);
            } else {
                callJs("window.at2iImportResult && window.at2iImportResult([])");
            }
            return;
        }
        if (requestCode == REQ_PICK_FOLDER && data.getData() != null) {
            final Uri treeUri = data.getData();
            try {
                getContentResolver().takePersistableUriPermission(treeUri, Intent.FLAG_GRANT_READ_URI_PERMISSION);
            } catch (Exception ignored) {
            }
            new Thread(new Runnable() {
                @Override
                public void run() {
                    List<Uri> uris = new ArrayList<Uri>();
                    List<String> names = new ArrayList<String>();
                    List<Long> sizes = new ArrayList<Long>();
                    String rootDocId = DocumentsContract.getTreeDocumentId(treeUri);
                    collectTreeCandidates(treeUri, rootDocId, 0, uris, names, sizes);
                    if (uris.isEmpty()) {
                        toast("该文件夹中未找到 .safetensors 或 tokenizer.json");
                        callJs("window.at2iImportResult && window.at2iImportResult([])");
                        return;
                    }
                    processPickedList(uris, names, sizes);
                }
            }).start();
        }
    }

    private final class Bridge {
        @JavascriptInterface
        public void copyText(final String text) {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                    if (cm != null) {
                        cm.setPrimaryClip(ClipData.newPlainText("at2i_vk", text));
                    }
                    Toast.makeText(MainActivity.this, "已复制", Toast.LENGTH_SHORT).show();
                }
            });
        }

        @JavascriptInterface
        public void saveToAlbum(final String fileName) {
            new Thread(new Runnable() {
                @Override
                public void run() {
                    try {
                        Uri uri = saveGalleryImageToAlbum(fileName);
                        toast(uri != null ? "已保存到相册 Pictures/at2i-vk" : "保存失败");
                    } catch (Exception e) {
                        toast("保存失败：" + e.getMessage());
                    }
                }
            }).start();
        }

        @JavascriptInterface
        public void shareImage(final String fileName) {
            new Thread(new Runnable() {
                @Override
                public void run() {
                    try {
                        final Uri uri = saveGalleryImageToAlbum(fileName);
                        if (uri == null) {
                            toast("分享失败");
                            return;
                        }
                        runOnUiThread(new Runnable() {
                            @Override
                            public void run() {
                                Intent send = new Intent(Intent.ACTION_SEND);
                                send.setType("image/png");
                                send.putExtra(Intent.EXTRA_STREAM, uri);
                                send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                                startActivity(Intent.createChooser(send, "分享图片"));
                            }
                        });
                    } catch (Exception e) {
                        toast("分享失败：" + e.getMessage());
                    }
                }
            }).start();
        }

        @JavascriptInterface
        public void pickModelFiles() {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                    intent.addCategory(Intent.CATEGORY_OPENABLE);
                    intent.setType("*/*");
                    intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                    intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
                    startActivityForResult(intent, REQ_PICK_FILES);
                }
            });
        }

        @JavascriptInterface
        public void pickModelFolder() {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
                    intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
                    startActivityForResult(intent, REQ_PICK_FOLDER);
                }
            });
        }
    }
}
