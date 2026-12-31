package com.at2i.node;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.DocumentsContract;
import android.provider.OpenableColumns;
import android.util.Base64;
import android.view.View;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.Toast;

import com.at2i.node.vk.CompiledStore;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

public class MainActivity extends Activity {

    private static final String LOCAL_URL = "http://127.0.0.1:8082/";
    private static final int DISCOVERY_PORT = 4711;
    private static final int REQ_PICK_LORA = 4712;
    private static final int REQ_PICK_MODEL = 4713;
    private static final int REQ_PICK_FILES = 4721;
    private static final int REQ_PICK_FOLDER = 4722;

    private WebView web;
    private boolean pageReady = false;
    private int reloads = 0;
    private String currentUrl = LOCAL_URL;
    private long lastBackExitAt = 0L;
    private android.window.OnBackInvokedCallback backCallback = null;

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        requestWindowFeature(android.view.Window.FEATURE_NO_TITLE);
        boolean isDark = (getResources().getConfiguration().uiMode
                & android.content.res.Configuration.UI_MODE_NIGHT_MASK)
                == android.content.res.Configuration.UI_MODE_NIGHT_YES;
        int bgColor = isDark ? 0xFF102A43 : 0xFFF0F4F8;
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(bgColor);

        web = new WebView(this);
        web.setBackgroundColor(bgColor);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.setWebViewClient(new WebViewClient() {
            @Override
            public void onPageFinished(WebView view, String url) {
                pageReady = true;
                reloads = 0;
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request != null && !request.isForMainFrame()) {
                    return;
                }
                pageReady = false;
                reload();
            }
        });
        web.addJavascriptInterface(new Bridge(), "android");
        root.addView(web, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT));

        root.setOnApplyWindowInsetsListener(new View.OnApplyWindowInsetsListener() {
            @Override
            public android.view.WindowInsets onApplyWindowInsets(View v, android.view.WindowInsets insets) {
                if (Build.VERSION.SDK_INT >= 30) {
                    android.graphics.Insets sys = insets.getInsets(
                            android.view.WindowInsets.Type.systemBars()
                                    | android.view.WindowInsets.Type.displayCutout()
                                    | android.view.WindowInsets.Type.ime());
                    v.setPadding(sys.left, sys.top, sys.right, sys.bottom);
                    return android.view.WindowInsets.CONSUMED;
                }
                v.setPadding(0, insets.getSystemWindowInsetTop(), 0, insets.getSystemWindowInsetBottom());
                return insets;
            }
        });
        setContentView(root);
        root.requestApplyInsets();
        if (Build.VERSION.SDK_INT < 35) {
            getWindow().setStatusBarColor(bgColor);
        }
        if (Build.VERSION.SDK_INT >= 30) {
            android.view.WindowInsetsController ctrl = getWindow().getInsetsController();
            if (ctrl != null) {
                int mask = android.view.WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS
                        | android.view.WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS;
                ctrl.setSystemBarsAppearance(isDark ? 0 : mask, mask);
            }
        }

        Intent service = new Intent(this, NodeService.class);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(service);
        } else {
            startService(service);
        }

        String saved = getPreferences(Context.MODE_PRIVATE).getString("node_url", "");
        currentUrl = saved.isEmpty() ? currentLocalUrl() : saved;
        web.postDelayed(new Runnable() {
            @Override
            public void run() {
                if (saved.isEmpty()) {
                    currentUrl = currentLocalUrl();
                }
                web.loadUrl(currentUrl);
            }
        }, 600);

        if (Build.VERSION.SDK_INT >= 33) {
            backCallback = new android.window.OnBackInvokedCallback() {
                @Override
                public void onBackInvoked() {
                    handleBackNavigation();
                }
            };
            getOnBackInvokedDispatcher().registerOnBackInvokedCallback(
                    android.window.OnBackInvokedDispatcher.PRIORITY_DEFAULT,
                    backCallback);
        }
    }

    @Override
    protected void onDestroy() {
        if (Build.VERSION.SDK_INT >= 33 && backCallback != null) {
            try {
                getOnBackInvokedDispatcher().unregisterOnBackInvokedCallback(backCallback);
            } catch (Exception ignored) {
            }
            backCallback = null;
        }
        super.onDestroy();
    }

    @SuppressWarnings("deprecation")
    @Override
    public void onBackPressed() {
        handleBackNavigation();
    }

    private void handleBackNavigation() {
        if (web == null || !pageReady) {
            confirmExitOnBack();
            return;
        }
        web.evaluateJavascript(
                "(function(){ return window.at2iHandleBack ? window.at2iHandleBack() : 'exit'; })()",
                new android.webkit.ValueCallback<String>() {
                    @Override
                    public void onReceiveValue(String value) {
                        if (value != null && value.contains("handled")) {
                            return;
                        }
                        confirmExitOnBack();
                    }
                });
    }

    private void confirmExitOnBack() {
        long now = android.os.SystemClock.elapsedRealtime();
        if (now - lastBackExitAt <= 2000L) {
            finish();
            return;
        }
        lastBackExitAt = now;
        toast("再返回一次退出应用");
    }

    private String currentLocalUrl() {
        NodeServer srv = NodeService.activeServer;
        if (srv != null) {
            return "http://127.0.0.1:" + NodeService.boundPort + "/?token=" + srv.sessionToken();
        }
        return LOCAL_URL;
    }

    private void reload() {
        if (reloads > 12) {
            return;
        }
        reloads++;
        web.postDelayed(new Runnable() {
            @Override
            public void run() {
                web.loadUrl(currentUrl);
            }
        }, 1200);
    }

    private void toast(String text) {
        Toast.makeText(this, text, Toast.LENGTH_SHORT).show();
    }

    private void saveToAlbum(String encoded) {
        try {
            byte[] raw = Base64.decode(encoded, Base64.DEFAULT);
            JSONObject saved = AlbumStore.save(this, raw);
            if (!saved.optBoolean("ok", false)) {
                toast("相册不接受这张图");
                return;
            }
            toast("已存进相册");
        } catch (Exception error) {
            toast("存相册失败：" + error.getMessage());
        }
    }

    private void cleanShareCache(File dir, long now) {
        File[] files = dir.listFiles();
        if (files == null) {
            return;
        }
        for (int i = 0; i < files.length; i++) {
            File file = files[i];
            if (file.isFile() && now - file.lastModified() > 3600000L) {
                file.delete();
            }
        }
    }

    private void shareToAlbum(String encoded) {
        try {
            byte[] raw = Base64.decode(encoded, Base64.DEFAULT);
            if (raw.length == 0) {
                toast("分享失败：没有图片");
                return;
            }
            File dir = new File(getCacheDir(), "share");
            if (!dir.isDirectory() && !dir.mkdirs()) {
                toast("分享失败：无法创建缓存目录");
                return;
            }
            long now = System.currentTimeMillis();
            cleanShareCache(dir, now);
            String fileName = "at2i-share-" + now + ".png";
            File target = new File(dir, fileName);
            java.io.FileOutputStream output = new java.io.FileOutputStream(target);
            try {
                output.write(raw);
                output.flush();
            } finally {
                output.close();
            }
            Uri uri = new Uri.Builder()
                    .scheme("content")
                    .authority(ShareProvider.AUTHORITY)
                    .appendPath(fileName)
                    .build();
            Intent send = new Intent(Intent.ACTION_SEND);
            send.setType("image/png");
            send.putExtra(Intent.EXTRA_STREAM, uri);
            send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            send.setClipData(ClipData.newRawUri("image", uri));
            startActivity(Intent.createChooser(send, "分享这张图"));
        } catch (Exception error) {
            toast("分享失败：" + error.getMessage());
        }
    }

    private void discoverNodes() {
        Thread worker = new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    DatagramSocket socket = new DatagramSocket();
                    socket.setBroadcast(true);
                    socket.setSoTimeout(2500);
                    byte[] message = "at2i?".getBytes("UTF-8");
                    DatagramPacket packet = new DatagramPacket(message, message.length,
                            InetAddress.getByName("255.255.255.255"), DISCOVERY_PORT);
                    socket.send(packet);
                    byte[] buffer = new byte[256];
                    DatagramPacket reply = new DatagramPacket(buffer, buffer.length);
                    socket.receive(reply);
                    String text = new String(reply.getData(), 0, reply.getLength(), "UTF-8").trim();
                    socket.close();
                    if (text.startsWith("at2i ")) {
                        final String found = reply.getAddress().getHostAddress() + ":" + text.substring(5).trim();
                        runOnUiThread(new Runnable() {
                            @Override
                            public void run() {
                                web.evaluateJavascript("window.at2iFoundNode && window.at2iFoundNode('" + found + "')", null);
                            }
                        });
                    }
                } catch (Exception error) {
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            web.evaluateJavascript("window.at2iFoundNode && window.at2iFoundNode('')", null);
                        }
                    });
                }
            }
        });
        worker.setDaemon(true);
        worker.start();
    }

    private void notifyConnectResult(final boolean ok, final String message) {
        final String safe = escapeJsArg(message);
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                web.evaluateJavascript(
                        "window.at2iConnectResult && window.at2iConnectResult(" + (ok ? "true" : "false") + ",'" + safe + "')",
                        null);
            }
        });
    }

    private void switchNode(String raw) {
        final String target = raw == null ? "" : raw.trim();
        if (target.isEmpty()) {
            notifyConnectResult(false, "请先输入远程节点地址，或先点「搜附近」查找可用主机");
            return;
        }
        if ("local".equalsIgnoreCase(target)) {
            String localTarget = currentLocalUrl();
            getPreferences(Context.MODE_PRIVATE).edit().remove("node_url").apply();
            if (currentUrl != null && currentUrl.startsWith("http://127.0.0.1:")) {
                currentUrl = localTarget;
                notifyConnectResult(true, "当前已连接本机节点");
                return;
            }
            currentUrl = localTarget;
            reloads = 0;
            pageReady = false;
            web.loadUrl(currentUrl);
            return;
        }
        String base = target.contains("://") ? target : "http://" + target;
        if (!base.endsWith("/")) {
            base = base + "/";
        }
        final String candidate = base;
        Thread probe = new Thread(new Runnable() {
            @Override
            public void run() {
                java.net.HttpURLConnection conn = null;
                try {
                    java.net.URL url = new java.net.URL(candidate + "health");
                    String proto = url.getProtocol();
                    if (!"http".equalsIgnoreCase(proto) && !"https".equalsIgnoreCase(proto)) {
                        notifyConnectResult(false, "仅支持 http:// 或 https:// 节点地址");
                        return;
                    }
                    conn = (java.net.HttpURLConnection) url.openConnection();
                    conn.setRequestMethod("GET");
                    conn.setConnectTimeout(3000);
                    conn.setReadTimeout(3000);
                    int code = conn.getResponseCode();
                    if (code >= 200 && code < 400) {
                        runOnUiThread(new Runnable() {
                            @Override
                            public void run() {
                                currentUrl = candidate;
                                getPreferences(Context.MODE_PRIVATE).edit().putString("node_url", currentUrl).apply();
                                reloads = 0;
                                pageReady = false;
                                web.loadUrl(currentUrl);
                            }
                        });
                    } else {
                        notifyConnectResult(false, "无法连接 " + target + "（状态 " + code + "）");
                    }
                } catch (Exception error) {
                    notifyConnectResult(false, "无法连接 " + target + "：未检测到可用主机");
                } finally {
                    if (conn != null) {
                        conn.disconnect();
                    }
                }
            }
        });
        probe.setDaemon(true);
        probe.start();
    }

    private void pickLoraFile() {
        try {
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("*/*");
            startActivityForResult(intent, REQ_PICK_LORA);
        } catch (Exception error) {
            notifyLoraImport(false, "无法打开文件选择器：" + error.getMessage());
        }
    }

    private void pickModelFile() {
        try {
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("*/*");
            startActivityForResult(intent, REQ_PICK_MODEL);
        } catch (Exception error) {
            notifyModelImport(false, "无法打开文件选择器：" + error.getMessage());
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK_LORA) {
            if (resultCode != RESULT_OK || data == null || data.getData() == null) {
                notifyLoraImport(false, "");
                return;
            }
            importLoraFromUri(data.getData());
            return;
        }
        if (requestCode == REQ_PICK_MODEL) {
            if (resultCode != RESULT_OK || data == null || data.getData() == null) {
                notifyModelImport(false, "");
                return;
            }
            importModelFromUri(data.getData());
            return;
        }
        if (requestCode == REQ_PICK_FILES) {
            if (resultCode != RESULT_OK || data == null) {
                callJs("window.at2iImportResult && window.at2iImportResult([])");
                return;
            }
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
                processVkPickedList(uris, null, null);
            } else {
                callJs("window.at2iImportResult && window.at2iImportResult([])");
            }
            return;
        }
        if (requestCode == REQ_PICK_FOLDER && resultCode == RESULT_OK && data != null && data.getData() != null) {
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
                        runOnUiThread(new Runnable() {
                            @Override
                            public void run() {
                                toast("该文件夹中未找到 .safetensors / .gguf 或 tokenizer.json");
                            }
                        });
                        callJs("window.at2iImportResult && window.at2iImportResult([])");
                        return;
                    }
                    processVkPickedList(uris, names, sizes);
                }
            }).start();
        }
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

    private long queryFileSize(Uri uri) {
        Cursor c = null;
        try {
            c = getContentResolver().query(uri, new String[]{OpenableColumns.SIZE}, null, null, null);
            if (c != null && c.moveToFirst()) {
                int idx = c.getColumnIndex(OpenableColumns.SIZE);
                if (idx >= 0 && !c.isNull(idx)) {
                    return c.getLong(idx);
                }
            }
        } catch (Exception ignored) {
        } finally {
            if (c != null) {
                c.close();
            }
        }
        return -1L;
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
                    outUris.add(DocumentsContract.buildDocumentUriUsingTree(treeUri, docId));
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

    private void processVkPickedList(final List<Uri> uris, final List<String> names, final List<Long> sizes) {
        new Thread(new Runnable() {
            @Override
            public void run() {
                NodeServer srv = NodeService.activeServer;
                if (srv == null) {
                    callJs("window.at2iImportResult && window.at2iImportResult([])");
                    return;
                }
                CompiledStore vkStore = srv.vkStore();
                JSONArray results = new JSONArray();
                JSONObject needConfirm = null;
                for (int i = 0; i < uris.size(); i++) {
                    Uri u = uris.get(i);
                    String name = (names != null && i < names.size()) ? names.get(i) : queryDisplayName(u);
                    long sz = (sizes != null && i < sizes.size()) ? sizes.get(i) : queryFileSize(u);
                    JSONObject res = vkStore.inspectAndRegisterUri(u, name, sz);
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

    private String queryDisplayName(Uri uri) {
        android.database.Cursor cursor = null;
        try {
            cursor = getContentResolver().query(uri, new String[]{android.provider.OpenableColumns.DISPLAY_NAME}, null, null, null);
            if (cursor != null && cursor.moveToFirst()) {
                int idx = cursor.getColumnIndex(android.provider.OpenableColumns.DISPLAY_NAME);
                if (idx >= 0) {
                    String name = cursor.getString(idx);
                    if (name != null && !name.trim().isEmpty()) {
                        return name.trim();
                    }
                }
            }
        } catch (Exception ignored) {
        } finally {
            if (cursor != null) {
                cursor.close();
            }
        }
        String last = uri.getLastPathSegment();
        if (last != null) {
            int slash = Math.max(last.lastIndexOf('/'), last.lastIndexOf(':'));
            if (slash >= 0 && slash + 1 < last.length()) {
                return last.substring(slash + 1);
            }
            return last;
        }
        return "custom_lora.safetensors";
    }

    private void importLoraFromUri(final Uri uri) {
        Thread worker = new Thread(new Runnable() {
            @Override
            public void run() {
                java.io.File tmp = null;
                try {
                    String rawName = queryDisplayName(uri).replaceAll("[^A-Za-z0-9._-]", "_");
                    if (!rawName.toLowerCase(java.util.Locale.US).endsWith(".safetensors")) {
                        notifyLoraImport(false, "请选择 .safetensors 格式的风格模型文件");
                        return;
                    }
                    ModelStore store = new ModelStore(MainActivity.this);
                    java.io.File dir = store.loras();
                    java.io.File dst = new java.io.File(dir, rawName);
                    tmp = new java.io.File(dir, rawName + ".part");
                    java.io.InputStream in = getContentResolver().openInputStream(uri);
                    if (in == null) {
                        notifyLoraImport(false, "无法读取所选文件");
                        return;
                    }
                    java.io.FileOutputStream out = new java.io.FileOutputStream(tmp);
                    byte[] buf = new byte[65536];
                    int read;
                    while ((read = in.read(buf)) > 0) {
                        out.write(buf, 0, read);
                    }
                    out.close();
                    in.close();
                    LoraCheck.Verdict verdict = store.moss().isFile()
                            ? LoraCheck.check(tmp, store.moss())
                            : LoraCheck.checkUniversal(tmp);
                    if (!verdict.ok && store.moss().isFile()) {
                        LoraCheck.Verdict univ = LoraCheck.checkUniversal(tmp);
                        if (univ.ok) {
                            verdict = univ;
                        }
                    }
                    if (!verdict.ok) {
                        tmp.delete();
                        notifyLoraImport(false, verdict.reason);
                        return;
                    }
                    if (dst.isFile()) {
                        dst.delete();
                    }
                    if (!tmp.renameTo(dst)) {
                        tmp.delete();
                        notifyLoraImport(false, "保存风格模型失败");
                        return;
                    }
                    notifyLoraImport(true, ModelStore.stripSafetensors(rawName));
                } catch (Exception error) {
                    if (tmp != null && tmp.isFile()) {
                        tmp.delete();
                    }
                    notifyLoraImport(false, "导入失败：" + error.getMessage());
                }
            }
        });
        worker.setDaemon(true);
        worker.start();
    }

    private void importModelFromUri(final Uri uri) {
        Thread worker = new Thread(new Runnable() {
            @Override
            public void run() {
                java.io.File tmp = null;
                try {
                    String rawName = queryDisplayName(uri).replaceAll("[^A-Za-z0-9._-]", "_");
                    if (!rawName.toLowerCase(java.util.Locale.US).endsWith(".gguf")) {
                        notifyModelImport(false, "请选择 .gguf 格式的 MOSS-Image 底座模型");
                        return;
                    }
                    ModelStore store = new ModelStore(MainActivity.this);
                    java.io.File pendingDir = store.pendingCheckpoints();
                    tmp = new java.io.File(pendingDir, rawName + ".part");
                    java.io.InputStream in = getContentResolver().openInputStream(uri);
                    if (in == null) {
                        notifyModelImport(false, "无法读取所选模型文件");
                        return;
                    }
                    java.io.FileOutputStream out = new java.io.FileOutputStream(tmp);
                    byte[] buf = new byte[131072];
                    int read;
                    while ((read = in.read(buf)) > 0) {
                        out.write(buf, 0, read);
                    }
                    out.close();
                    in.close();
                    ModelCheck.Verdict verdict = ModelCheck.check(tmp);
                    if (!verdict.ok) {
                        tmp.delete();
                        notifyModelImport(false, verdict.reason);
                        return;
                    }
                    if (!verdict.w8a16) {
                        java.io.File staged = new java.io.File(pendingDir, rawName);
                        if (staged.isFile()) {
                            staged.delete();
                        }
                        if (!tmp.renameTo(staged)) {
                            tmp.delete();
                            notifyModelImport(false, "暂存模型文件失败");
                            return;
                        }
                        notifyModelPending(rawName, verdict.quantSummary, verdict.reason);
                        return;
                    }
                    java.io.File dst = new java.io.File(store.checkpoints(), rawName);
                    if (dst.isFile()) {
                        dst.delete();
                    }
                    if (!tmp.renameTo(dst)) {
                        tmp.delete();
                        notifyModelImport(false, "保存底座模型失败");
                        return;
                    }
                    notifyModelImport(true, ModelStore.stripGguf(rawName));
                } catch (Exception error) {
                    if (tmp != null && tmp.isFile()) {
                        tmp.delete();
                    }
                    notifyModelImport(false, "导入模型失败：" + error.getMessage());
                }
            }
        });
        worker.setDaemon(true);
        worker.start();
    }

    private String escapeJsArg(String text) {
        return (text == null ? "" : text)
                .replace("\\", "\\\\")
                .replace("'", "\\'")
                .replace("\n", " ")
                .replace("\r", " ");
    }

    private void notifyModelImport(final boolean ok, final String message) {
        final String safe = escapeJsArg(message);
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                web.evaluateJavascript("window.at2iModelImported && window.at2iModelImported(" + (ok ? "true" : "false") + ",'" + safe + "')", null);
            }
        });
    }

    private void notifyModelPending(final String fileName, final String quant, final String reason) {
        final String sFile = escapeJsArg(fileName);
        final String sQuant = escapeJsArg(quant);
        final String sReason = escapeJsArg(reason);
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                web.evaluateJavascript(
                        "window.at2iModelImportPending && window.at2iModelImportPending('" + sFile + "','" + sQuant + "','" + sReason + "')",
                        null);
            }
        });
    }

    private void notifyLoraImport(final boolean ok, final String message) {
        final String safe = (message == null ? "" : message)
                .replace("\\", "\\\\")
                .replace("'", "\\'")
                .replace("\n", " ")
                .replace("\r", " ");
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                web.evaluateJavascript("window.at2iLoraImported && window.at2iLoraImported(" + (ok ? "true" : "false") + ",'" + safe + "')", null);
            }
        });
    }

    private class Bridge {
        @JavascriptInterface
        public void say(final String text) {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    if (text != null && !text.isEmpty()) {
                        toast(text);
                    }
                }
            });
        }

        @JavascriptInterface
        public void save(final String encoded) {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    saveToAlbum(encoded);
                }
            });
        }

        @JavascriptInterface
        public void share(final String encoded) {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    shareToAlbum(encoded);
                }
            });
        }

        @JavascriptInterface
        public void prepare() {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    Intent intent = new Intent(MainActivity.this, NodeService.class);
                    intent.setAction("prepare");
                    startService(intent);
                    toast("开始下载模型，进度看页面或通知栏");
                }
            });
        }

        @JavascriptInterface
        public void discover() {
            discoverNodes();
        }

        @JavascriptInterface
        public void connect(final String target) {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    switchNode(target);
                }
            });
        }

        @JavascriptInterface
        public void pickLora() {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    pickLoraFile();
                }
            });
        }

        @JavascriptInterface
        public void pickModel() {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    pickModelFile();
                }
            });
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

        @JavascriptInterface
        public void copyText(final String text) {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                    if (cm != null) {
                        cm.setPrimaryClip(ClipData.newPlainText("at2i", text));
                    }
                    toast("已复制");
                }
            });
        }
    }
}
