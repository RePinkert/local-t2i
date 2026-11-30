package com.at2i.node;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Base64;
import android.view.View;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.Toast;

import java.io.OutputStream;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;

public class MainActivity extends Activity {

    private static final String LOCAL_URL = "http://127.0.0.1:8082/";
    private static final int DISCOVERY_PORT = 4711;

    private WebView web;
    private boolean pageReady = false;
    private int reloads = 0;
    private String currentUrl = LOCAL_URL;

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(0xFFF0F4F8);

        web = new WebView(this);
        web.setBackgroundColor(0xFFF0F4F8);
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
                v.setPadding(0, insets.getSystemWindowInsetTop(), 0, insets.getSystemWindowInsetBottom());
                return insets;
            }
        });
        setContentView(root);

        Intent service = new Intent(this, NodeService.class);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(service);
        } else {
            startService(service);
        }

        String saved = getPreferences(Context.MODE_PRIVATE).getString("node_url", "");
        currentUrl = saved.isEmpty() ? LOCAL_URL : saved;
        web.postDelayed(new Runnable() {
            @Override
            public void run() {
                web.loadUrl(currentUrl);
            }
        }, 600);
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

    private Uri writeToAlbum(String encoded) throws Exception {
        byte[] raw = Base64.decode(encoded, Base64.DEFAULT);
        String name = "at2i-" + System.currentTimeMillis() + ".png";
        ContentValues values = new ContentValues();
        values.put(MediaStore.Images.Media.DISPLAY_NAME, name);
        values.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
        values.put(MediaStore.Images.Media.RELATIVE_PATH,
                Environment.DIRECTORY_PICTURES + "/at2i");
        Uri uri = getContentResolver().insert(
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
        if (uri == null) {
            return null;
        }
        OutputStream out = getContentResolver().openOutputStream(uri);
        out.write(raw);
        out.close();
        return uri;
    }

    private void saveToAlbum(String encoded) {
        try {
            Uri uri = writeToAlbum(encoded);
            if (uri == null) {
                toast("相册不接受这张图");
                return;
            }
            toast("已存进相册");
        } catch (Exception error) {
            toast("存相册失败：" + error.getMessage());
        }
    }

    private void shareToAlbum(String encoded) {
        try {
            Uri uri = writeToAlbum(encoded);
            if (uri == null) {
                toast("相册不接受这张图");
                return;
            }
            Intent send = new Intent(Intent.ACTION_SEND);
            send.setType("image/png");
            send.putExtra(Intent.EXTRA_STREAM, uri);
            send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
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

    private void switchNode(String raw) {
        String target = raw == null ? "" : raw.trim();
        if (target.isEmpty() || "local".equalsIgnoreCase(target)) {
            currentUrl = LOCAL_URL;
            getPreferences(Context.MODE_PRIVATE).edit().remove("node_url").apply();
        } else {
            String base = target.contains("://") ? target : "http://" + target;
            if (!base.endsWith("/")) {
                base = base + "/";
            }
            currentUrl = base;
            getPreferences(Context.MODE_PRIVATE).edit().putString("node_url", currentUrl).apply();
        }
        reloads = 0;
        pageReady = false;
        web.loadUrl(currentUrl);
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
    }
}
