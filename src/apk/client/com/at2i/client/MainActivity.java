package com.at2i.client;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Base64;
import android.view.View;
import android.webkit.JavascriptInterface;
import android.webkit.ValueCallback;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.io.OutputStream;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.net.InetSocketAddress;

public class MainActivity extends Activity {

    private static final int DISCOVERY_PORT = 4711;

    private WebView web;
    private TextView status;
    private EditText address;
    private EditText prompt;
    private String node = "";

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(0xFFF5F6F8);
        int pad = (int) (14 * getResources().getDisplayMetrics().density);
        root.setPadding(pad, pad, pad, pad);

        TextView title = new TextView(this);
        title.setText("文生图");
        title.setTextSize(20);
        title.setTextColor(0xFF16181D);
        root.addView(title);

        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        address = new EditText(this);
        address.setHint("节点地址，例如 192.168.1.20:8081");
        address.setSingleLine(true);
        address.setBackgroundColor(0xFFFFFFFF);
        address.setTextColor(0xFF16181D);
        address.setPadding(pad, 0, pad, 0);
        address.setOnFocusChangeListener(new View.OnFocusChangeListener() {
            @Override
            public void onFocusChange(View v, boolean hasFocus) {
                if (hasFocus) {
                    address.selectAll();
                }
            }
        });
        Button go = new Button(this);
        go.setText("连接");
        go.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                connect(address.getText().toString().trim());
            }
        });
        bar.addView(go);
        bar.addView(address, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(bar);

        LinearLayout promptBar = new LinearLayout(this);
        promptBar.setOrientation(LinearLayout.HORIZONTAL);
        prompt = new EditText(this);
        prompt.setHint("写一句想看什么");
        prompt.setSingleLine(true);
        prompt.setBackgroundColor(0xFFFFFFFF);
        prompt.setTextColor(0xFF16181D);
        prompt.setPadding(pad, 0, pad, 0);
        Button make = new Button(this);
        make.setText("出图");
        make.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                sendPrompt();
            }
        });
        promptBar.addView(make);
        promptBar.addView(prompt, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(promptBar);

        web = new WebView(this);
        web.setBackgroundColor(0xFFFFFFFF);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.setWebViewClient(new WebViewClient());
        web.addJavascriptInterface(new Bridge(), "android");
        root.addView(web, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        status = new TextView(this);
        status.setTextColor(0xFF6B7280);
        root.addView(status);

        Button share = new Button(this);
        share.setText("分享");
        share.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                shareCurrent();
            }
        });
        root.addView(share);

        Button save = new Button(this);
        save.setText("保存当前图片到相册");
        save.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                web.evaluateJavascript("window.currentImage ? window.currentImage() : ''",
                        new ValueCallback<String>() {
                            @Override
                            public void onReceiveValue(String value) {
                                if (value == null || value.length() < 10) {
                                    toast("还没有图片");
                                    return;
                                }
                                saveToGallery(value.replace("\"", ""));
                            }
                        });
            }
        });
        root.addView(save);

        root.setOnApplyWindowInsetsListener(new View.OnApplyWindowInsetsListener() {
            @Override
            public android.view.WindowInsets onApplyWindowInsets(View v, android.view.WindowInsets insets) {
                v.setPadding(pad, insets.getSystemWindowInsetTop() + pad, pad, pad);
                return insets;
            }
        });
        setContentView(root);

        String last = getPreferences(Context.MODE_PRIVATE).getString("node", "");
        if (!last.isEmpty()) {
            address.setText(last);
            connect(last);
        }
        probe("127.0.0.1:8082");
        probe("127.0.0.1:8081");
        discover();
    }

    private void probe(final String candidate) {
        Thread worker = new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    java.net.HttpURLConnection connection =
                            (java.net.HttpURLConnection) new java.net.URL(
                                    "http://" + candidate + "/health").openConnection();
                    connection.setConnectTimeout(1500);
                    connection.setReadTimeout(1500);
                    connection.getResponseCode();
                    connection.disconnect();
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            String current = address.getText().toString().trim();
                            if (current.isEmpty() || current.equals("127.0.0.1:8081")
                                    || current.equals("127.0.0.1:8082")) {
                                address.setText(candidate);
                                connect(candidate);
                            }
                        }
                    });
                } catch (Exception error) {
                }
            }
        });
        worker.start();
    }

    private void discover() {
        status.setText("正在找附近的节点…");
        Thread worker = new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    DatagramSocket socket = new DatagramSocket();
                    socket.setBroadcast(true);
                    socket.setSoTimeout(3000);
                    byte[] message = "at2i?".getBytes("UTF-8");
                    DatagramPacket packet = new DatagramPacket(message, message.length,
                            InetAddress.getByName("255.255.255.255"), DISCOVERY_PORT);
                    socket.send(packet);
                    long until = System.currentTimeMillis() + 2500;
                    while (System.currentTimeMillis() < until) {
                        byte[] buffer = new byte[256];
                        DatagramPacket reply = new DatagramPacket(buffer, buffer.length);
                        socket.receive(reply);
                        String text = new String(reply.getData(), "UTF-8").trim();
                        if (text.startsWith("at2i ")) {
                            final String found = text.substring(5).trim();
                            runOnUiThread(new Runnable() {
                                @Override
                                public void run() {
                                    if (address.getText().toString().trim().isEmpty()
                                            || address.getText().toString().trim().startsWith("127.0.0.1")) {
                                        address.setText(found);
                                        status.setText("找到了节点 " + found + "，点连接");
                                    }
                                }
                            });
                        }
                    }
                    socket.close();
                } catch (Exception error) {
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            status.setText("没找到节点，手填地址也行");
                        }
                    });
                }
            }
        });
        worker.start();
    }

    private void sendPrompt() {
        String text = prompt.getText().toString().trim();
        if (text.isEmpty()) {
            toast("先写一句想看什么");
            return;
        }
        String quoted = text.replace("\\", "\\\\").replace("'", "\\'");
        web.evaluateJavascript("window.at2iRun ? window.at2iRun('" + quoted + "') : ''", null);
        status.setText("设备正在出图…");
    }

    private void connect(String raw) {
        if (raw.isEmpty()) {
            toast("先填节点地址");
            return;
        }
        String address = raw.trim();
        String secret = "";
        int mark = address.indexOf('?');
        if (mark >= 0) {
            secret = address.substring(mark + 1);
            address = address.substring(0, mark);
        }
        String base = address.contains("://") ? address : "http://" + address;
        if (!base.contains(":")) {
            base = base + ":8081";
        }
        node = base;
        getPreferences(Context.MODE_PRIVATE).edit().putString("node", raw.trim()).apply();
        String url = secret.isEmpty() ? base + "/" : base + "/?token=" + secret;
        web.loadUrl(url);
        status.setText("正在打开 " + base);
    }

    private void toast(String text) {
        Toast.makeText(this, text, Toast.LENGTH_SHORT).show();
    }

    private void shareCurrent() {
        web.evaluateJavascript("window.currentImage ? window.currentImage() : ''",
                new ValueCallback<String>() {
                    @Override
                    public void onReceiveValue(String value) {
                        if (value == null || value.length() < 10) {
                            toast("还没有图片");
                            return;
                        }
                        shareToGallery(value.replace("\"", ""));
                    }
                });
    }

    private void shareToGallery(String encoded) {
        try {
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
                toast("相册不接受这张图");
                return;
            }
            OutputStream out = getContentResolver().openOutputStream(uri);
            out.write(raw);
            out.close();
            Intent send = new Intent(Intent.ACTION_SEND);
            send.setType("image/png");
            send.putExtra(Intent.EXTRA_STREAM, uri);
            send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivity(Intent.createChooser(send, "分享这张图"));
        } catch (Exception error) {
            toast("分享失败：" + error.getMessage());
        }
    }

    private void saveToGallery(String encoded) {
        try {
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
                toast("相册不接受这张图");
                return;
            }
            OutputStream out = getContentResolver().openOutputStream(uri);
            out.write(raw);
            out.close();
            toast("已存进相册");
        } catch (Exception error) {
            toast("存相册失败：" + error.getMessage());
        }
    }

    private class Bridge {
        @JavascriptInterface
        public String node() {
            return node;
        }

        @JavascriptInterface
        public void save(final String encoded) {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    saveToGallery(encoded);
                }
            });
        }

        @JavascriptInterface
        public void say(final String text) {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    status.setText(text);
                }
            });
        }
    }
}
