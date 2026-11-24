package com.at2i.node;

import android.content.Intent;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.webkit.JavascriptInterface;
import android.webkit.ValueCallback;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import android.app.Activity;

public class MainActivity extends Activity {

    private WebView web;

    private boolean pageReady = false;

    private int reloads = 0;
    private TextView status;
    private EditText prompt;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (14 * getResources().getDisplayMetrics().density);
        root.setPadding(pad, pad, pad, pad);
        root.setBackgroundColor(0xFFF5F6F8);

        TextView title = new TextView(this);
        title.setText("文生图节点");
        title.setTextSize(20);
        title.setTextColor(0xFF16181D);
        root.addView(title);

        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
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
                send();
            }
        });
        bar.addView(make);
        bar.addView(prompt, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        root.addView(bar);

        Button model = new Button(this);
        model.setText("模型：" + store().modelName());
        model.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                ModelStore store = store();
                store.setModel(store.nextModel());
                model.setText("模型：" + store.modelName());
                status.setText("模型切到 " + store.modelName());
            }
        });
        root.addView(model);

        Button backend = new Button(this);
        backend.setText("后端：" + store().backend());
        backend.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                ModelStore store = store();
                String next = store.nextBackend();
                store.setBackend(next);
                backend.setText("后端：" + store.backend());
                status.setText("后端切到 " + store.backend());
            }
        });
        root.addView(backend);

        Button quality = new Button(this);
        quality.setText("画质：" + store().qualityName());
        quality.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                ModelStore store = store();
                store.setQuality(store.nextQuality());
                quality.setText("画质：" + store.qualityName());
                status.setText("画质切到 " + store.qualityName());
            }
        });
        root.addView(quality);

        Button prepare = new Button(this);
        prepare.setText("准备模型（首次要下约 12 GB）");
        prepare.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                Intent intent = new Intent(MainActivity.this, NodeService.class);
                intent.setAction("prepare");
                startService(intent);
                status.setText("开始下载模型，进度看通知栏");
            }
        });
        root.addView(prepare);

        web = new WebView(this);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.setWebViewClient(new WebViewClient() {
            @Override
            public void onPageFinished(WebView view, String url) {
                pageReady = true;
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                pageReady = false;
                reload();
            }
        });
        web.addJavascriptInterface(new Bridge(), "android");
        web.loadUrl("http://127.0.0.1:8082/");
        web.postDelayed(new Runnable() {
            @Override
            public void run() {
                reload();
            }
        }, 1500);
        root.addView(web, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        status = new TextView(this);
        status.setTextColor(0xFF6B7280);
        root.addView(status);

        ModelStore store = store();

        root.setOnApplyWindowInsetsListener(new View.OnApplyWindowInsetsListener() {
            @Override
            public android.view.WindowInsets onApplyWindowInsets(View v, android.view.WindowInsets insets) {
                v.setPadding(pad, insets.getSystemWindowInsetTop() + pad, pad, pad);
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
    }

    private ModelStore store() {
        return new ModelStore(this);
    }

    private void reload() {
        if (reloads > 12) {
            return;
        }
        reloads++;
        web.postDelayed(new Runnable() {
            @Override
            public void run() {
                web.loadUrl("http://127.0.0.1:8082/");
            }
        }, 1500);
    }

    private void send() {
        String text = prompt.getText().toString().trim();
        if (text.isEmpty()) {
            toast("先写一句想看什么");
            return;
        }
        if (!pageReady) {
            reload();
            toast("页面还没连上，稍等一下再试");
            return;
        }
        String quoted = text.replace("\\", "\\\\").replace("'", "\\'");
        web.evaluateJavascript("window.at2iRun ? window.at2iRun('" + quoted + "') : ''", null);
        status.setText("设备正在出图…");
    }

    private void toast(String text) {
        Toast.makeText(this, text, Toast.LENGTH_SHORT).show();
    }

    private void saveToAlbum(String encoded) {
        try {
            byte[] raw = android.util.Base64.decode(encoded, android.util.Base64.DEFAULT);
            String name = "at2i-" + System.currentTimeMillis() + ".png";
            android.content.ContentValues values = new android.content.ContentValues();
            values.put(android.provider.MediaStore.Images.Media.DISPLAY_NAME, name);
            values.put(android.provider.MediaStore.Images.Media.MIME_TYPE, "image/png");
            values.put(android.provider.MediaStore.Images.Media.RELATIVE_PATH,
                    android.os.Environment.DIRECTORY_PICTURES + "/at2i");
            android.net.Uri uri = getContentResolver().insert(
                    android.provider.MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values);
            if (uri == null) {
                toast("相册不接受这张图");
                return;
            }
            java.io.OutputStream out = getContentResolver().openOutputStream(uri);
            out.write(raw);
            out.close();
            toast("已存进相册");
        } catch (Exception error) {
            toast("存相册失败：" + error.getMessage());
        }
    }

    private class Bridge {
        @JavascriptInterface
        public void say(final String text) {
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    status.setText(text);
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
    }
}
