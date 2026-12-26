package com.at2i.node;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.os.IBinder;
import android.util.Log;

import java.util.concurrent.atomic.AtomicBoolean;

public class NodeService extends Service {

    public static final String TAG = "at2i";
    public static final String CHANNEL = "at2i-node";

    public static volatile boolean downloading = false;
    public static volatile String downloadText = "";
    public static volatile int downloadPercent = 0;
    public static volatile NodeServer activeServer = null;
    public static volatile int boundPort = 8082;

    private static final AtomicBoolean PREPARING = new AtomicBoolean(false);

    private NodeServer server;

    @Override
    public void onCreate() {
        super.onCreate();
        new ModelStore(this).markRunningJobInterrupted();
        NotificationChannel channel = new NotificationChannel(
                CHANNEL, "文生图", NotificationManager.IMPORTANCE_LOW);
        NotificationManager manager = getSystemService(NotificationManager.class);
        manager.createNotificationChannel(channel);
        startForeground(7, notification("服务启动中"));
        try {
            server = new NodeServer(this);
            server.start(8082);
            boundPort = server.port();
            activeServer = server;
            startForeground(7, notification("已在 " + server.port() + " 端口待命"));
        } catch (Exception error) {
            Log.e(TAG, "the node server could not start", error);
            startForeground(7, notification("启动失败：" + error.getMessage()));
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && "prepare".equals(intent.getAction())) {
            if (PREPARING.compareAndSet(false, true)) {
                new Thread(new Runnable() {
                    @Override
                    public void run() {
                        try {
                            prepare();
                        } finally {
                            PREPARING.set(false);
                        }
                    }
                }).start();
            }
        }
        return START_STICKY;
    }

    private void report(String text, int percent) {
        downloadText = text;
        downloadPercent = percent;
        startForeground(7, notification(text));
    }

    private ModelStore.Progress progressOf(final int index, final int totalFiles) {
        return new ModelStore.Progress() {
            private int lastPct = -1;

            @Override
            public void running(String name, long done, long total) {
                int pct = total > 0 ? (int) (done * 100 / total) : 0;
                if (pct != lastPct) {
                    lastPct = pct;
                    int overall = ((index * 100) + pct) / totalFiles;
                    String doneMb = String.format(java.util.Locale.US, "%.0f", done / (1024.0 * 1024.0));
                    String totalMb = String.format(java.util.Locale.US, "%.0f", total / (1024.0 * 1024.0));
                    report("正在下载 (" + (index + 1) + "/" + totalFiles + ") " + name + " " + pct + "% (" + doneMb + "/" + totalMb + " MB)", overall);
                }
            }

            @Override
            public void done(String name) {
                int overall = ((index + 1) * 100) / totalFiles;
                report("已就绪：" + name, overall);
            }
        };
    }

    private void prepare() {
        downloading = true;
        ModelStore store = new ModelStore(this);
        try {
            report("正在准备运行时", 0);
            store.unpackBinary();
            store.download(
                    "https://huggingface.co/leejet/MOSS-Image-SFT-GGUF/resolve/main/MOSS-Image-SFT-Q4_K.gguf",
                    store.moss(),
                    "902dbb0364d8b313cd91792b3cfe7c87b987386f0c5414986f3f1027b82b2225",
                    progressOf(0, 4));
            store.download(
                    "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-UD-IQ2_XXS.gguf",
                    store.textEncoder(),
                    "570ce2bbc92545cffbcb01df43cba59d86093dadc34c25da9f554d256bc70b91",
                    progressOf(1, 4));
            store.download(
                    "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors",
                    store.mossVae(),
                    "d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b",
                    progressOf(2, 4));
            store.download(
                    "https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/resolve/main/tokenizer/tokenizer.json",
                    store.mossTokenizer(),
                    "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
                    progressOf(3, 4));
            report("模型全部就绪", 100);
        } catch (Exception error) {
            Log.e(TAG, "the model could not be fetched", error);
            report("下载失败：" + error.getMessage(), downloadPercent);
        } finally {
            downloading = false;
        }
    }

    private Notification notification(String text) {
        Intent open = new Intent(this, MainActivity.class);
        PendingIntent pending = PendingIntent.getActivity(
                this, 0, open, PendingIntent.FLAG_IMMUTABLE);
        Notification.Builder builder = new Notification.Builder(this, CHANNEL)
                .setContentTitle("文生图")
                .setContentText(text)
                .setSmallIcon(android.R.drawable.ic_menu_upload)
                .setContentIntent(pending);
        return builder.build();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    @Override
    public void onDestroy() {
        if (activeServer == server) {
            activeServer = null;
        }
        if (server != null) {
            server.stop();
        }
        super.onDestroy();
    }
}
