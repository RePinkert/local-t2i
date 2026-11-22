package com.at2i.node;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;
import android.util.Log;

public class NodeService extends Service {

    public static final String TAG = "at2i";
    public static final String CHANNEL = "at2i-node";

    private NodeServer server;

    @Override
    public void onCreate() {
        super.onCreate();
        NotificationChannel channel = new NotificationChannel(
                CHANNEL, "文生图节点", NotificationManager.IMPORTANCE_LOW);
        NotificationManager manager = getSystemService(NotificationManager.class);
        manager.createNotificationChannel(channel);
        startForeground(7, notification("节点启动中"));
        try {
            server = new NodeServer(this);
            server.start(8082);
            startForeground(7, notification("节点已在 " + server.port() + " 端口待命"));
        } catch (Exception error) {
            Log.e(TAG, "the node server could not start", error);
            startForeground(7, notification("节点启动失败：" + error.getMessage()));
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && "prepare".equals(intent.getAction())) {
            new Thread(new Runnable() {
                @Override
                public void run() {
                    prepare();
                }
            }).start();
        }
        return START_STICKY;
    }

    private void prepare() {
        ModelStore store = new ModelStore(this);
        try {
            store.unpackBinary();
            store.download(
                    "https://huggingface.co/kostakoff/stable-diffusion-v1-5-GGUF/resolve/main/v1-5-pruned_Q8_0.gguf",
                    store.checkpointQ8(),
                    "148a269718917aec66470ed1c83f360908db2447a4421282db1530ad4acb703a",
                    new ModelStore.Progress() {
                        @Override
                        public void running(String name, long done, long total) {
                            startForeground(7, notification("姝ｅ湪涓嬭浇 " + name + " " + (done * 100 / total) + "%"));
                        }

                        @Override
                        public void done(String name) {
                            startForeground(7, notification("宸插氨缁細" + name));
                        }
                    });
            store.download(
                    "https://huggingface.co/gpustack/stable-diffusion-v1-5-GGUF/resolve/main/stable-diffusion-v1-5-Q4_0.gguf",
                    store.checkpoint(),
                    "c2f6e92f9d08d69cc673a1003528ac8199274b3c0eaec88d5fbefe5af67bd42b",
                    new ModelStore.Progress() {
                        @Override
                        public void running(String name, long done, long total) {
                            startForeground(7, notification("正在下载 " + name + " " + (done * 100 / total) + "%"));
                        }

                        @Override
                        public void done(String name) {
                            startForeground(7, notification("已就绪：" + name));
                        }
                    });
            store.download(
                    "https://huggingface.co/madebyollin/taesd/resolve/main/diffusion_pytorch_model.safetensors",
                    store.vae(),
                    "db169d69145ec4ff064e49d99c95fa05d3eb04ee453de35824a6d0f325513549",
                    new ModelStore.Progress() {
                        @Override
                        public void running(String name, long done, long total) {
                            startForeground(7, notification("正在下载 " + name));
                        }

                        @Override
                        public void done(String name) {
                            startForeground(7, notification("已就绪：" + name));
                        }
                    });
            store.download(
                    "https://huggingface.co/leejet/MOSS-Image-SFT-GGUF/resolve/main/MOSS-Image-SFT-Q4_K.gguf",
                    store.moss(),
                    "902dbb0364d8b313cd91792b3cfe7c87b987386f0c5414986f3f1027b82b2225",
                    new ModelStore.Progress() {
                        @Override
                        public void running(String name, long done, long total) {
                            startForeground(7, notification("正在下载 " + name + " " + (done * 100 / total) + "%"));
                        }

                        @Override
                        public void done(String name) {
                            startForeground(7, notification("已就绪：" + name));
                        }
                    });
            store.download(
                    "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/main/Qwen3.5-9B-UD-IQ2_XXS.gguf",
                    store.textEncoder(),
                    "570ce2bbc92545cffbcb01df43cba59d86093dadc34c25da9f554d256bc70b91",
                    new ModelStore.Progress() {
                        @Override
                        public void running(String name, long done, long total) {
                            startForeground(7, notification("正在下载 " + name + " " + (done * 100 / total) + "%"));
                        }

                        @Override
                        public void done(String name) {
                            startForeground(7, notification("已就绪：" + name));
                        }
                    });
            store.download(
                    "https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors",
                    store.mossVae(),
                    "d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b",
                    new ModelStore.Progress() {
                        @Override
                        public void running(String name, long done, long total) {
                            startForeground(7, notification("正在下载 " + name + " " + (done * 100 / total) + "%"));
                        }

                        @Override
                        public void done(String name) {
                            startForeground(7, notification("已就绪：" + name));
                        }
                    });
            store.download(
                    "https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/resolve/main/tokenizer/tokenizer.json",
                    store.mossTokenizer(),
                    "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
                    new ModelStore.Progress() {
                        @Override
                        public void running(String name, long done, long total) {
                            startForeground(7, notification("正在下载 " + name));
                        }

                        @Override
                        public void done(String name) {
                            startForeground(7, notification("已就绪：" + name));
                        }
                    });
            store.download(
                    "https://huggingface.co/latent-consistency/lcm-lora-sdv1-5/resolve/main/pytorch_lora_weights.safetensors",
                    store.lora(),
                    "8f90d840e075ff588a58e22c6586e2ae9a6f7922996ee6649a7f01072333afe4",
                    new ModelStore.Progress() {
                        @Override
                        public void running(String name, long done, long total) {
                            startForeground(7, notification("正在下载 " + name));
                        }

                        @Override
                        public void done(String name) {
                            startForeground(7, notification("全部就绪"));
                        }
                    });
        } catch (Exception error) {
            Log.e(TAG, "the model could not be fetched", error);
            startForeground(7, notification("下载失败：" + error.getMessage()));
        }
    }

    private Notification notification(String text) {
        Intent open = new Intent(this, MainActivity.class);
        PendingIntent pending = PendingIntent.getActivity(
                this, 0, open, PendingIntent.FLAG_IMMUTABLE);
        Notification.Builder builder = new Notification.Builder(this, CHANNEL)
                .setContentTitle("文生图节点")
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
        if (server != null) {
            server.stop();
        }
        super.onDestroy();
    }
}
