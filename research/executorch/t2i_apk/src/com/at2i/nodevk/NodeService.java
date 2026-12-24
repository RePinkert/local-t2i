package com.at2i.nodevk;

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

    public static final String TAG = "at2i-vk";
    public static final String CHANNEL = "at2i-node-vk";

    private NodeServer server;

    private void promoteForeground(String text) {
        Notification n = buildNotification(text);
        try {
            if (Build.VERSION.SDK_INT >= 29) {
                startForeground(17, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC);
            } else {
                startForeground(17, n);
            }
        } catch (Throwable t) {
            Log.e(TAG, "startForeground failed", t);
        }
    }

    @Override
    public void onCreate() {
        super.onCreate();
        try {
            NotificationChannel channel = new NotificationChannel(
                    CHANNEL, "文生图 VK", NotificationManager.IMPORTANCE_LOW);
            NotificationManager manager = getSystemService(NotificationManager.class);
            if (manager != null) {
                manager.createNotificationChannel(channel);
            }
        } catch (Throwable t) {
            Log.e(TAG, "channel init failed", t);
        }
        promoteForeground("Vulkan 服务启动中");
        try {
            server = new NodeServer(this);
            server.start(NodeServer.HTTP_PORT);
            promoteForeground("已在 " + server.port() + " 端口待命 (Vulkan)");
        } catch (Throwable e) {
            Log.e(TAG, "server start failed", e);
            promoteForeground("启动失败：" + e.getMessage());
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        return START_NOT_STICKY;
    }

    private Notification buildNotification(String text) {
        Intent open = new Intent(this, MainActivity.class);
        PendingIntent pending = PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, CHANNEL)
                .setContentTitle("文生图 VK")
                .setContentText(text)
                .setSmallIcon(android.R.drawable.ic_menu_gallery)
                .setContentIntent(pending)
                .build();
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
