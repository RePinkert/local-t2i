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
    public static volatile NodeServer activeServer;
    public static volatile int boundPort = NodeServer.HTTP_PORT;

    private NodeServer server;
    private NotificationManager manager;

    private void promoteForeground(String title, String text, int percent, boolean active) {
        Notification n = buildNotification(title, text, percent, active);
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

    private void updateNotification(String title, String text, int percent, boolean active) {
        if (manager == null) {
            return;
        }
        try {
            manager.notify(17, buildNotification(title, text, percent, active));
        } catch (Throwable t) {
            Log.e(TAG, "notify failed", t);
        }
    }

    @Override
    public void onCreate() {
        super.onCreate();
        try {
            manager = getSystemService(NotificationManager.class);
            NotificationChannel channel = new NotificationChannel(
                    CHANNEL, "文生图 VK", NotificationManager.IMPORTANCE_LOW);
            if (manager != null) {
                manager.createNotificationChannel(channel);
            }
        } catch (Throwable t) {
            Log.e(TAG, "channel init failed", t);
        }
        promoteForeground("文生图 VK", "Vulkan 服务启动中", -1, false);
        try {
            server = new NodeServer(this);
            server.store().markRunningJobInterrupted();
            server.setStatusListener(new NodeServer.StatusListener() {
                @Override
                public void onStatus(String title, String text, int percent, boolean active) {
                    updateNotification(title, text, percent, active);
                }
            });
            server.start(NodeServer.HTTP_PORT);
            boundPort = server.port();
            activeServer = server;
            promoteForeground("文生图 VK", "已在 127.0.0.1:" + boundPort + " 待命 (Vulkan)", -1, false);
        } catch (Throwable e) {
            Log.e(TAG, "server start failed", e);
            promoteForeground("文生图 VK", "启动失败：" + e.getMessage(), -1, false);
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        return START_NOT_STICKY;
    }

    private Notification buildNotification(String title, String text, int percent, boolean active) {
        Intent open = new Intent(this, MainActivity.class);
        PendingIntent pending = PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_IMMUTABLE);
        Notification.Builder b = new Notification.Builder(this, CHANNEL)
                .setContentTitle(title == null || title.isEmpty() ? "文生图 VK" : title)
                .setContentText(text == null ? "" : text)
                .setSmallIcon(android.R.drawable.ic_menu_gallery)
                .setContentIntent(pending)
                .setOngoing(active);
        if (active && percent >= 0 && percent <= 100) {
            b.setProgress(100, percent, false);
        } else if (active) {
            b.setProgress(0, 0, true);
        } else {
            b.setProgress(0, 0, false);
        }
        return b.build();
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
