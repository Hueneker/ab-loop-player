package com.abloop.player;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;

/**
 * Keeps the app alive while something is playing, like a normal music player:
 * a "now playing" notification (with play/pause) and a partial wake lock, so
 * playback, the A-B loop and the metronome keep going with the screen off.
 */
public class PlaybackService extends Service {

    static final String ACTION_UPDATE = "com.abloop.player.UPDATE";
    static final String ACTION_TOGGLE = "com.abloop.player.TOGGLE";
    static final String ACTION_STOP = "com.abloop.player.STOP";
    static final String EXTRA_TITLE = "title";
    static final String EXTRA_PLAYING = "playing";

    private static final String CHANNEL = "playback";
    private static final int NOTE_ID = 1;

    private PowerManager.WakeLock wake;

    @Override
    public IBinder onBind(Intent intent) { return null; }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent != null ? intent.getAction() : null;

        if (ACTION_TOGGLE.equals(action)) {
            MainActivity.toggleFromNotification();
            return START_NOT_STICKY;
        }
        if (ACTION_STOP.equals(action)) {
            MainActivity.pauseFromNotification();
            stopSelf();
            return START_NOT_STICKY;
        }

        String title = intent != null ? intent.getStringExtra(EXTRA_TITLE) : null;
        boolean playing = intent == null || intent.getBooleanExtra(EXTRA_PLAYING, true);
        Notification n = build(title == null ? "구간반복 플레이어" : title, playing);

        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTE_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK);
        } else {
            startForeground(NOTE_ID, n);
        }

        if (wake == null) {
            PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
            wake = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "abloop:playback");
            wake.setReferenceCounted(false);
        }
        if (playing) wake.acquire(4 * 60 * 60 * 1000L);   // safety cap: 4 hours
        else if (wake.isHeld()) wake.release();

        return START_NOT_STICKY;
    }

    private Notification build(String title, boolean playing) {
        NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        if (nm.getNotificationChannel(CHANNEL) == null) {
            NotificationChannel ch = new NotificationChannel(CHANNEL, "재생", NotificationManager.IMPORTANCE_LOW);
            ch.setShowBadge(false);
            nm.createNotificationChannel(ch);
        }
        int imm = PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT;

        Intent open = new Intent(this, MainActivity.class).setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP);
        PendingIntent openPi = PendingIntent.getActivity(this, 0, open, imm);
        PendingIntent togglePi = PendingIntent.getService(this, 1,
                new Intent(this, PlaybackService.class).setAction(ACTION_TOGGLE), imm);
        PendingIntent stopPi = PendingIntent.getService(this, 2,
                new Intent(this, PlaybackService.class).setAction(ACTION_STOP), imm);

        Notification.Builder b = new Notification.Builder(this, CHANNEL)
                .setSmallIcon(R.drawable.ic_stat_note)
                .setContentTitle(title)
                .setContentText(playing ? "재생 중" : "일시정지")
                .setContentIntent(openPi)
                .setOngoing(playing)
                .setShowWhen(false)
                .setVisibility(Notification.VISIBILITY_PUBLIC)
                .setCategory(Notification.CATEGORY_TRANSPORT)
                .addAction(new Notification.Action.Builder(null, playing ? "일시정지" : "재생", togglePi).build())
                .addAction(new Notification.Action.Builder(null, "닫기", stopPi).build());
        if (Build.VERSION.SDK_INT >= 31) {
            b.setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE);
        }
        return b.build();
    }

    @Override
    public void onDestroy() {
        if (wake != null && wake.isHeld()) wake.release();
        super.onDestroy();
    }
}
