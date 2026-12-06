package com.abloop.player;

import android.app.Activity;
import android.Manifest;
import android.content.ClipData;
import android.content.ContentUris;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.provider.MediaStore;
import android.webkit.JavascriptInterface;
import org.json.JSONArray;
import org.json.JSONObject;
import android.content.Context;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;

import java.io.InputStream;
import java.util.HashMap;
import java.util.Map;

/**
 * Wraps the A-B loop player page (assets/index.html) in a full-screen WebView.
 * Adds what a bare WebView lacks: the file picker (multi-select audio/video),
 * full-screen video, and the back key closing full screen.
 */
public class MainActivity extends Activity {

    private static final int PICK_FILES = 1001;
    private static final int PERM_MEDIA = 1002;
    private static final int PERM_NOTIFY = 1003;

    // so the playback notification's buttons can reach the page
    private static MainActivity current;
    private static boolean serviceOn = false;
    private boolean askedNotify = false;
    // The page is served from this https address (from the APK's assets) instead of file://,
    // so it can send the headers that let the AI engine use several CPU cores.
    private static final String HOST = "appassets.androidplatform.net";
    private static final String HOME = "https://" + HOST + "/index.html";

    private WebView web;

    /**
     * A WebView that never tells the page it went invisible. Normally, when another app is opened
     * or the screen turns off, the WebView reports itself hidden and the browser engine pauses media
     * and slows timers. Ignoring those changes lets playback, the A-B loop and the metronome carry
     * on in the background like a regular music app (the foreground service keeps the app alive).
     */
    static class KeepPlayingWebView extends WebView {
        KeepPlayingWebView(Context c) { super(c); }

        @Override
        protected void onWindowVisibilityChanged(int visibility) {
            if (visibility != View.GONE) super.onWindowVisibilityChanged(View.VISIBLE);
        }

        @Override
        protected void onVisibilityChanged(View changedView, int visibility) {
            super.onVisibilityChanged(changedView, View.VISIBLE);
        }
    }
    private FrameLayout root;
    private ValueCallback<Uri[]> pendingPick;
    private View fullView;
    private WebChromeClient.CustomViewCallback fullCallback;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        root = new FrameLayout(this);
        root.setBackgroundColor(Color.parseColor("#232324"));
        web = new KeepPlayingWebView(this);
        web.setBackgroundColor(Color.parseColor("#232324"));
        root.addView(web, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        setContentView(root);

        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);              // saved loop sections (localStorage)
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setAllowFileAccess(true);
        s.setAllowContentAccess(true);
        s.setLoadWithOverviewMode(true);
        s.setUseWideViewPort(true);
        s.setSupportZoom(false);
        s.setTextZoom(100);                        // ignore the phone's system font-size setting
        // keep the page's process at full priority while the app is in the background
        if (Build.VERSION.SDK_INT >= 26) web.setRendererPriorityPolicy(WebView.RENDERER_PRIORITY_IMPORTANT, false);

        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
                Uri u = req.getUrl();
                if (HOST.equals(u.getHost())) return false;
                try { startActivity(new Intent(Intent.ACTION_VIEW, u)); } catch (Exception ignored) { }
                return true;
            }

            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest req) {
                Uri u = req.getUrl();
                if (!"https".equals(u.getScheme()) || !HOST.equals(u.getHost())) return null;
                String path = u.getPath();
                if (path == null || path.equals("/")) path = "/index.html";
                Map<String, String> h = new HashMap<>();
                if (path.startsWith("/media/")) return serveMedia(path, h);
                h.put("Cross-Origin-Opener-Policy", "same-origin");
                h.put("Cross-Origin-Embedder-Policy", "credentialless");
                h.put("Cross-Origin-Resource-Policy", "same-origin");
                h.put("Cache-Control", "no-cache");
                try {
                    InputStream in = getAssets().open(path.substring(1));
                    return new WebResourceResponse(mime(path), null, 200, "OK", h, in);
                } catch (Exception e) {
                    return new WebResourceResponse("text/plain", "utf-8", 404, "Not Found", h, null);
                }
            }
        });

        web.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback,
                                             FileChooserParams params) {
                if (pendingPick != null) pendingPick.onReceiveValue(null);
                pendingPick = callback;
                Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType("*/*");
                i.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{"audio/*", "video/*"});
                i.putExtra(Intent.EXTRA_ALLOW_MULTIPLE,
                        params.getMode() == FileChooserParams.MODE_OPEN_MULTIPLE);
                try {
                    startActivityForResult(i, PICK_FILES);
                } catch (Exception e) {
                    pendingPick = null;
                    return false;
                }
                return true;
            }

            @Override
            public void onShowCustomView(View view, CustomViewCallback callback) {
                if (fullView != null) { callback.onCustomViewHidden(); return; }
                fullView = view;
                fullCallback = callback;
                root.addView(view, new FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
                setFullscreenBars(true);
            }

            @Override
            public void onHideCustomView() {
                if (fullView == null) return;
                root.removeView(fullView);
                fullView = null;
                if (fullCallback != null) fullCallback.onCustomViewHidden();
                fullCallback = null;
                setFullscreenBars(false);
            }
        });

        web.addJavascriptInterface(new FsBridge(), "AndroidFS");
        web.addJavascriptInterface(new PlayerBridge(), "AndroidPlayer");
        current = this;

        if (savedInstanceState != null) web.restoreState(savedInstanceState);
        else web.loadUrl(HOME);
    }

    // ---------- built-in file browser ----------

    private String[] mediaPerms() {
        if (android.os.Build.VERSION.SDK_INT >= 33)
            return new String[]{"android.permission.READ_MEDIA_AUDIO", "android.permission.READ_MEDIA_VIDEO"};
        return new String[]{Manifest.permission.READ_EXTERNAL_STORAGE};
    }

    private boolean hasMediaPerm() {
        for (String p : mediaPerms())
            if (checkSelfPermission(p) == PackageManager.PERMISSION_GRANTED) return true;
        return false;
    }

    /** Streams a music/video file found by the file browser: /media/a/<id> or /media/v/<id> */
    private WebResourceResponse serveMedia(String path, Map<String, String> h) {
        try {
            String[] p = path.split("/");
            boolean audio = "a".equals(p[2]);
            long id = Long.parseLong(p[3]);
            Uri uri = ContentUris.withAppendedId(audio
                    ? MediaStore.Audio.Media.EXTERNAL_CONTENT_URI
                    : MediaStore.Video.Media.EXTERNAL_CONTENT_URI, id);
            String type = getContentResolver().getType(uri);
            InputStream in = getContentResolver().openInputStream(uri);
            return new WebResourceResponse(type != null ? type : "application/octet-stream", null, 200, "OK", h, in);
        } catch (Exception e) {
            return new WebResourceResponse("text/plain", "utf-8", 404, "Not Found", h, null);
        }
    }

    private void listInto(JSONArray out, Uri collection, String kind) {
        String[] cols = {"_id", "_display_name", "_data", "_size", "duration", "mime_type", "date_modified"};
        try (Cursor c = getContentResolver().query(collection, cols, null, null, null)) {
            if (c == null) return;
            while (c.moveToNext()) {
                JSONObject o = new JSONObject();
                o.put("id", c.getLong(0));
                o.put("k", kind);
                o.put("name", c.getString(1));
                o.put("path", c.getString(2));
                o.put("size", c.getLong(3));
                o.put("dur", c.getLong(4));
                o.put("mime", c.getString(5));
                o.put("mod", c.getLong(6));
                out.put(o);
            }
        } catch (Exception ignored) { }
    }

    private class FsBridge {
        @JavascriptInterface
        public boolean hasPermission() { return hasMediaPerm(); }

        @JavascriptInterface
        public void requestPermission() {
            runOnUiThread(() -> requestPermissions(mediaPerms(), PERM_MEDIA));
        }

        @JavascriptInterface
        public String listMedia() {
            JSONArray out = new JSONArray();
            if (!hasMediaPerm()) return out.toString();
            listInto(out, MediaStore.Audio.Media.EXTERNAL_CONTENT_URI, "a");
            listInto(out, MediaStore.Video.Media.EXTERNAL_CONTENT_URI, "v");
            return out.toString();
        }
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] perms, int[] results) {
        super.onRequestPermissionsResult(code, perms, results);
        if (code == PERM_MEDIA && web != null)
            web.evaluateJavascript("window.onFsPermission&&window.onFsPermission(" + hasMediaPerm() + ")", null);
    }

    private static String mime(String path) {
        String p = path.toLowerCase();
        if (p.endsWith(".html")) return "text/html";
        if (p.endsWith(".js") || p.endsWith(".mjs")) return "text/javascript";
        if (p.endsWith(".wasm")) return "application/wasm";
        if (p.endsWith(".css")) return "text/css";
        if (p.endsWith(".json")) return "application/json";
        if (p.endsWith(".svg")) return "image/svg+xml";
        if (p.endsWith(".png")) return "image/png";
        return "application/octet-stream";
    }

    private void setFullscreenBars(boolean on) {
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            WindowInsetsController c = getWindow().getInsetsController();
            if (c == null) return;
            if (on) {
                c.hide(WindowInsets.Type.systemBars());
                c.setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
            } else {
                c.show(WindowInsets.Type.systemBars());
            }
        } else {
            getWindow().getDecorView().setSystemUiVisibility(on
                    ? View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                      | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                    : 0);
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        if (requestCode != PICK_FILES) { super.onActivityResult(requestCode, resultCode, data); return; }
        if (pendingPick == null) return;
        Uri[] result = null;
        if (resultCode == RESULT_OK && data != null) {
            ClipData clip = data.getClipData();
            if (clip != null && clip.getItemCount() > 0) {
                result = new Uri[clip.getItemCount()];
                for (int i = 0; i < clip.getItemCount(); i++) result[i] = clip.getItemAt(i).getUri();
            } else if (data.getData() != null) {
                result = new Uri[]{data.getData()};
            }
        }
        pendingPick.onReceiveValue(result);
        pendingPick = null;
    }

    // Back key: let the page step back first (close a menu, go up a folder,
    // leave the metronome or file list); only leave the app when nothing is open.
    @Override
    public void onBackPressed() {
        if (fullView != null) {
            web.getWebChromeClient().onHideCustomView();
            return;
        }
        if (web == null) { super.onBackPressed(); return; }
        web.evaluateJavascript("(window.appBack&&window.appBack())?'1':'0'", v -> {
            if (!"\"1\"".equals(v)) leaveApp();
        });
    }

    private void leaveApp() {
        super.onBackPressed();
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        web.saveState(out);
    }

    // Playback keeps going when the screen turns off or another app is opened,
    // so the WebView is deliberately not paused in onPause().

    // ---------- background playback (see PlaybackService) ----------

    private class PlayerBridge {
        @JavascriptInterface
        public void setPlaying(boolean playing, String title) {
            runOnUiThread(() -> updateService(playing, title));
        }
    }

    private void updateService(boolean playing, String title) {
        if (!playing && !serviceOn) return;
        if (playing && Build.VERSION.SDK_INT >= 33 && !askedNotify
                && checkSelfPermission("android.permission.POST_NOTIFICATIONS") != PackageManager.PERMISSION_GRANTED) {
            askedNotify = true;
            requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, PERM_NOTIFY);
        }
        Intent i = new Intent(this, PlaybackService.class)
                .setAction(PlaybackService.ACTION_UPDATE)
                .putExtra(PlaybackService.EXTRA_TITLE, title)
                .putExtra(PlaybackService.EXTRA_PLAYING, playing);
        try {
            if (!serviceOn) startForegroundService(i); else startService(i);
            serviceOn = true;
        } catch (Exception ignored) { }
    }

    static void toggleFromNotification() {
        MainActivity a = current;
        if (a != null && a.web != null)
            a.runOnUiThread(() -> a.web.evaluateJavascript("window.appToggle&&window.appToggle()", null));
    }

    static void pauseFromNotification() {
        serviceOn = false;
        MainActivity a = current;
        if (a != null && a.web != null)
            a.runOnUiThread(() -> a.web.evaluateJavascript(
                    "window.ABP&&window.ABP.tracks.forEach(t=>t.el.pause());window.metroOn&&window.metroOn()&&window.metroStop()", null));
    }

    @Override
    protected void onDestroy() {
        if (current == this) current = null;
        if (serviceOn) { stopService(new Intent(this, PlaybackService.class)); serviceOn = false; }
        if (web != null) {
            web.destroy();
            web = null;
        }
        super.onDestroy();
    }
}
