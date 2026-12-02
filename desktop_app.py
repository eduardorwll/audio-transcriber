#!/usr/bin/env python3
"""Native Linux desktop wrapper (Wayland / Hyprland ready) for audio-transcriber.

Starts the local HTTP backend on an ephemeral localhost port and displays the Web UI
inside a native desktop window (GTK3 + WebKit2GTK primary, PySide6 QtWebEngine fallback).
When the window closes, the local backend shuts down automatically.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import urllib.request
from pathlib import Path

# Wayland / Hyprland defaults before importing GUI toolkits.
os.environ.setdefault("GDK_BACKEND", "wayland,x11")
os.environ.setdefault("QT_QPA_PLATFORM", "wayland;xcb")
if os.environ.get("WAYLAND_DISPLAY"):
    # Prevents blank/flickering WebKitGTK windows on Hyprland with certain GPU drivers.
    os.environ.setdefault("WEBKIT_DISABLE_DMABUF_RENDERER", "1")

from web_ui import APP_DIR, resolve_outputs_dir, start_background_server

APP_ID = "audio-transcriber"
APP_TITLE = "Audio Transcriber"
DEFAULT_WIDTH = 1220
DEFAULT_HEIGHT = 860


def _default_downloads_dir() -> Path:
    downloads = Path.home() / "Downloads"
    return downloads if downloads.is_dir() else Path.home()


def _find_icon_path() -> Path | None:
    candidates = [
        APP_DIR / "audio-transcriber.svg",
        APP_DIR / "packaging" / "audio-transcriber.svg",
        APP_DIR.parent.parent / "audio-transcriber.svg",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _can_use_gtk() -> bool:
    try:
        import gi

        gi.require_version("Gtk", "3.0")
        gi.require_version("WebKit2", "4.1")
        from gi.repository import Gtk, WebKit2  # noqa: F401

        return True
    except Exception:
        return False


def _can_use_qt() -> bool:
    try:
        from PySide6.QtWebEngineWidgets import QWebEngineView  # noqa: F401
        from PySide6.QtWidgets import QApplication  # noqa: F401

        return True
    except Exception:
        return False


def _run_gtk_window(url: str, width: int, height: int, dev_tools: bool) -> int:
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("WebKit2", "4.1")
    from gi.repository import GLib, Gtk, WebKit2

    GLib.set_prgname(APP_ID)
    GLib.set_application_name(APP_TITLE)

    gtk_settings = Gtk.Settings.get_default()
    if gtk_settings is not None:
        gtk_settings.set_property("gtk-application-prefer-dark-theme", True)

    window = Gtk.Window(title=APP_TITLE)
    window.set_wmclass(APP_ID, APP_TITLE)
    window.set_default_size(width, height)

    icon_path = _find_icon_path()
    if icon_path is not None:
        try:
            window.set_icon_from_file(str(icon_path))
        except Exception:
            pass

    settings = WebKit2.Settings()
    settings.set_enable_javascript(True)
    settings.set_enable_html5_local_storage(True)
    settings.set_enable_developer_extras(dev_tools)
    if hasattr(settings, "set_javascript_can_access_clipboard"):
        settings.set_javascript_can_access_clipboard(True)

    web_context = WebKit2.WebContext.get_default()

    def on_download_started(_context, download) -> None:
        def on_decide_destination(dl, suggested_filename: str) -> bool:
            name = Path(suggested_filename or "transcript.txt").name
            dialog = Gtk.FileChooserDialog(
                title="Save File",
                parent=window,
                action=Gtk.FileChooserAction.SAVE,
            )
            dialog.add_buttons(
                Gtk.STOCK_CANCEL,
                Gtk.ResponseType.CANCEL,
                Gtk.STOCK_SAVE,
                Gtk.ResponseType.ACCEPT,
            )
            dialog.set_do_overwrite_confirmation(True)
            dialog.set_current_folder(str(_default_downloads_dir()))
            dialog.set_current_name(name)

            response = dialog.run()
            dest_path = dialog.get_filename() if response == Gtk.ResponseType.ACCEPT else None
            dialog.destroy()

            if dest_path:
                dl.set_destination(Path(dest_path).resolve().as_uri())
                return True
            dl.cancel()
            return False

        download.connect("decide-destination", on_decide_destination)

    web_context.connect("download-started", on_download_started)

    webview = WebKit2.WebView.new_with_context(web_context)
    webview.set_settings(settings)
    webview.load_uri(url)

    window.add(webview)
    window.connect("destroy", Gtk.main_quit)

    # Allow Ctrl+C from terminal to close the GTK loop cleanly.
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, Gtk.main_quit)
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, Gtk.main_quit)

    window.show_all()
    Gtk.main()
    return 0


def _run_qt_window(url: str, width: int, height: int, dev_tools: bool) -> int:
    from PySide6.QtCore import QTimer, QUrl
    from PySide6.QtGui import QIcon
    from PySide6.QtWebEngineCore import QWebEngineProfile, QWebEngineSettings
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow

    app = QApplication([APP_ID])
    app.setApplicationName(APP_TITLE)
    app.setDesktopFileName(APP_ID)

    icon_path = _find_icon_path()
    if icon_path is not None:
        app.setWindowIcon(QIcon(str(icon_path)))

    window = QMainWindow()
    window.setWindowTitle(APP_TITLE)
    window.resize(width, height)

    view = QWebEngineView(window)
    view.settings().setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanAccessClipboard, True)
    view.settings().setAttribute(QWebEngineSettings.WebAttribute.LocalStorageEnabled, True)
    if dev_tools:
        os.environ.setdefault("QTWEBENGINE_REMOTE_DEBUGGING", "9222")

    profile = QWebEngineProfile.defaultProfile()

    def on_download_requested(download) -> None:
        suggested = Path(download.suggestedFileName() or "transcript.txt").name
        initial = str(_default_downloads_dir() / suggested)
        dest, _ = QFileDialog.getSaveFileName(window, "Save File", initial)
        if not dest:
            download.cancel()
            return
        dest_path = Path(dest)
        download.setDownloadDirectory(str(dest_path.parent))
        download.setDownloadFileName(dest_path.name)
        download.accept()

    profile.downloadRequested.connect(on_download_requested)

    view.setUrl(QUrl(url))
    window.setCentralWidget(view)
    window.show()

    # Let Python signal handlers run while Qt event loop is active.
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())
    pulse = QTimer()
    pulse.start(250)
    pulse.timeout.connect(lambda: None)

    return app.exec()


def _select_backend(requested: str) -> str:
    if requested == "gtk":
        if not _can_use_gtk():
            raise RuntimeError("GTK3 + WebKit2 4.1 (python-gobject + webkit2gtk-4.1) is not available.")
        return "gtk"
    if requested == "qt":
        if not _can_use_qt():
            raise RuntimeError("PySide6 QtWebEngine is not available.")
        return "qt"
    if _can_use_gtk():
        return "gtk"
    if _can_use_qt():
        return "qt"
    raise RuntimeError(
        "No supported native WebView backend found. Install either:\n"
        "  - GTK3 + WebKit2GTK: sudo pacman -S python-gobject webkit2gtk-4.1\n"
        "  - or PySide6 QtWebEngine: sudo pacman -S pyside6 qt6-webengine"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Launch Audio Transcriber in a native Linux desktop window (Wayland / Hyprland)."
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "gtk", "qt"],
        default=os.environ.get("AUDIO_TRANSCRIBER_BACKEND", "auto"),
        help="Native WebView backend. Default: auto (prefers GTK3/WebKit2, falls back to QtWebEngine).",
    )
    parser.add_argument("--port", type=int, default=0, help="Local backend port (0 = automatic free port).")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Initial window width.")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="Initial window height.")
    parser.add_argument("--devtools", action="store_true", help="Enable WebView developer tools.")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Verify backend startup, /api/config response, and GUI backend availability without opening a window.",
    )
    args = parser.parse_args()

    backend = _select_backend(args.backend)
    server, _thread, url = start_background_server(host="127.0.0.1", port=args.port)

    try:
        if args.self_test:
            with urllib.request.urlopen(f"{url}/api/config", timeout=5) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Unexpected /api/config status: {resp.status}")
                payload = json.loads(resp.read().decode("utf-8"))
            print(
                json.dumps(
                    {
                        "ok": True,
                        "backend": backend,
                        "url": url,
                        "outputs_dir": str(resolve_outputs_dir()),
                        "has_whisper_cli": payload.get("has_whisper_cli"),
                        "has_ffmpeg": payload.get("has_ffmpeg"),
                    },
                    indent=2,
                )
            )
            return 0

        if backend == "gtk":
            return _run_gtk_window(url, args.width, args.height, args.devtools)
        return _run_qt_window(url, args.width, args.height, args.devtools)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
