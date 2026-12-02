#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH="${ARCH:-$(uname -m)}"
BUILD_DIR="$ROOT_DIR/build"
APPDIR="$BUILD_DIR/AudioTranscriber.AppDir"
TOOLS_DIR="$BUILD_DIR/tools"
DIST_DIR="$ROOT_DIR/dist"
OUTPUT_APPIMAGE="$DIST_DIR/AudioTranscriber-${ARCH}.AppImage"

APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-${ARCH}.AppImage"

echo "==> Preparing AppDir at $APPDIR"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/share/audio-transcriber" "$DIST_DIR" "$TOOLS_DIR"

# Copy application source (never bundle .env secrets or __pycache__)
cp "$ROOT_DIR/desktop_app.py" "$APPDIR/usr/share/audio-transcriber/"
cp "$ROOT_DIR/web_ui.py" "$APPDIR/usr/share/audio-transcriber/"
cp "$ROOT_DIR/transcribe.py" "$APPDIR/usr/share/audio-transcriber/"
cp -r "$ROOT_DIR/static" "$APPDIR/usr/share/audio-transcriber/"
cp -r "$ROOT_DIR/transcriber" "$APPDIR/usr/share/audio-transcriber/"
find "$APPDIR" -type d -name "__pycache__" -exec rm -rf {} +
find "$APPDIR" -type f -name "*.pyc" -delete

# Icon (PNG for AppImage .DirIcon spec + SVG for crisp scaling)
cp "$ROOT_DIR/packaging/audio-transcriber.svg" "$APPDIR/usr/share/audio-transcriber/audio-transcriber.svg"
if command -v rsvg-convert >/dev/null 2>&1; then
    rsvg-convert -w 256 -h 256 "$ROOT_DIR/packaging/audio-transcriber.svg" -o "$APPDIR/audio-transcriber.png"
else
    python3 - "$ROOT_DIR/packaging/audio-transcriber.svg" "$APPDIR/audio-transcriber.png" <<'PYEOF'
import sys
import gi
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import GdkPixbuf
pixbuf = GdkPixbuf.Pixbuf.new_from_file_at_scale(sys.argv[1], 256, 256, True)
pixbuf.savev(sys.argv[2], "png", [], [])
PYEOF
fi

# Desktop entry (StartupWMClass matches Wayland app_id for Hyprland)
cat > "$APPDIR/audio-transcriber.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Audio Transcriber
Comment=Local GPU audio & video transcription with Whisper.cpp and LLM summarization
Exec=AppRun
Icon=audio-transcriber
Categories=AudioVideo;Audio;
Terminal=false
StartupWMClass=audio-transcriber
EOF

# AppRun launcher (Wayland / Hyprland ready)
cat > "$APPDIR/AppRun" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(dirname "$(readlink -f "${0}")")"

export GDK_BACKEND="${GDK_BACKEND:-wayland,x11}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-wayland;xcb}"
if [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
    export WEBKIT_DISABLE_DMABUF_RENDERER="${WEBKIT_DISABLE_DMABUF_RENDERER:-1}"
fi

exec python3 "$HERE/usr/share/audio-transcriber/desktop_app.py" "$@"
EOF
chmod +x "$APPDIR/AppRun"

# Resolve or download appimagetool
APPIMAGETOOL_CMD=()
if command -v appimagetool >/dev/null 2>&1; then
    APPIMAGETOOL_CMD=("$(command -v appimagetool)")
else
    TOOL_BIN="$TOOLS_DIR/appimagetool-${ARCH}.AppImage"
    if [[ ! -x "$TOOL_BIN" ]]; then
        echo "==> Downloading appimagetool ($ARCH)..."
        curl -fL "$APPIMAGETOOL_URL" -o "$TOOL_BIN"
        chmod +x "$TOOL_BIN"
    fi
    APPIMAGETOOL_CMD=("$TOOL_BIN" "--appimage-extract-and-run")
fi

echo "==> Building $OUTPUT_APPIMAGE"
ARCH="$ARCH" "${APPIMAGETOOL_CMD[@]}" "$APPDIR" "$OUTPUT_APPIMAGE"
chmod +x "$OUTPUT_APPIMAGE"

echo ""
echo "==> Done! Built: $OUTPUT_APPIMAGE"
echo "    Size: $(du -h "$OUTPUT_APPIMAGE" | cut -f1)"
