#!/usr/bin/env bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
SKIP_BUILD=0
TARGET_DIR=""
for arg in "$@"; do
    case "$arg" in
        --no-build)
            SKIP_BUILD=1
            ;;
        *)
            TARGET_DIR="$arg"
            ;;
    esac
done
TARGET_DIR="${TARGET_DIR:-$HOME/.local/bin}"
SHARE_DIR="$HOME/.local/share/transcriber"
SERVICES_DIR="$HOME/Library/Services"
WORKFLOW_SRC="$DIR/macos/Transcribe.workflow"
WORKFLOW_DST="$SERVICES_DIR/Transcribe.workflow"
BUILD_TARGET_DIR="${CARGO_TARGET_DIR:-$DIR/target}"

# 1. Compile release binaries
if [ "$SKIP_BUILD" -eq 0 ]; then
    echo "Building release binaries..."
    (cd "$DIR" && cargo build --release)
else
    echo "Skipping build (--no-build)."
fi

# 2. Ensure target and share directories exist
mkdir -p "$TARGET_DIR"
mkdir -p "$SHARE_DIR"

# 3. Install the compiled binaries directly into TARGET_DIR
if [ -f "$BUILD_TARGET_DIR/release/transcribe" ]; then
    echo "Installing binaries to $TARGET_DIR..."
    cp -f "$BUILD_TARGET_DIR/release/transcribe" "$TARGET_DIR/transcribe"
    chmod +x "$TARGET_DIR/transcribe"

    # Sign binaries on macOS
    if command -v codesign >/dev/null 2>&1; then
        codesign -s - -f "$TARGET_DIR/transcribe" >/dev/null 2>&1 || true
    fi
elif [ "$SKIP_BUILD" -eq 1 ] && [ -x "$TARGET_DIR/transcribe" ]; then
    echo "Reusing existing binary at $TARGET_DIR/transcribe..."
else
    echo "error: built binary not found at $BUILD_TARGET_DIR/release/transcribe" >&2
    exit 1
fi

# 4. Link shared models to ~/.local/share/transcriber so binaries resolve them independently
ln -sfn "$DIR/models" "$SHARE_DIR/models"

# 5. Install Finder Quick Action
if [ -d "$WORKFLOW_SRC" ]; then
    echo "Installing Finder Quick Action to $WORKFLOW_DST..."
    mkdir -p "$SERVICES_DIR"
    rm -rf "$WORKFLOW_DST"
    cp -R "$WORKFLOW_SRC" "$WORKFLOW_DST"

    if [ "$TARGET_DIR" != "$HOME/.local/bin" ] && [ -x /usr/bin/python3 ]; then
        /usr/bin/python3 - "$WORKFLOW_DST/Contents/document.wflow" "$TARGET_DIR" <<'PY'
import plistlib, shlex, sys

wflow_path, target_dir = sys.argv[1], sys.argv[2]
with open(wflow_path, "rb") as f:
    doc = plistlib.load(f)

params = doc["actions"][0]["action"]["ActionParameters"]
prefix = f'TRANSCRIBE_BIN={shlex.quote(target_dir + "/transcribe")}\n'
params["COMMAND_STRING"] = prefix + params["COMMAND_STRING"]

with open(wflow_path, "wb") as f:
    plistlib.dump(doc, f, fmt=plistlib.FMT_XML, sort_keys=True)
PY
    fi

    if [ -x /System/Library/CoreServices/pbs ]; then
        /System/Library/CoreServices/pbs -update >/dev/null 2>&1 || true
    fi
fi

# 6. Remove root copies from the repository so it remains clean
rm -f "$DIR/transcribe"

# 7. Detect user shell configuration file
DETECTED_SHELL="${SHELL##*/}"
case "$DETECTED_SHELL" in
    zsh)
        CONFIG_FILE="$HOME/.zshrc"
        ;;
    bash)
        if [ -f "$HOME/.bashrc" ]; then
            CONFIG_FILE="$HOME/.bashrc"
        else
            CONFIG_FILE="$HOME/.bash_profile"
        fi
        ;;
    *)
        CONFIG_FILE="$HOME/.profile"
        ;;
esac

echo ""
echo "Installation complete."
echo "Binary installed in: $TARGET_DIR"
echo "  - $TARGET_DIR/transcribe"
if [ -d "$WORKFLOW_DST" ]; then
    echo "Finder Quick Action installed in: $WORKFLOW_DST"
    echo "  Right-click an audio or video file in Finder -> Quick Actions -> Transcribe"
fi
echo ""

# Check if TARGET_DIR is in PATH
case ":$PATH:" in
    *":$TARGET_DIR:"*)
        ;;
    *)
        echo "Note: '$TARGET_DIR' was not found in your current PATH."
        echo "Add it by appending this line to $CONFIG_FILE:"
        echo "  export PATH=\"$TARGET_DIR:\$PATH\""
        echo ""
        ;;
esac

echo "Please reload your shell configuration by running:"
echo "  source $CONFIG_FILE"
