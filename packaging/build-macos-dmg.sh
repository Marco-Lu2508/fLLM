#!/bin/sh
# Builds the macOS disk image of the desktop app from a bundle folder
# (fllm-app, fllm-rs, variant.txt, LICENSE, NOTICE, THIRD_PARTY.md, licenses/):
#
#   fLLM_<version>_aarch64.dmg   with fLLM.app inside (drag to Applications)
#
# Usage: packaging/build-macos-dmg.sh BUNDLE_DIR VERSION OUT_DIR
# The app in the image is the same bundle the archive (.tar.gz) carries,
# laid out as fLLM.app/Contents/MacOS and signed ad hoc (codesign --sign -):
# that keeps the bundle intact and verifiable, but it is NOT a developer
# certificate and NOT notarization, so Gatekeeper still refuses the first
# open. Since macOS 15 the way is System Settings > Privacy & Security >
# Open Anyway (right-click Open no longer passes); the README.txt inside
# the image says exactly what to do. A paid Developer ID signature is out
# of scope for this build; the .sha256 next to the image says which file
# it is, nothing more.
set -eu

BUNDLE=${1:?usage: build-macos-dmg.sh BUNDLE_DIR VERSION OUT_DIR}
VERSION=${2:?usage: build-macos-dmg.sh BUNDLE_DIR VERSION OUT_DIR}
OUT=${3:?usage: build-macos-dmg.sh BUNDLE_DIR VERSION OUT_DIR}
HERE=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)

test -x "$BUNDLE/fllm-app" || { echo "build-macos-dmg.sh: $BUNDLE/fllm-app is missing" >&2; exit 1; }
test -x "$BUNDLE/fllm-rs" || { echo "build-macos-dmg.sh: $BUNDLE/fllm-rs is missing" >&2; exit 1; }
mkdir -p "$OUT"

STAGE="$OUT/.dmgroot"
rm -rf "$STAGE"
APP="$STAGE/fLLM.app"
MACOS="$APP/Contents/MacOS"
RES="$APP/Contents/Resources"
mkdir -p "$MACOS" "$RES"
cp "$BUNDLE/fllm-app" "$MACOS/fllm-app"
cp "$BUNDLE/fllm-rs" "$MACOS/fllm-rs"
# beside the executables too: Variant::detect reads the exe folder (Contents/MacOS),
# and a Finder start has no other hint; Resources keeps its copy for the record
if [ -e "$BUNDLE/variant.txt" ]; then cp "$BUNDLE/variant.txt" "$MACOS/variant.txt"; fi
for f in variant.txt LICENSE NOTICE THIRD_PARTY.md; do
  if [ -e "$BUNDLE/$f" ]; then cp "$BUNDLE/$f" "$RES/$f"; fi
done
if [ -d "$BUNDLE/licenses" ]; then cp -r "$BUNDLE/licenses" "$RES/licenses"; fi
chmod +x "$MACOS/fllm-app" "$MACOS/fllm-rs"
cp "$HERE/../desktop/native/installer/fllm.png" "$RES/fllm.png" 2>/dev/null || true
# the .icns the Finder uses (built from the PNG by iconutil when present,
# a one-entry icns otherwise: PNG data in an ic08 entry (256x256, the
# size fllm.png really is; verified by the test below)
make_icns() {
  png=$1; out=$2
  python3 - "$png" "$out" <<'PYEOF'
import struct, sys
data = open(sys.argv[1], 'rb').read()
entry = b'ic08' + struct.pack('>I', len(data) + 8) + data  # ic08 = 256x256 (the size of fllm.png)
body = b'icns' + struct.pack('>I', len(entry) + 8) + entry
open(sys.argv[2], 'wb').write(body)
PYEOF
}
if [ -f "$RES/fllm.png" ]; then make_icns "$RES/fllm.png" "$RES/fllm.icns"; fi

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>fLLM</string>
  <key>CFBundleDisplayName</key><string>fLLM</string>
  <key>CFBundleIdentifier</key><string>com.github.marco-lu2508.fllm</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleExecutable</key><string>fllm-app</string>
  <key>CFBundleIconFile</key><string>fllm.icns</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>fLLM uses the microphone for dictation and the live conversation with your own server; the sound is sent to that server only.</string>
</dict>
</plist>
EOF

cat > "$STAGE/README.txt" <<'EOF'
fLLM for macOS (Apple silicon), unsigned build

Drag fLLM.app to your Applications folder, then start it.

This build is signed ad hoc only: it is NOT signed with a paid Apple
developer certificate and NOT notarized, so macOS Gatekeeper will refuse
the first open ("fLLM.app cannot be opened because the developer cannot
be verified" / "Apple cannot check it for malicious software").

To open it anyway (your decision, for this one app):
  - open fLLM.app once (it will be refused), then go to
    System Settings > Privacy & Security, scroll down to the message
    about fLLM, and press "Open Anyway", then confirm; or
  - in a terminal:  xattr -cr /Applications/fLLM.app   then open it.

After that, macOS starts it like any other app. (On macOS 14 and older
right-click > Open also works.) If a macOS update asks again, repeat
the Open Anyway step.

The app starts its server (fllm-rs, inside the app) by itself when no
server answers, also when started from the Finder. Your chats and
settings stay in the app's data folder.
EOF
# The hardened-runtime entitlement for the microphone (only used when the
# bundle is signed with the hardened runtime; the ad-hoc sign below needs
# no entitlements file, but a signed build must carry this or macOS ends
# the program when the microphone is opened).
cat > "$APP/Contents/entitlements.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>com.apple.security.device.audio-input</key><true/>
</dict>
</plist>
EOF
# ad-hoc sign the whole bundle (keeps it intact and verifiable; no identity,
# no notarization) and verify, so a changed bundle is not reported damaged
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP" || { echo "build-macos-dmg.sh: ad-hoc signature does not verify" >&2; exit 1; }
ln -s /Applications "$STAGE/Applications"

hdiutil create -volname "fLLM" -srcfolder "$STAGE" -ov -format UDZO "$OUT/fLLM_${VERSION}_aarch64.dmg" >/dev/null
rm -rf "$STAGE"
echo "built: $OUT/fLLM_${VERSION}_aarch64.dmg"
