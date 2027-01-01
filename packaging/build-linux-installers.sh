#!/bin/sh
# Builds the two Linux installers of the desktop app from a bundle folder
# (fllm-app, fllm-rs, variant.txt, LICENSE, NOTICE, THIRD_PARTY.md, licenses/):
#
#   fLLM_<version>_x86_64.AppImage   the standard bundle as an AppImage (one file, no install)
#   fllm_<version>_amd64.deb         the same bundle as a Debian package (/opt/fllm, menu entry, icon)
#
# Usage: packaging/build-linux-installers.sh BUNDLE_DIR VERSION OUT_DIR
# The AppImage needs appimagetool (https://appimagetool.org): the script
# downloads the pinned x86_64 build into OUT_DIR when it is not on the PATH
# ($APPIMAGETOOL overrides, and then its SHA-256 must still match the pin
# below; APPIMAGETOOL_SHA256=off is the explicit escape for a local build).
# APPIMAGE_EXTRACT_AND_RUN=1 is set for the test
# extraction, so the build also works on a machine without FUSE; the file
# itself says (in its desktop entry and the README of the package) that it
# needs FUSE or the extraction flag. Nothing here needs root: the deb is
# built with dpkg-deb --build from a staging tree.
#
# Runtime libraries the app opens at RUN TIME (dlopen, so ldd does not show
# them; from xkbcommon-dl 0.4.2, x11-dl 2.21.0, wayland-client/sys and wgpu):
#   libxkbcommon.so.0, libxkbcommon-x11.so.0   (the CI panic that started this)
#   libX11.so.6, libXext.so.6, libXcursor.so.1, libXfixes.so.3, libXi.so.6,
#   libXrandr.so.2, libXinerama.so.1, libXrender.so.1 (x11-dl)
#   libwayland-client.so.0, libwayland-cursor.so.0, libwayland-egl.so.1
#   libasound.so.2 (cpal of the desktop app's voice features; also in the
#   deb's Depends as libasound2t64, and bundled here because a desktop
#   without ALSA must still start the app)
# The deb names the Debian package of every one in Depends. The AppImage
# carries the small ones a desktop may lack (the xkb pair, libXcursor, libXi,
# the xcb xkb and cursor pieces) in usr/lib, found through AppRun's
# LD_LIBRARY_PATH, which the app restores to the user's own value as its
# first step so no child inherits it; the graphics driver libraries
# (libGL, libEGL, libvulkan and their drivers) are deliberately NOT bundled:
# they must come from the system of the machine that runs the card.
set -eu

BUNDLE=${1:?usage: build-linux-installers.sh BUNDLE_DIR VERSION OUT_DIR}
VERSION=${2:?usage: build-linux-installers.sh BUNDLE_DIR VERSION OUT_DIR}
OUT=${3:?usage: build-linux-installers.sh BUNDLE_DIR VERSION OUT_DIR}
HERE=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
ICON="$HERE/../desktop/native/installer/fllm.png"
DESKTOP="$HERE/fllm.desktop"

test -x "$BUNDLE/fllm-app" || { echo "build-linux-installers.sh: $BUNDLE/fllm-app is missing" >&2; exit 1; }
test -x "$BUNDLE/fllm-rs" || { echo "build-linux-installers.sh: $BUNDLE/fllm-rs is missing" >&2; exit 1; }
mkdir -p "$OUT"

# --- the AppImage ---------------------------------------------------------
APPDIR="$OUT/.AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/lib" "$APPDIR/usr/share/icons/hicolor/256x256/apps" "$APPDIR/usr/share/applications"
# the small runtime libraries (see the header): copied from the build machine.
# A missing one fails the build, naming every missing library: an AppImage
# built without one starts only on machines that happen to carry it, and the
# clean-container start test would be the first to say so -- too late.
# (Their own NEEDED entries are libc6, libX11, libXext, libxcb, libXau,
# libXdmcp and libffi -- part of what a bare desktop has, and in the deb's
# Depends below; the graphics drivers stay unbundled on purpose.)
missing=""
for lib in libxkbcommon.so.0 libxkbcommon-x11.so.0 libXcursor.so.1 libXfixes.so.3 libXi.so.6 libXrandr.so.2 libXinerama.so.1 libXrender.so.1 libxcb-xkb.so.1 libxcb-cursor.so.0 libwayland-cursor.so.0 libwayland-egl.so.1 libasound.so.2; do
  found=""
  for d in /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu /usr/lib /lib ${EXTRA_LIB_DIRS:-}; do
    if [ -e "$d/$lib" ]; then found="$d/$lib"; break; fi
  done
  if [ -n "$found" ]; then cp -L "$found" "$APPDIR/usr/lib/$lib"; else missing="$missing $lib"; fi
done
if [ -n "$missing" ]; then
  echo "build-linux-installers.sh: ERROR these runtime libraries are missing on this machine:$missing" >&2
  echo "build-linux-installers.sh: install the packages that provide them (see Depends in the deb this script writes), then build again; refusing to write an AppImage that cannot start" >&2
  exit 1
fi
for f in fllm-app fllm-rs variant.txt README.txt LICENSE NOTICE THIRD_PARTY.md; do
  if [ -e "$BUNDLE/$f" ]; then cp "$BUNDLE/$f" "$APPDIR/usr/bin/$f"; fi
done
if [ -d "$BUNDLE/licenses" ]; then cp -r "$BUNDLE/licenses" "$APPDIR/usr/bin/licenses"; fi
chmod +x "$APPDIR/usr/bin/fllm-app" "$APPDIR/usr/bin/fllm-rs"
cp "$ICON" "$APPDIR/usr/share/icons/hicolor/256x256/apps/fllm.png"
cp "$ICON" "$APPDIR/fllm.png"
cp "$DESKTOP" "$APPDIR/usr/share/applications/fllm.desktop"
cp "$DESKTOP" "$APPDIR/fllm.desktop"
cat > "$APPDIR/AppRun" <<'EOS'
#!/bin/sh
# no cd: a path the user gave on the command line must stay valid
# the bundled small libraries must be found by the app binary itself at
# load time; the user's own LD_LIBRARY_PATH is kept in FLLM_APPIMAGE_LIB
# and the app restores it as its very first step, before any thread or
# child, so the engine, the probe programs, the file dialog and a browser
# never see our bundled libraries (lib.rs: restore_library_path)
HERE=$(dirname "$0")
exec env LD_LIBRARY_PATH="$HERE/usr/lib" FLLM_APPIMAGE_LIB="${LD_LIBRARY_PATH:-}" "$HERE/usr/bin/fllm-app" "$@"
EOS
chmod +x "$APPDIR/AppRun"

TOOL=${APPIMAGETOOL:-}
# pinned tool + checksum (continuous tag snapshot of 2026-12-27, verified by sha256sum below)
APPIMAGETOOL_URL=${APPIMAGETOOL_URL:-"https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"}
APPIMAGETOOL_SHA256=${APPIMAGETOOL_SHA256:-e8c1169c4af66c3184d7ee110713d4be04befe671fa358e2c1591ee840553b03}
check_tool() {
  [ "$APPIMAGETOOL_SHA256" = off ] && return 0
  if command -v sha256sum >/dev/null 2>&1; then got=$(sha256sum "$1" | cut -d' ' -f1);
  elif command -v shasum >/dev/null 2>&1; then got=$(shasum -a 256 "$1" | cut -d' ' -f1);
  else echo "build-linux-installers.sh: need sha256sum or shasum to check appimagetool" >&2; return 1; fi
  [ "$got" = "$APPIMAGETOOL_SHA256" ] || { echo "build-linux-installers.sh: appimagetool checksum mismatch ($got)" >&2; return 1; }
}
if [ -z "$TOOL" ] && command -v appimagetool >/dev/null 2>&1; then TOOL=appimagetool; fi
if [ -z "$TOOL" ]; then
  TOOL="$OUT/appimagetool-x86_64.AppImage"
  if [ ! -x "$TOOL" ]; then
    if command -v curl >/dev/null 2>&1; then curl -fsSL -o "$TOOL" "$APPIMAGETOOL_URL";
    elif command -v wget >/dev/null 2>&1; then wget -q -O "$TOOL" "$APPIMAGETOOL_URL";
    else echo "build-linux-installers.sh: need curl or wget for appimagetool (or set APPIMAGETOOL)" >&2; exit 1; fi
  fi
  chmod +x "$TOOL"
fi
# a local appimagetool binary (not an AppImage file) cannot be hashed against the pin; a file can
case "$TOOL" in
  *appimagetool*) check_tool "$TOOL" || exit 1 ;;
esac
export APPIMAGE_EXTRACT_AND_RUN=1
"$TOOL" "$APPDIR" "$OUT/fLLM_${VERSION}_x86_64.AppImage" >/dev/null
chmod +x "$OUT/fLLM_${VERSION}_x86_64.AppImage"
rm -rf "$APPDIR"
echo "built: $OUT/fLLM_${VERSION}_x86_64.AppImage"

# --- the .deb -------------------------------------------------------------
PKG="$OUT/.debroot"
rm -rf "$PKG"
mkdir -p "$PKG/DEBIAN" "$PKG/opt/fllm" "$PKG/usr/share/applications" "$PKG/usr/share/icons/hicolor/256x256/apps" "$PKG/usr/share/doc/fllm"
for f in fllm-app fllm-rs variant.txt README.txt; do
  if [ -e "$BUNDLE/$f" ]; then cp "$BUNDLE/$f" "$PKG/opt/fllm/$f"; fi
done
if [ -d "$BUNDLE/licenses" ]; then cp -r "$BUNDLE/licenses" "$PKG/opt/fllm/licenses"; fi
chmod +x "$PKG/opt/fllm/fllm-app" "$PKG/opt/fllm/fllm-rs"
cp "$DESKTOP" "$PKG/usr/share/applications/fllm.desktop"
cp "$ICON" "$PKG/usr/share/icons/hicolor/256x256/apps/fllm.png"
for f in LICENSE NOTICE THIRD_PARTY.md; do
  if [ -e "$BUNDLE/$f" ]; then cp "$BUNDLE/$f" "$PKG/usr/share/doc/fllm/$f"; fi
done
DEB_VERSION=$(printf '%s' "$VERSION" | tr '-' '~')
cat > "$PKG/DEBIAN/control" <<EOF
Package: fllm
Version: $DEB_VERSION
Section: utils
Priority: optional
Architecture: amd64
Depends: libc6 (>= 2.39), libasound2t64, libvulkan1, libx11-6, libxext6, libxcursor1, libxfixes3, libxi6, libxrandr2, libxinerama1, libxrender1, libxkbcommon0, libxkbcommon-x11-0, libxcb-xkb1, libwayland-client0, libwayland-cursor0, libwayland-egl1, libegl1, libgl1, libgbm1, desktop-file-utils
Maintainer: Marco Lutz <marco.lutz09@gmail.com>
Description: fLLM desktop app (native, no web view)
 The desktop app with its server: start fllm-app; when no server answers it
 starts the engine (fllm-rs, in /opt/fllm) by itself. The standard engine
 (CPU and Vulkan) is in the package; on the first start the app downloads
 the engine that fits your graphics card.
Homepage: https://github.com/Marco-Lu2508/fLLM
EOF
cat > "$PKG/DEBIAN/postinst" <<'EOS'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then update-desktop-database -q /usr/share/applications || true; fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true; fi
exit 0
EOS
cat > "$PKG/DEBIAN/postrm" <<'EOS'
#!/bin/sh
set -e
# nothing here: dpkg removes the package's own files; user data is never touched
exit 0
EOS
chmod 755 "$PKG/DEBIAN/postinst" "$PKG/DEBIAN/postrm"
dpkg-deb --root-owner-group --build "$PKG" "$OUT/fllm_${DEB_VERSION}_amd64.deb" >/dev/null
rm -rf "$PKG"
echo "built: $OUT/fllm_${DEB_VERSION}_amd64.deb"
