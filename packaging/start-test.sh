#!/bin/bash
# The clean-container start test of the Linux installers (native-bundle.yml step
# "Linux installers (AppImage and deb)"): run inside a fresh debian:13-slim or
# ubuntu:24.04 container with the built installers mounted at /pkg (ro) and the
# extracted AppImage tree at /app (ro). DEB_VERSION is the Debian version of the
# deb file name (the release version with '-' written '~').
# This file lives its own life instead of a bash -c '...' argument of the
# workflow, so a quote in a message cannot end the script early (that syntax
# error shipped once). scripts/check-shell.py runs bash -n over it.
set -euo pipefail
apt-get update -qq
# NOTE: libasound is deliberately NOT installed here: the AppImage bundles
# libasound.so.2 and the deb Depends on libasound2t64, so this clean container
# proves the app still starts on a machine without ALSA from the system.
apt-get install -y -qq curl xvfb procps libvulkan1 mesa-vulkan-drivers >/dev/null
# the checks below are worthless without their tools (a missing
# pgrep reads as "ended"): fail here, naming what is missing
for tool in pgrep curl Xvfb; do
  command -v "$tool" >/dev/null 2>&1 || { echo "FAULT: $tool is missing in this container -- the start test cannot check an engine's end without it"; exit 1; }
done
export DISPLAY=:98
Xvfb :98 -screen 0 1280x800x24 -ac >/tmp/xvfb.log 2>&1 &
xvfb_pid=$!
sleep 2
wait_engine() { # $1 = the app pid; echoes 1 when the engine answers
  for i in $(seq 1 20); do
    if curl -fs http://127.0.0.1:8080/health >/dev/null 2>&1; then echo 1; return 0; fi
    kill -0 "$1" 2>/dev/null || { echo 0; return 0; }
    sleep 1
  done
  echo 0
}
# End ONLY the app process (found by exact name, never the harness
# own group): the engine must follow by itself, through the stdin
# pipe the app holds open for it (FLLM_EXIT_ON_STDIN_EOF). Run
# twice per format: TERM (a clean end) and KILL (a crash; the
# pipe still closes). An engine that survives either is a fault
# of the app, and the step fails here naming it.
check_engine_follows() { # $1 = signal (TERM|KILL), $2 = the binary to start
  echo "engine-follows check ($1): starting $2"
  setsid timeout 60 "$2" >/tmp/follows-run.log 2>&1 & wrap_pid=$!
  # an AppImage may need longer to unpack: wait for the process up to a limit
  app_pid=""
  for i in $(seq 1 30); do app_pid=$(pgrep -x fllm-app | head -n 1 || true); [ -n "$app_pid" ] && break; sleep 1; done
  [ -n "$app_pid" ] || { echo "FAULT: no fllm-app process within 30 s after starting $2"; cat /tmp/follows-run.log; exit 1; }
  answered=0
  for i in $(seq 1 20); do curl -fs http://127.0.0.1:8080/health >/dev/null 2>&1 && { answered=1; break; }; kill -0 "$app_pid" 2>/dev/null || break; sleep 1; done
  [ "$answered" = 1 ] || { echo "FAULT: engine never answered for $2 ($1 check)"; cat /tmp/follows-run.log; exit 1; }
  kill -"$1" "$app_pid" 2>/dev/null || true
  gone=0
  for i in $(seq 1 15); do
    if ! curl -fs http://127.0.0.1:8080/health >/dev/null 2>&1 && ! pgrep -x fllm-rs >/dev/null 2>&1; then gone=1; break; fi
    sleep 1
  done
  if [ "$gone" != 1 ]; then
    echo "FAULT: the engine survived the app killed with $1 (started: $2):"
    ps aux 2>/dev/null | grep -E "fllm-app|fllm-rs" | grep -v grep || true
    exit 1
  fi
  echo "engine-follows check ($1) OK for $2"
  kill -TERM -"$wrap_pid" 2>/dev/null || true
}
stop_app_and_engine() { # cleanup between the two formats: the whole group may go now
  kill -TERM -"$1" 2>/dev/null || kill "$1" 2>/dev/null || true
  for i in $(seq 1 15); do
    app_gone=0; kill -0 "$1" 2>/dev/null || app_gone=1
    eng_gone=0; pgrep -x fllm-rs >/dev/null 2>&1 || eng_gone=1
    if [ "$app_gone" = 1 ] && [ "$eng_gone" = 1 ]; then return 0; fi
    sleep 1
  done
  echo "FAULT: app $1 and/or its engine did not end during cleanup:"
  ps aux 2>/dev/null | grep -E "fllm-app|fllm-rs" | grep -v grep || true
  return 1
}
echo "== AppImage (extracted tree; bundled small libraries must carry it past startup)"
APPIMAGE=/app/fLLM.AppImage setsid timeout 60 /app/AppRun >/tmp/appimage-run.log 2>&1 & app_pid=$!
started=$(wait_engine "$app_pid")
if [ "$started" != 1 ]; then echo "AppImage engine never answered:"; cat /tmp/appimage-run.log; exit 1; fi
echo "AppImage app up, engine answers"
stop_app_and_engine "$app_pid" || exit 1
check_engine_follows TERM /app/AppRun
check_engine_follows KILL /app/AppRun
curl -fs http://127.0.0.1:8080/health >/dev/null 2>&1 && { echo "port 8080 still answers after the AppImage app ended (its engine survived)"; exit 1; } || true
echo "== deb (its Depends must carry startup in a clean system)"
apt-get install -y "./pkg/fllm_${DEB_VERSION}_amd64.deb"
test -x /opt/fllm/fllm-app || { echo "the deb did not install /opt/fllm/fllm-app"; exit 1; }
grep -q "^Exec=/opt/fllm/fllm-app" /usr/share/applications/fllm.desktop || { echo "the installed menu entry starts nothing"; cat /usr/share/applications/fllm.desktop; exit 1; }
/opt/fllm/fllm-rs --help >/dev/null
setsid timeout 60 /opt/fllm/fllm-app >/tmp/deb-run.log 2>&1 & app_pid=$!
started=$(wait_engine "$app_pid")
if [ "$started" != 1 ]; then echo "deb engine never answered:"; cat /tmp/deb-run.log; exit 1; fi
echo "deb app up, engine answers"
stop_app_and_engine "$app_pid" || exit 1
check_engine_follows TERM /opt/fllm/fllm-app
check_engine_follows KILL /opt/fllm/fllm-app
kill "$xvfb_pid" 2>/dev/null || true
echo "clean $IMAGE start OK"
