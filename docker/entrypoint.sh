#!/usr/bin/env bash
# Ebbi container supervisor, run as root under tini.
# Runs the core all the time and the bundled BrowserOS neo (unless EBBI_BROWSER=off) only while it is used:
# it is closed after EBBI_BROWSER_IDLE minutes without use (default 60, 0 = never) and opened by the next use.
# The browser drops to user neo, the core to user ebbi. When the core exits, the container exits,
# so Docker's restart policy takes over.
#
# Contract with the core (`browser.rs`), files in /run/ebbi-browser:
#   used   its mtime is the last use; the core touches it BEFORE it looks at `ready`
#   ready  exists while the browser can be used; holds an id that is new after every start
set -uo pipefail

readonly CTL=/run/ebbi-browser
readonly CONFIGURED=/tmp/neo-configured

stopping=0
trap 'stopping=1' TERM INT

log() { printf '[browser] %s\n' "$*"; }

browser=on
case "${EBBI_BROWSER:-on}" in [Oo][Ff][Ff]) browser=off ;; esac

idle="${EBBI_BROWSER_IDLE:-60}"
if ! [[ "$idle" =~ ^[0-9]{1,6}$ ]]; then
  log "EBBI_BROWSER_IDLE must be a number of minutes, got '$idle'; using 60"
  idle=60
fi
idle=$((10#$idle))
# One browser call may take 5 minutes and is marked only at its start.
[ "$idle" -gt 0 ] && [ "$idle" -lt 10 ] && idle=10
idle=$((idle * 60))

neo=""    # pid of the running browser supervisor, empty = closed
closing=0 # 1 = closed by us, waiting for it to exit
since=0   # a use at or after this moment opens the closed browser

last_use() { stat -c %Y "$CTL/used" 2>/dev/null || echo 0; }

publish_ready() {
  date +%s%N > "$CTL/.ready" && mv "$CTL/.ready" "$CTL/ready"
}

open_browser() {
  # The browser gets none of the agent's secrets.
  local drop=() name
  for name in $(compgen -e); do
    case "$name" in
      EBBI_* | EXA_* | PARALLEL_* | OPENAI_* | GROQ_*) drop+=(-u "$name") ;;
    esac
  done
  # /tmp may still hold the lock of the previous X server, and Xvnc would refuse to start.
  rm -f "$CONFIGURED" /tmp/.X1-lock /tmp/.X11-unix/X1
  # Only the supervisor's own `[neo]` lines reach the container log; Chromium is too chatty.
  env "${drop[@]}" /usr/local/bin/neo-entrypoint > >(grep --line-buffered '^\[neo\]') 2>&1 &
  neo=$!
  closing=0
  log "opening"
}

# One step of the browser's life cycle; never blocks.
browser_step() {
  local now
  printf -v now '%(%s)T' -1
  if [ -z "$neo" ]; then
    if [ "$(last_use)" -ge "$since" ]; then open_browser; fi
  elif ! kill -0 "$neo" 2>/dev/null; then
    wait "$neo" 2>/dev/null
    rm -f "$CTL/ready"
    # Nothing else runs as neo: leftovers would hold the profile and the ports.
    pkill -KILL -u neo 2>/dev/null
    neo=""
    if [ "$closing" = 1 ]; then
      log "closed"
    else
      log "exited unexpectedly; the next use opens it again"
      since=$now
    fi
    closing=0
  elif [ "$closing" = 1 ]; then
    : # it saves cookies and exits by itself, 15 s at most
  elif [ ! -e "$CTL/ready" ]; then
    if [ -e "$CONFIGURED" ]; then
      publish_ready
      log "ready"
    fi
  elif [ "$idle" -gt 0 ] && [ $((now - $(last_use))) -ge "$idle" ]; then
    # `ready` goes first, then the last use is read again: a use that still saw `ready` is noticed here,
    # a later one waits for the next start.
    mv "$CTL/ready" "$CTL/.held"
    if [ $((now - $(last_use))) -lt "$idle" ]; then
      mv "$CTL/.held" "$CTL/ready"
      return
    fi
    rm -f "$CTL/.held"
    log "not used for $((idle / 60)) min, closing"
    since=$now
    closing=1
    kill -TERM "$neo" 2>/dev/null
  fi
}

# Without the directory the core knows that there is no browser to manage.
rm -rf "$CTL"
if [ "$browser" = on ]; then
  mkdir -p "$CTL" && chmod 755 "$CTL"
  install -o ebbi -g ebbi -m 644 /dev/null "$CTL/used"
  # Opened once at the start (up to 60 s), so that the core learns its tools.
  for _ in $(seq 1 120); do
    browser_step
    if [ -e "$CTL/ready" ] || [ -z "$neo" ] || [ "$stopping" = 1 ]; then break; fi
    sleep 0.5
  done
fi

core=""
if [ "$stopping" = 0 ]; then
  /usr/local/bin/ebbi-core &
  core=$!
fi

while [ "$stopping" = 0 ] && kill -0 "$core" 2>/dev/null; do
  [ "$browser" = on ] && browser_step
  # In the background, so that a signal is handled at once.
  sleep 1 &
  wait $! 2>/dev/null
done

for pid in $core $neo; do kill -TERM "$pid" 2>/dev/null; done
code=0
if [ -n "$core" ]; then
  wait "$core"
  code=$?
fi
[ -n "$neo" ] && wait "$neo" 2>/dev/null
exit "$code"
