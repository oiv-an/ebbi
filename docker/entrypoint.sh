#!/usr/bin/env bash
# Ebbi container supervisor, run as root under tini.
# Starts the bundled BrowserOS neo (unless EBBI_BROWSER=off), then the core.
# The browser drops to user neo, the core to user ebbi. If either exits, the
# other is stopped and the container exits, so Docker's restart policy takes over.
set -uo pipefail

pids=()
stop() { [ "${#pids[@]}" -gt 0 ] && kill -TERM "${pids[@]}" 2>/dev/null; }
trap stop TERM INT

case "${EBBI_BROWSER:-on}" in
  [Oo][Ff][Ff]) ;;
  *)
    # The browser gets none of the agent's secrets.
    drop=()
    for name in $(compgen -e); do
      case "$name" in
        EBBI_* | EXA_* | PARALLEL_* | OPENAI_* | GROQ_*) drop+=(-u "$name") ;;
      esac
    done
    # After a restart of the same container /tmp still holds the lock of the old X server, and Xvnc would refuse to start.
    rm -f /tmp/neo-configured /tmp/.X1-lock /tmp/.X11-unix/X1
    # Only the supervisor's own `[neo]` lines reach the container log; Chromium is too chatty.
    env "${drop[@]}" /usr/local/bin/neo-entrypoint > >(grep --line-buffered '^\[neo\]') 2>&1 &
    pids+=($!)
    # Wait for the browser (up to 60 s) so its tools are there from the first message.
    for _ in $(seq 1 120); do
      [ -e /tmp/neo-configured ] && break
      kill -0 "${pids[0]}" 2>/dev/null || break
      sleep 0.5
    done
    ;;
esac

/usr/local/bin/ebbi-core &
pids+=($!)

wait -n
code=$?
stop
wait
exit "$code"
