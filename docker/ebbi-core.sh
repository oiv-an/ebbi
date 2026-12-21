#!/bin/sh
# Runs the core as user ebbi, also for `docker exec <container> ebbi-core ...` (root by default),
# so files in /data never end up owned by root.
bin=/usr/local/lib/ebbi/ebbi-core
if [ "$(id -u)" = 0 ]; then
  exec setpriv --reuid=ebbi --regid=ebbi --init-groups env HOME=/home/ebbi USER=ebbi "$bin" "$@"
fi
exec "$bin" "$@"
