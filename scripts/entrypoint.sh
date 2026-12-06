#!/bin/sh
set -e
if [ "$#" -eq 0 ]; then
  echo "== [1/2] invariant & edge-case test suite =="
  python -m pytest
  echo "== [2/2] end-to-end: train -> generate held-out data -> audit -> benchmark -> stress =="
  exec python -m voiceguard run
fi
exec python -m voiceguard "$@"
