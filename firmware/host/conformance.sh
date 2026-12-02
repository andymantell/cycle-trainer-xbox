#!/usr/bin/env bash
# Runs the firmware's link server (bridge_sim) on free ports and puts
# tools/fakegame.py --check, a discovery probe and a menu exchange against it.
#   firmware/host/conformance.sh build/firmware-host/bridge_sim
set -euo pipefail
sim=${1:?path to bridge_sim}
root=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'kill $pid 2>/dev/null || true; rm -rf "$tmp"' EXIT

# The async trainer (replies a step later, as Bluetooth's would), then the synchronous one.
for mode in "" --sync; do
  rm -f "$tmp/ports"
  "$sim" --port 0 --udp-port 0 --port-file "$tmp/ports" --quiet $mode < /dev/null > "$tmp/log" 2>&1 &
  pid=$!
  for _ in $(seq 50); do [ -s "$tmp/ports" ] && break; sleep 0.1; done
  read -r tcp udp < "$tmp/ports"
  echo "-- bridge_sim ${mode:-(async)} on $tcp, probes on $udp"
  timeout 120 python3 "$root/tools/fakegame.py" 127.0.0.1 --port "$tcp" --check
  python3 - "$root/tools" "$tcp" "$udp" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import fakegame
found = fakegame.discover(2.0, int(sys.argv[3]), "127.0.0.1")
ok = found is not None and found[1] == int(sys.argv[2])
print(("ok    " if ok else "FAIL  ") + "a probe finds the bridge and its TCP port" + ("" if ok else f": {found}"))
sys.exit(0 if ok else 1)
PY
  kill $pid
  wait $pid 2>/dev/null || true
done

echo "-- menus"
python3 "$root/firmware/host/menu_check.py" "$sim"
