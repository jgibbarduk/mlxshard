#!/bin/bash
# Watch for the Thunderbolt peer and bring the link up, then prove it works.
#
# Why this exists: "Thunderbolt Bridge" services here are per-port (EXO
# Thunderbolt 1/2/3 on en2/en3/en4) and are DHCP, so an interface only gets an
# address once CARRIER appears - i.e. once a cable actually connects two live
# TB controllers.  `system_profiler` can still show a device on a bus while the
# net interface stays `inactive`; carrier is the truth.
#
# Run:  scripts/tb-up.sh          (watch forever, configure on appearance)
#       scripts/tb-up.sh --once   (check current state and exit)
set -uo pipefail

PEER_USER="${PEER_USER:-$(id -un)}"
PEER_MODEL="${PEER_MODEL:-Mac16,10}"
MY_IP="${MY_IP:-169.254.10.1}"
PEER_IP="${PEER_IP:-169.254.10.2}"
PREFIX="${PREFIX:-24}"

tb_ifaces() {
  # The TB ethernet devices, in port order.
  echo "en2 en3 en4"
}

carrier_iface() {
  for i in $(tb_ifaces); do
    if [ "$(/sbin/ifconfig "$i" 2>/dev/null | grep -c 'status: active')" -gt 0 ]; then
      echo "$i"; return 0
    fi
  done
  return 1
}

show_state() {
  echo '== Thunderbolt buses'
  /usr/sbin/system_profiler SPThunderboltDataType 2>/dev/null \
    | grep -E 'Bus |Device Name|Status|Speed|Receptacle' | sed 's/^ */  /'
  echo '== carrier'
  for i in $(tb_ifaces); do
    printf '  %-4s ' "$i"
    /sbin/ifconfig "$i" 2>/dev/null | grep -oE 'status: [a-z]+' || echo '(absent)'
  done
}

configure() {
  local iface="$1"
  echo "== carrier on $iface — assigning $MY_IP/$PREFIX"
  /usr/sbin/networksetup -setmanual "EXO Thunderbolt ${iface#en}" "$MY_IP" 255.255.255.0 2>/dev/null \
    || echo '   (networksetup setmanual failed; trying ifconfig)'
  /sbin/ifconfig "$iface" inet "$MY_IP" netmask 255.255.255.0 up 2>/dev/null
  /sbin/ifconfig "$iface" | grep 'inet ' || echo '   no address yet'

  echo "== waiting for the peer at $PEER_IP"
  for _ in $(seq 1 30); do
    if /usr/bin/ssh -o BatchMode=yes -o ConnectTimeout=2 "$PEER_USER@$PEER_IP" true 2>/dev/null; then
      echo "   peer reachable over Thunderbolt"
      /usr/bin/ssh -o BatchMode=yes "$PEER_USER@$PEER_IP" '/usr/sbin/sysctl -n hw.model' 2>/dev/null
      return 0
    fi
    sleep 1
  done
  echo "   peer NOT reachable — set $PEER_IP/$PREFIX on its TB interface too" >&2
  echo "   (on the peer: sudo ifconfig <its-tb-iface> inet $PEER_IP netmask 255.255.255.0 up)" >&2
  return 1
}

if [ "${1:-}" = "--once" ]; then
  show_state
  if iface="$(carrier_iface)"; then configure "$iface"; else
    echo
    echo 'NO CARRIER on any Thunderbolt ethernet interface.'
    echo "The cable is not connecting this Mac to $PEER_MODEL."
    exit 1
  fi
  exit $?
fi

echo "watching for Thunderbolt carrier on: $(tb_ifaces)"
while true; do
  if iface="$(carrier_iface)"; then
    echo "== carrier appeared on $iface"
    if configure "$iface"; then
      echo '== Thunderbolt link is UP'
      exit 0
    fi
  fi
  sleep 2
done
