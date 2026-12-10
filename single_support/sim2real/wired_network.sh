#!/usr/bin/env bash

# Validate the interface used for Unitree DDS before any DDS channel is opened.
# The second argument exists so this function can be tested without touching the
# host's /sys tree; the deployment launcher always passes /sys/class/net.
ddc_validate_wired_interface() {
  local nic="${1:?missing network interface}"
  local sys_net="${2:-/sys/class/net}"
  local nic_root="$sys_net/$nic"

  [[ "$nic" =~ ^[A-Za-z0-9_.:-]+$ && "$nic" != "lo" && -d "$nic_root" ]] || {
    printf 'DDC wired deployment requires an existing Ethernet interface, not %s\n' "$nic" >&2
    return 2
  }
  [[ ! -d "$nic_root/wireless" ]] || {
    printf 'DDC wired deployment rejects wireless interface %s\n' "$nic" >&2
    return 2
  }

  local resolved
  resolved="$(readlink -f "$nic_root")"
  [[ "$resolved" != */virtual/* ]] || {
    printf 'DDC wired deployment rejects virtual interface %s\n' "$nic" >&2
    return 2
  }
  [[ "$(<"$nic_root/operstate")" == "up" ]] || {
    printf 'Ethernet interface %s is not up\n' "$nic" >&2
    return 2
  }
  if [[ -f "$nic_root/carrier" && "$(<"$nic_root/carrier")" != "1" ]]; then
    printf 'Ethernet cable has no carrier on %s\n' "$nic" >&2
    return 2
  fi

  local ipv4
  ipv4="$(ip -o -4 addr show dev "$nic" scope global 2>/dev/null || true)"
  grep -Eq ' inet 192\.168\.123\.[0-9]+/[0-9]+' <<<"$ipv4" || {
    printf 'Ethernet interface %s must have a 192.168.123.x/24 address for G1; current: %s\n' \
      "$nic" "${ipv4:-none}" >&2
    return 2
  }
}
