#!/usr/bin/env bash
set -euo pipefail

listen_address="${1:?usage: start-node-exporter.sh HOST_OR_IP:PORT}"
image="quay.io/prometheus/node-exporter:v1.9.1"
name="ai-infra-dev-node-exporter"
owner_key="ai-infra-dev.monitoring"

docker pull "$image"

if docker inspect "$name" >/dev/null 2>&1; then
  owner="$(docker inspect --format "{{ index .Config.Labels \"$owner_key\" }}" "$name")"
  if [[ "$owner" != managed && "$owner" != hidevlab ]]; then
    echo "container $name exists but is not managed by ai-infra-dev" >&2
    exit 1
  fi
  args="$(docker inspect --format '{{join .Config.Cmd " "}}' "$name")"
  if [[ "$args" == *"--web.listen-address=$listen_address"* ]]; then
    if [[ "$(docker inspect --format '{{.State.Running}}' "$name")" != true ]]; then
      docker start "$name"
    fi
    exit 0
  fi
  docker stop "$name" >/dev/null
  docker rm "$name" >/dev/null
fi

docker run -d \
  --name "$name" \
  --label "$owner_key=managed" \
  --restart unless-stopped \
  --network host \
  --pid host \
  -v /sys:/host/sys:ro \
  "$image" \
  --path.sysfs=/host/sys \
  --web.listen-address="$listen_address" \
  --collector.disable-defaults \
  --collector.netdev \
  --collector.netclass \
  --collector.infiniband

docker ps --filter "name=^/${name}$"
