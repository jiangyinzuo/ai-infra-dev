#!/usr/bin/env bash
set -euo pipefail

observability_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
runtime_dir="${HOME}/ai-infra-dev-runtime-data/observability"
prometheus_data="${runtime_dir}/prometheus-data"
grafana_data="${runtime_dir}/grafana-data"
prometheus_image="m.daocloud.io/docker.io/prom/prometheus:v3.5.0"
grafana_image="m.daocloud.io/docker.io/grafana/grafana:11.5.2"
owner_key="ai-infra-dev.monitoring"

mkdir -p "$prometheus_data" "$grafana_data"

sudo -n chown -R 65534:65534 "$prometheus_data"
sudo -n chown -R 472:0 "$grafana_data"

docker pull "$prometheus_image"
docker pull "$grafana_image"

replace_container() {
  local name="$1"
  shift

  if docker inspect "$name" >/dev/null 2>&1; then
    local owner
    owner="$(docker inspect --format "{{ index .Config.Labels \"$owner_key\" }}" "$name")"
    if [[ "$owner" != managed && "$owner" != hidevlab ]]; then
      echo "container $name exists but is not managed by ai-infra-dev" >&2
      exit 1
    fi
    docker stop "$name" >/dev/null
    docker rm "$name" >/dev/null
  fi
  docker run -d --name "$name" --label "$owner_key=managed" --restart unless-stopped "$@"
}

replace_container ai-infra-dev-prometheus \
  --network host \
  -v "$observability_dir/prometheus.yml:/etc/prometheus/prometheus.yml:ro" \
  -v "$observability_dir/targets:/etc/prometheus/targets:ro" \
  -v "$runtime_dir:/etc/prometheus/runtime-targets:ro" \
  -v "$prometheus_data:/prometheus" \
  "$prometheus_image" \
  --config.file=/etc/prometheus/prometheus.yml \
  --storage.tsdb.path=/prometheus \
  --web.listen-address=127.0.0.1:19090

replace_container ai-infra-dev-grafana \
  --network host \
  -e GF_SERVER_HTTP_ADDR=127.0.0.1 \
  -e GF_SERVER_HTTP_PORT=13000 \
  -e PROMETHEUS_URL=http://127.0.0.1:19090 \
  -v "$grafana_data:/var/lib/grafana" \
  -v "$observability_dir/grafana/provisioning/datasources/prometheus.yaml:/etc/grafana/provisioning/datasources/prometheus.yaml:ro" \
  -v "$observability_dir/grafana/provisioning/dashboards/pd.yaml:/etc/grafana/provisioning/dashboards/pd.yaml:ro" \
  -v "$observability_dir/grafana/dashboards:/var/lib/grafana/dashboards:ro" \
  "$grafana_image"

docker ps --filter name=ai-infra-dev-
