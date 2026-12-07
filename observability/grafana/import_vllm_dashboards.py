#!/usr/bin/env python3
"""Import the upstream vLLM dashboards into the local Grafana instance."""

import argparse
import base64
import getpass
import json
from urllib.error import HTTPError
from urllib.parse import quote, urljoin
from urllib.request import ProxyHandler, Request, build_opener, urlopen

DATASOURCE_UID = "pd-prometheus"
DASHBOARD_FILES = ("performance_statistics.json", "query_statistics.json")


def download_dashboard(version, filename, datasource_name):
    base = f"https://raw.githubusercontent.com/vllm-project/vllm/{quote(version, safe='')}"
    url = f"{base}/examples/observability/dashboards/grafana/{filename}"
    print(f"Downloading JSON {url}", flush=True)
    with urlopen(url, timeout=30) as response:
        dashboard = json.load(response)

    variables = {var["name"]: var for var in dashboard.get("templating", {}).get("list", [])}
    datasource = variables.get("DS_PROMETHEUS")
    if not dashboard.get("uid") or not datasource or datasource.get("type") != "datasource":
        raise ValueError(f"{url} must declare a dashboard UID and a DS_PROMETHEUS datasource variable")
    datasource["current"] = {"text": datasource_name, "value": DATASOURCE_UID}
    if deployment := variables.get("Deployment_id"):
        deployment["current"] = {"text": ["All"], "value": ["$__all"]}
        deployment["datasource"] = {"type": "prometheus", "uid": "${DS_PROMETHEUS}"}
    dashboard.update(id=None, version=0)
    return dashboard


def import_dashboards(grafana_url, user, version):
    password = getpass.getpass(f"Grafana password for {user}: ")
    credentials = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
    opener = build_opener(ProxyHandler({}))
    grafana_url = grafana_url.rstrip("/")

    def api(path, payload=None):
        request = Request(grafana_url + path)
        request.add_unredirected_header("Authorization", f"Basic {credentials}")
        if payload is not None:
            request.data = json.dumps(payload).encode()
            request.add_header("Content-Type", "application/json")
            print(f"  {request.get_method()} {request.full_url}", flush=True)
        with opener.open(request, timeout=30) as response:
            return json.load(response)

    datasource = api(f"/api/datasources/uid/{DATASOURCE_UID}")
    if datasource["type"] != "prometheus":
        raise ValueError(f"Grafana datasource {DATASOURCE_UID} must be Prometheus")
    # Download both before updating either dashboard.
    dashboards = [download_dashboard(version, name, datasource["name"]) for name in DASHBOARD_FILES]
    for filename, dashboard in zip(DASHBOARD_FILES, dashboards, strict=True):
        payload = {"dashboard": dashboard, "overwrite": True}
        try:
            existing = api(f"/api/dashboards/uid/{quote(dashboard['uid'], safe='')}")
        except HTTPError as error:
            if error.code != 404:
                raise
            error.close()
        else:
            # Without folderUid, Grafana moves the dashboard to General.
            if folder := existing["meta"].get("folderUid"):
                payload["folderUid"] = folder
        print(
            f"Importing JSON {filename} (uid={dashboard['uid']}, datasource={DATASOURCE_UID}, "
            f"overwrite={json.dumps(payload['overwrite'])}, folder={payload.get('folderUid', 'General')})",
            flush=True,
        )
        result = api("/api/dashboards/db", payload)
        print(f"{dashboard['title']}: {urljoin(grafana_url + '/', result['url'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Existing dashboards with matching UIDs are overwritten.")
    parser.add_argument("--version", default="v0.34.0", help="vLLM release tag (default: %(default)s)")
    parser.add_argument("--grafana-url", default="http://127.0.0.1:3000", help="Grafana URL (default: %(default)s)")
    parser.add_argument("--user", default="admin", help="Grafana username (default: %(default)s)")
    args = parser.parse_args()
    try:
        import_dashboards(args.grafana_url, args.user, args.version)
    except HTTPError as error:
        with error:
            try:
                body = json.load(error)
            except ValueError:
                body = None
        message = body.get("message") if isinstance(body, dict) else None
        parser.exit(1, f"error: {error.url}: {error}{f' ({message})' if message else ''}\n")
    except (OSError, ValueError, EOFError) as error:
        parser.exit(1, f"error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\n")


if __name__ == "__main__":
    main()
