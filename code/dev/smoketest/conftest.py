"""Shared offline test helpers for code/dev smoketests."""

from __future__ import annotations

from pathlib import Path
import sys

DEV = Path(__file__).resolve().parents[1]
REPO = DEV.parents[1]
for _path in (REPO, DEV):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def load_manifest_offline(
    manifest: Path,
    monkeypatch,
    *,
    tag: str = "nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261210-r283",
    worktree: str | None = "test-worktree",
) -> dict:
    """Load a checked-in deployment .pkl without touching OBS or SSH."""
    monkeypatch.syspath_prepend(str(DEV))
    monkeypatch.syspath_prepend(str(REPO))
    from experiment import deployment, image_selection
    from ai_infra_dev.common.container import container_name

    def stub_resolve(config, _path, **_kwargs):
        from experiment.topology import backend_roles

        roles = backend_roles(config)
        default_tag = config.pop("image_tag", None)
        for role in roles:
            node = config[role]
            resolved_tag = node.pop("image_tag", None) or default_tag or tag
            url = image_selection._image_url_for_node(node)
            node.pop("image_url", None)
            node["image"] = f"{url}:{resolved_tag}"
            node["container"] = container_name(
                node["image"], bindfs=True, home=node.get("bindfs_home")
            )
        config["image_selection"] = {
            "mode": "explicit" if default_tag else "auto",
            "tag": tag,
            "reason": "smoketest offline fixture",
            "source_commit": "0" * 40,
        }

    monkeypatch.setattr(deployment, "resolve_deployment_images", stub_resolve)
    return deployment.load_deployment(manifest, worktree=worktree)
