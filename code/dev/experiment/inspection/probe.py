"""Read-only stdlib probe sent to the host or container interpreter on stdin."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path


def _run(args: list[str], timeout: int = 8) -> tuple[int | None, str, str]:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None, "", "command failed or timed out"
    return result.returncode, result.stdout, result.stderr


def _host_facts(npu_probe: dict) -> dict:
    import platform
    import shlex
    import socket

    npu_errors = list(npu_probe.get("errors", []))
    if npu_probe.get("status") != "ok" and not npu_errors:
        npu_errors.append(f"NPU probe {npu_probe.get('status', 'failed')}")
    npu = {
        "generation": npu_probe.get("platform", "unknown"),
        "model": next(iter(npu_probe.get("models", [])), None),
        "driver": npu_probe.get("hdk_version"),
        "errors": npu_errors,
    }
    host = {
        "hostname": socket.gethostname(), "os": None,
        "architecture": platform.machine(), "kernel": platform.release(),
        "npu": npu, "errors": [],
    }
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("=")
            if separator and key == "PRETTY_NAME":
                fields = shlex.split(value, comments=True)
                host["os"] = fields[0] if fields else None
                break
    except (OSError, UnicodeError, ValueError):
        host["errors"].append("could not read operating system release")
    return host


def _docker_facts(container: str) -> dict:
    result = {"configured_image": None, "image_id": None, "repo_digests": [], "network": None, "errors": []}
    code, output, _ = _run(["docker", "inspect", container])
    if code != 0:
        result["errors"].append("docker container inspect failed")
        return result
    try:
        item = json.loads(output)[0]
    except (json.JSONDecodeError, IndexError, TypeError, KeyError):
        result["errors"].append("docker container inspect returned invalid data")
        return result
    image_id = item.get("Image")
    result.update(
        configured_image=(item.get("Config") or {}).get("Image"),
        image_id=image_id,
        network=(item.get("HostConfig") or {}).get("NetworkMode"),
    )
    if image_id:
        code, output, _ = _run(["docker", "image", "inspect", image_id])
        if code == 0:
            try:
                image = json.loads(output)[0]
                result["repo_digests"] = image.get("RepoDigests") or []
            except (json.JSONDecodeError, IndexError, TypeError, KeyError):
                result["errors"].append("docker image inspect returned invalid data")
        else:
            result["errors"].append("docker image inspect failed")
    else:
        result["errors"].append("container image ID unavailable")
    return result


def _git_revision(path: str | None) -> dict | None:
    if not path:
        return None
    prefix = ["git", "-c", f"safe.directory={path}", "-C", path]
    code, revision, _ = _run([*prefix, "rev-parse", "HEAD"])
    if code != 0:
        return {"path": path, "revision": None, "dirty": None, "safe_directory": True,
                "errors": ["Git revision unavailable"]}
    code, status, _ = _run([*prefix, "status", "--porcelain", "--untracked-files=no"])
    return {"path": path, "revision": revision.strip(), "dirty": bool(status) if code == 0 else None,
            "safe_directory": True, "errors": [] if code == 0 else ["Git status unavailable"]}


def _file_info(path: Path, include_text: bool = False) -> dict:
    try:
        with path.open("rb") as stream:
            if include_text:
                content = stream.read()
                size = len(content)
                digest = hashlib.sha256(content).hexdigest()
            else:
                size = os.fstat(stream.fileno()).st_size
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as error:
        return {"path": str(path), "error": str(error)}
    result = {"path": str(path), "size_bytes": size, "sha256": digest}
    if include_text:
        try:
            result["content"] = content.decode("utf-8")
        except UnicodeDecodeError:
            result["content"] = None
            result["error"] = "configuration is not UTF-8 text"
    return result


def _model_facts(root: str | None) -> dict:
    if not root:
        return {"path": None, "files": [], "missing_metadata": [], "index_shards": 0,
                "index_total_bytes": 0, "errors": ["model path unavailable"]}

    model_path = Path(root)
    names = (
        "config.json", "generation_config.json", "tokenizer_config.json", "quantize_config.json",
        "quantization_config.json", "quant_model_description.json", "tokenizer.json", "tokenizer.model",
        "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json",
    )
    files = []
    missing = []
    errors = []
    for name in names:
        path = model_path / name
        if path.is_file():
            files.append(_file_info(path))
        else:
            missing.append(name)
    for pattern in ("tokenizer*", "vocab*", "merges*"):
        for path in model_path.glob(pattern):
            if path.is_file() and not any(item["path"] == str(path) for item in files):
                files.append(_file_info(path))

    shard_count = 0
    total_bytes = 0
    for index in sorted(model_path.glob("*.index.json")):
        files.append(_file_info(index))
        try:
            index_data = json.loads(index.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            errors.append(f"could not parse model index {index.name}")
            continue
        weight_map = index_data.get("weight_map") or {}
        shards = set(weight_map.values())
        shard_count += len(shards)
        metadata_size = (index_data.get("metadata") or {}).get("total_size")
        if isinstance(metadata_size, int):
            total_bytes += metadata_size
        else:
            for shard in shards:
                try:
                    total_bytes += (model_path / shard).stat().st_size
                except OSError:
                    errors.append(f"model shard unavailable: {shard}")
    try:
        filesystem = subprocess.run(["stat", "-f", "-c", "%T", str(model_path)], capture_output=True,
                                    text=True, timeout=5, check=False)
        fs_type = filesystem.stdout.strip() if filesystem.returncode == 0 else None
        if fs_type is None:
            errors.append("model filesystem unavailable")
    except (OSError, subprocess.TimeoutExpired):
        fs_type = None
        errors.append("model filesystem probe failed")
    return {"path": str(model_path), "filesystem": fs_type, "files": files, "missing_metadata": missing,
            "index_shards": shard_count, "index_total_bytes": total_bytes, "errors": errors}


def _package_evidence() -> dict:
    from importlib import metadata
    from importlib.util import find_spec

    distributions = {
        "vllm": "vllm", "vllm-ascend": "vllm_ascend", "torch": "torch", "torch-npu": "torch_npu",
        "transformers": "transformers", "ais_bench": "ais_bench", "memfabric-hybrid": "memfabric_hybrid",
        "memcache-hybrid": "memcache_hybrid",
    }
    versions = {}
    origins = {}
    package_revisions = {}
    errors = []
    for distribution, top_level in distributions.items():
        try:
            try:
                versions[distribution] = metadata.version(distribution)
            except metadata.PackageNotFoundError:
                versions[distribution] = None
            spec = find_spec(top_level)
            origin = spec.origin if spec else None
            origins[distribution] = origin
            start = Path(origin).resolve().parent if origin and origin not in ("built-in", "frozen") else None
            package_revisions[distribution] = _package_revision(start)
        except (ImportError, ModuleNotFoundError, ValueError, OSError) as error:
            versions[distribution] = None
            origins[distribution] = None
            package_revisions[distribution] = {"revision": None, "status": "probe_error"}
            errors.append(f"{distribution}: {type(error).__name__}")
    return {"versions": versions, "import_origins": origins, "package_revisions": package_revisions,
            "errors": errors}


def _package_revision(start: Path | None) -> dict:
    if start is not None:
        for root in (start, *start.parents[:8]):
            if (root / ".git").exists():
                result = _git_revision(str(root))
                return {"path": str(root), "revision": result["revision"],
                        "status": "recorded" if result["revision"] else "git_query_failed"}
    return {"revision": None, "status": "no_git_checkout_found"}


def _cann_facts(environment: dict[str, str]) -> dict:
    paths = (
        "/usr/local/Ascend/ascend-toolkit/latest/version.cfg",
        "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info",
        "/etc/Ascend/ascend_cann_install.info",
    )
    info = []
    for value in paths:
        path = Path(value)
        if path.is_file():
            try:
                info.append({"path": value, "info": path.read_text(encoding="utf-8", errors="replace")})
            except OSError:
                info.append({"path": value, "error": "CANN information unreadable"})
    version = environment.get("CANN_VERSION") or environment.get("ASCEND_VERSION")
    if version is None:
        for item in info:
            for line in item.get("info", "").splitlines():
                key, separator, value = line.partition("=")
                if separator and key.strip().lower() in {"version", "cann_version", "toolkit_version"}:
                    version = value.strip().strip("\\\"'")
                    break
            if version:
                break
    errors = [] if version or info else ["CANN version information unavailable"]
    return {"version": version, "paths": info, "errors": errors}


def _container_facts(environment: dict[str, str]) -> dict:
    import platform
    import socket
    import sys

    cann = _cann_facts(environment)
    software = _package_evidence()
    software["versions"]["CANN"] = cann["version"]
    return {
        "facts": {"hostname": socket.gethostname(), "os": platform.platform(),
                  "architecture": platform.machine(), "python": sys.executable},
        "software": software,
        "git": {"worktree": _git_revision(environment.get("INSPECT_WORKTREE")),
                "core": _git_revision(environment.get("INSPECT_CORE"))},
        "cann": cann,
        "model": _model_facts(environment.get("INSPECT_MODEL")),
        "configs": [_file_info(Path(path), include_text=True)
                    for path in json.loads(environment.get("INSPECT_CONFIG_PATHS", "[]"))],
    }


def _probe_main() -> None:
    mode = os.environ.get("INSPECT_MODE")
    if mode == "host":
        import base64
        namespace = {"__name__": "inspection_machine_probe"}
        source = base64.b64decode(os.environ["INSPECT_MACHINE_PROBE"]).decode("utf-8")

        # machine_probe.py bytes come from this checkout; execution is confined to the probe namespace.
        exec(compile(source, "machine_probe.py", "exec"), namespace)  # noqa: S102
        npu = namespace["npu_platform"]()
        result = {"host": _host_facts(npu), "docker": _docker_facts(os.environ["INSPECT_CONTAINER"])}
    elif mode == "container":
        result = _container_facts(os.environ)
    else:
        result = {"error": "invalid probe mode"}
    print(json.dumps(result))

if __name__ == "__main__":
    _probe_main()
