import os
from pathlib import Path
import shlex
import subprocess

import pytest


SSH = Path(__file__).resolve().parents[2]
CONTAINER_DEV = SSH / "container-dev"
COMPLETION = SSH.parent / "completion.bash"


def complete(tmp_path, words, *, setup="", cwd=None):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True, exist_ok=True)
    (home / ".ssh/config").write_text("Host server-one server-two\nHost wildcard-*\n")
    script = f"""
{setup}
source {shlex.quote(str(COMPLETION))}
_ssh_usg_config=/nonexistent
COMP_WORDS=({" ".join(shlex.quote(word) for word in words)})
COMP_CWORD=$((${{#COMP_WORDS[@]}} - 1))
COMP_LINE="${{COMP_WORDS[*]}}"
COMP_POINT=${{#COMP_LINE}}
spec=$(complete -p -- "${{COMP_WORDS[0]}}" 2>/dev/null) || spec=$(complete -p -- "${{COMP_WORDS[0]##*/}}") || exit 1
[[ $spec =~ ' -F '([^[:space:]]+) ]] || exit 1
"${{BASH_REMATCH[1]}}" "${{COMP_WORDS[0]}}" "${{COMP_WORDS[COMP_CWORD]}}" "${{COMP_WORDS[COMP_CWORD-1]}}"
printf '%s\\n' "${{COMPREPLY[@]}}"
"""
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", script],
        cwd=cwd or tmp_path,
        env={**os.environ, "HOME": str(home)},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()


@pytest.mark.parametrize(
    "prefix",
    [[str(CONTAINER_DEV / "__main__.py")], ["python3", str(CONTAINER_DEV)]],
)
@pytest.mark.parametrize(
    "args,expected",
    [
        ([""], {"git-repo", "binaries", "containers", "sync-all"}),
        (["--no-hints", ""], {"git-repo", "binaries", "containers", "sync-all"}),
        (["binaries", ""], {"download", "extract", "sync", "install-bindfs"}),
        (["sync-all", "--"], {"--host", "--jobs", "--prune", "--pull-from-github"}),
        (
            ["binaries", "download", "--"],
            {"--host", "--lock", "--output", "--repos", "--jobs", "--prune"},
        ),
        (["binaries", "extract", "--"], {"--host", "--output", "--jobs"}),
        (["binaries", "sync", "--"], {"--host", "--apply", "--dry-run", "--prune"}),
        (["containers", ""], {"create", "exec", "recover-and-start", "delete", "ls"}),
        (["images", ""], {"download", "upload", "ls", "nightly"}),
        (["images", "download", "--"], {"--host"}),
        (["images", "ls", "--"], {"--host", "--help"}),
        (["images", "nightly", "--"], {"--help", "--json"}),
        (
            ["containers", "create", "--"],
            {
                "--host",
                "--image",
                "--share",
                "--test-home",
                "--no-bindfs",
                "--npu-platform",
            },
        ),
        (["containers", "exec", "--"], {"--host", "--name"}),
        (["containers", "recover-and-start", "--"], {"--host", "--name"}),
        (
            ["containers", "delete", "--"],
            {
                "--host",
                "--name",
                "--keep-bindfs",
                "--cleanup-bindfs",
                "--yes",
            },
        ),
        (
            ["images", "upload", "--"],
            {"--host", "--archive"},
        ),
        (["containers", "ls", "--"], {"--host", "--json"}),
        (["git-repo", ""], {"update"}),
        (["git-repo", "update", "--"], {"--host", "--debug", "--pull-from-github", "--with-vllm-ascend", "--ai-infra-dev-only"}),
    ],
)
def test_commands_and_options(tmp_path, prefix, args, expected):
    replies = set(complete(tmp_path, prefix + args))
    assert expected <= replies
    if args in (["images", "ls", "--"], ["images", "nightly", "--"]):
        assert replies == expected
    if args in ([""], ["--no-hints", ""]):
        assert "sync" not in replies
        assert "nvim-plugins" not in replies


@pytest.mark.parametrize(
    "args",
    [
        ["binaries", "download"],
        ["binaries", "extract"],
        ["binaries", "sync", "--host", "server-one"],
        ["git-repo", "update"],
        ["containers", "create"],
        ["containers", "exec"],
        ["containers", "recover-and-start"],
        ["containers", "delete"],
        ["images", "download"],
        ["images", "ls"],
        ["images", "upload"],
        ["containers", "ls"],
    ],
)
def test_hosts_and_repeatable_sync_host(tmp_path, args):
    assert complete(tmp_path, ["python3", str(CONTAINER_DEV), *args, "--host", "server-"]) == [
        "server-one",
        "server-two",
    ]
    assert "--host" in complete(tmp_path, ["python3", str(CONTAINER_DEV), *args, "--"])


def test_platform_and_localhost(tmp_path):
    assert complete(
        tmp_path, ["python3", str(CONTAINER_DEV), "images", "ls", "--host", "local"]
    ) == ["localhost"]
    assert complete(
        tmp_path, ["python3", str(CONTAINER_DEV), "containers", "create", "--npu-platform", ""]
    ) == ["a2", "a3", "a5"]


@pytest.mark.parametrize("python", [False, True])
def test_profile_completions_preserved(tmp_path, python):
    words = ["createuser/cli.py", "--"]
    if python:
        words.insert(0, "python3")
    assert "--workers" in complete(tmp_path, words)


@pytest.mark.parametrize("entry", ["ssh/npu-top/", "ssh/npu-top/__main__.py"])
def test_npu_top_completes_new_subcommands(tmp_path, entry):
    prefix = ["python3", entry]
    assert set(complete(tmp_path, [*prefix, ""])) == {"-h", "--help", "query", "watch"}
    assert "--inventory" in complete(tmp_path, [*prefix, "query", "--"])
    assert complete(tmp_path, [*prefix, "watch", "--host", "server-t"]) == ["server-two"]


@pytest.mark.parametrize(
    "cwd,entry",
    [
        (SSH.parent, "ssh/container-dev/"),
        (SSH, "./container-dev"),
        (SSH, "container-dev"),
        (SSH, "./container-dev/__main__.py"),
        (CONTAINER_DEV, "."),
        (CONTAINER_DEV, "./"),
        (CONTAINER_DEV, "__main__.py"),
        (CONTAINER_DEV, "./__main__.py"),
        (CONTAINER_DEV / "containers", "../"),
        (CONTAINER_DEV / "containers", "../__main__.py"),
    ],
)
def test_relative_container_dev_entrypoints(tmp_path, cwd, entry):
    assert complete(tmp_path, ["python3", entry, "bin"], cwd=cwd) == ["binaries"]


def test_direct_main_in_container_dev(tmp_path):
    assert complete(tmp_path, ["./__main__.py", "bin"], cwd=CONTAINER_DEV) == ["binaries"]


def test_absolute_container_dev_entrypoint_with_spaces(tmp_path):
    checkout = tmp_path / "some directory"
    checkout.symlink_to(SSH.parent, target_is_directory=True)
    entry = checkout / CONTAINER_DEV.relative_to(SSH.parent) / "__main__.py"
    assert complete(tmp_path, ["python3", str(entry), "bin"]) == ["binaries"]


def test_other_main_completion_preserved(tmp_path):
    setup = "_other_main() { COMPREPLY=(other-result); }; complete -F _other_main __main__.py"
    assert complete(tmp_path, ["./__main__.py", ""], setup=setup) == ["other-result"]


def test_other_python_completion_preserved(tmp_path):
    setup = "_original_python() { COMPREPLY=(original-result); }; complete -o nospace -F _original_python python3"
    for entry in ("other.py", "other/__main__.py"):
        assert complete(tmp_path, ["python3", entry, ""], setup=setup) == ["original-result"]
    assert "binaries" in complete(
        tmp_path, ["python3", str(CONTAINER_DEV), ""], setup=setup
    )


def test_python_word_completion_preserved(tmp_path):
    assert complete(
        tmp_path,
        ["python3", "other.py", "old"],
        setup="complete -W 'old-value other-value' python3",
    ) == ["old-value"]


def test_python_file_completion_preserved(tmp_path):
    (tmp_path / "other script.py").touch()
    assert complete(tmp_path, ["python3", "other"]) == ["other script.py"]


@pytest.mark.parametrize(
    "action,option",
    [
        ("download", "--lock"),
        ("download", "--output"),
        ("download", "--repos"),
        ("extract", "--output"),
    ],
)
def test_path_values_preserve_spaces(tmp_path, action, option):
    (tmp_path / "plugin lock.json").touch()
    assert complete(
        tmp_path, ["python3", str(CONTAINER_DEV), "binaries", action, option, "plugin"]
    ) == ["plugin lock.json"]


def test_source_twice_preserves_python_completion(tmp_path):
    setup = f"_original_python() {{ COMPREPLY=(original-result); }}; complete -F _original_python python3; source {shlex.quote(str(COMPLETION))}"
    assert complete(tmp_path, ["python3", "other.py", ""], setup=setup) == [
        "original-result"
    ]


@pytest.mark.parametrize("entrypoint", ["dev", "dev/__main__.py"])
def test_shared_dev_resource_completion(tmp_path, entrypoint):
    prefix = ["python3", str(SSH.parent / "code" / entrypoint)]
    resources = complete(tmp_path, [*prefix, ""])
    assert "vllm" in resources
    assert "vllm-dev" in resources
    assert "vllm-ascend" in resources
    assert "experiment" in resources
    assert "aisbench" in resources
    assert "serve" in complete(tmp_path, [*prefix, "vllm", ""])
    assert "install" in complete(tmp_path, [*prefix, "vllm", ""])
    assert "install" in complete(tmp_path, [*prefix, "vllm-ascend", ""])
    for resource in ("vllm", "vllm-ascend"):
        assert "serve" in complete(tmp_path, [*prefix, resource, ""])
        options = complete(tmp_path, [*prefix, resource, "serve", "--"])
        assert "--devices" in options
        assert "--config" in options
        assert "--runtime-dir" not in options
        assert "--compile-ops" not in options
        assert "stop" in complete(tmp_path, [*prefix, resource, "serve", ""])
        assert "status" in complete(tmp_path, [*prefix, resource, "serve", ""])
        assert "show-log" in complete(tmp_path, [*prefix, resource, "serve", ""])
    options = complete(tmp_path, [*prefix, "vllm-ascend", "install", "--"])
    assert "--compile-ops" in options
    assert "--remove-csrc-build" in options
    assert "--worktree" in options
    assert "--config" not in options
    assert "--runtime-dir" not in options
    gpu_options = complete(tmp_path, [*prefix, "vllm", "install", "--"])
    assert "--worktree" in gpu_options
    assert "--host" not in gpu_options
    assert "--config" not in gpu_options
    (tmp_path / "feature checkout").mkdir()
    for resource in ("vllm", "vllm-ascend"):
        assert complete(
            tmp_path, [*prefix, resource, "install", "--worktree", "feature"]
        ) == ["feature checkout"]
    assert "serve" not in complete(tmp_path, [*prefix, "vllm-dev", ""])


@pytest.mark.parametrize("action", [[], ["status"], ["stop"], ["show-log"]])
def test_ascend_serve_config_completion(tmp_path, action):
    serve = ["python3", str(SSH.parent / "code/dev"), "vllm-ascend", "serve", *action]
    (tmp_path / "tiny model.pkl").touch()
    options = complete(tmp_path, [*serve, "--"])
    assert "--runtime-dir" not in options
    assert "--config" in options
    assert complete(tmp_path, [*serve, "--config", "tiny"]) == ["tiny model.pkl"]


@pytest.mark.parametrize("resource", ["vllm", "vllm-ascend"])
def test_serve_config_path_completion(tmp_path, resource):
    dev = tmp_path / "code/dev"
    recipes = dev / "configs" / resource / "single"
    recipes.mkdir(parents=True)
    (recipes / "small model.pkl").touch()
    (recipes / "small model.yaml").touch()
    (tmp_path / "local model.pkl").touch()
    (tmp_path / "local model.py").touch()
    (tmp_path / "local configs").mkdir()

    serve = ["python3", str(dev), resource, "serve"]
    assert set(complete(tmp_path, [*serve, "--config", "local"])) == {
        "local model.pkl", "local configs",
    }
    assert complete(tmp_path, [*serve, "--config", str(recipes / "small")]) == [
        str(recipes / "small model.pkl")
    ]


def test_repo_update_completion(tmp_path):
    prefix = ["python3", str(SSH.parent / "code/dev")]
    assert complete(tmp_path, [*prefix, "rep"]) == ["repo-update"]
    update = [*prefix, "repo-update"]
    assert {"all", "vllm-ascend", "vllm-ascend-worktree"} <= set(complete(tmp_path, [*update, ""]))
    assert {"--host", "--pull-from-github"} <= set(complete(tmp_path, [*update, "all", "--"]))
    assert complete(tmp_path, [*update, "all", "--host", "server-t"]) == ["server-two"]
    assert complete(tmp_path, [*prefix, "vllm-ascend", "git-"]) == [""]


def test_sync_worktree_completion(tmp_path):
    dev = tmp_path / "code/dev"
    dev.mkdir(parents=True)
    workspace = dev.with_name("vllm-ascend-workspace")
    workspace.mkdir()
    main = workspace / "vllm-ascend"
    git = ["git", "-c", "user.name=Smoke", "-c", "user.email=smoke@example.test"]
    subprocess.run([*git, "init", "-q", str(main)], check=True)
    subprocess.run([*git, "-C", str(main), "commit", "--allow-empty", "-qm", "main"], check=True)
    subprocess.run([*git, "-C", str(main), "worktree", "add", "-q", "--detach", str(workspace / "feature checkout")], check=True)
    (workspace / "feature plain").mkdir()
    (tmp_path / "feature outside workspace").mkdir()

    prefix = ["python3", str(dev), "repo-update", "vllm-ascend-worktree"]
    assert set(complete(tmp_path, [*prefix, "--"])) == {
        "--help", "--host", "--worktree", "--force", "--replace-head", "--container", "--remote-home",
    }
    assert complete(tmp_path, [*prefix, "--worktree", "feature"]) == ["feature checkout"]
    for action in ("run", "inspect"):
        experiment = ["python3", str(dev), "experiment", action]
        assert complete(tmp_path, [*experiment, "--worktree", "feature"]) == [
            "feature checkout"
        ]
    assert complete(tmp_path, [*prefix, "--host", "server-one", "--host", "server-t"]) == ["server-two"]
    assert "localhost" not in complete(tmp_path, [*prefix, "--host", ""])


def test_experiment_completion(tmp_path):
    prefix = ["python3", str(SSH.parent / "code/dev")]
    assert complete(tmp_path, [*prefix, "exp"]) == ["experiment"]
    experiment = [*prefix, "experiment"]
    assert set(complete(tmp_path, [*experiment, ""])) == {"-h", "--help", "run", "return-time", "status", "inspect"}
    run = [*experiment, "run"]
    assert set(complete(tmp_path, [*run, "--"])) == {
        "--help",
        "--runtime-dir",
        "--npu-not-ready",
        "--config",
        "--step",
        "--group",
        "--stage",
        "--reuse",
        "--return-at",
        "--serve-only",
        "--startup-only",
        "--allow-low-activity-processes",
        "--worktree",
        "--coordinator",
    }
    (tmp_path / "site deployment.pkl").touch()
    (tmp_path / "site deployment.yaml").touch()
    assert complete(tmp_path, [*run, "--config", "site"]) == ["site deployment.pkl"]
    (tmp_path / "site configs").mkdir()
    assert complete(tmp_path, [*run, "--config", "site c"]) == ["site configs"]
    (tmp_path / "previous results").mkdir()
    (tmp_path / "previous file").touch()
    assert complete(tmp_path, [*run, "--reuse", "prev"]) == ["previous results"]
    assert complete(tmp_path, [*run, "--runtime-dir", "prev"]) == ["previous results"]
    inspect = [*experiment, "inspect"]
    assert complete(tmp_path, [*inspect, "--evidence", "prev"]) == ["previous results"]
    assert set(complete(tmp_path, [*inspect, "--"])) == {
        "--help",
        "--config",
        "--evidence",
        "--group",
        "--worktree",
        "--coordinator",
    }
    for command in (run, inspect):
        assert complete(tmp_path, [*command, "--coordinator", ""]) == [
            "example-proxy",
            "mindie-motor-coord",
        ]
    assert set(complete(tmp_path, [*inspect, "--config", "site"])) == {"site configs", "site deployment.pkl"}
    # 空输入和按 manifests 子路径/文件名补全内置清单，同时保留 ./ 等自定义路径补全。
    manifests_root = SSH.parent / "code/dev/configs/experiment/manifests"
    empty_configs = complete(tmp_path, [*run, "--config", ""])
    assert str(manifests_root / "a5-hidevlab/perf.pkl") in empty_configs
    assert str(manifests_root / "a3/suzhou-hisparse-133-135.pkl") in empty_configs
    assert "site deployment.pkl" not in empty_configs
    assert complete(tmp_path, [*run, "--config", "a5-h"]) == [
        str(manifests_root / "a5-hidevlab/accuracy.pkl"),
        str(manifests_root / "a5-hidevlab/perf.pkl"),
        str(manifests_root / "a5-hidevlab/tiny-glm53.pkl"),
    ]
    assert complete(tmp_path, [*inspect, "--config", "tiny"]) == [
        str(manifests_root / "a5-hidevlab/tiny-glm53.pkl"),
    ]
    assert complete(tmp_path, [*run, "--config", "./site"]) == ["./site deployment.pkl", "./site configs"]
    assert complete(tmp_path, ["python3", "code/dev", "experiment", "run", "--config", "a5-h"], cwd=SSH.parent) == [
        "code/dev/configs/experiment/manifests/a5-hidevlab/accuracy.pkl",
        "code/dev/configs/experiment/manifests/a5-hidevlab/perf.pkl",
        "code/dev/configs/experiment/manifests/a5-hidevlab/tiny-glm53.pkl",
    ]
    assert complete(tmp_path, [*run, "--step", "2", "--se"]) == ["--serve-only"]
    return_time = [*experiment, "return-time"]
    assert complete(tmp_path, [*return_time, "prev"]) == ["previous results"]
    assert set(complete(tmp_path, [*return_time, "previous results", "--"])) == {"--at", "--help"}
    assert "prepare" not in complete(tmp_path, [*experiment, "pre"])
    status = [*experiment, "status"]
    assert complete(tmp_path, [*status, "--target"]) == ["--target-correct"]
    assert "--all" in complete(tmp_path, [*status, "--a"])
    assert complete(tmp_path, [*status, "--mode", "p"]) == ["perf"]
    assert complete(tmp_path, [*status, "previous r"]) == ["previous results"]


def test_aisbench_cli_completion(tmp_path):
    prefix = ["python3", str(SSH.parent / "code/dev"), "aisbench"]
    assert complete(tmp_path, [*prefix, "su"]) == ["summary"]
    (tmp_path / "results directory").mkdir()
    assert complete(tmp_path, [*prefix, "summary", "res"]) == ["results directory"]
    assert complete(tmp_path, [*prefix, "run", "--perf"]) == ["--perf-config"]
    assert complete(tmp_path, [*prefix, "run", "--pl"]) == ["--plan"]
    assert complete(tmp_path, [*prefix, "pr"]) == ["prepare"]
    assert complete(tmp_path, [*prefix, "prepare", "--dr"]) == ["--dry-run"]
    assert "--" in complete(tmp_path, [*prefix, "--"])
    assert complete(tmp_path, [*prefix, "--", "res"]) == ["results directory"]
