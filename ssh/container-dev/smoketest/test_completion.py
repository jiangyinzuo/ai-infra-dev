import os
from pathlib import Path
import shlex
import subprocess

import pytest


SSH = Path(__file__).resolve().parents[2]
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
if [[ ${{COMP_WORDS[0]##*/}} == python3 ]]; then
    _cli_python_complete python3 "${{COMP_WORDS[COMP_CWORD]}}" "${{COMP_WORDS[COMP_CWORD-1]}}"
else
    _cli_complete
fi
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
    [["./ssh/container-dev/devtools/cli.py"], ["python3", "/some directory/devtools/cli.py"]],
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
        (["containers", ""], {"create", "recover-and-start", "delete", "ls"}),
        (["images", ""], {"download", "upload", "ls", "nightly"}),
        (["images", "download", "--"], {"--host"}),
        (["images", "ls", "--"], {"--host", "--help"}),
        (["images", "nightly", "--"], {"--help"}),
        (
            ["containers", "create", "--"],
            {
                "--host",
                "--image",
                "--name",
                "--share",
                "--test-home",
                "--no-bindfs",
                "--npu-platform",
            },
        ),
        (["containers", "recover-and-start", "--"], {"--host", "--name"}),
        (
            ["containers", "delete", "--"],
            {
                "--host",
                "--name",
                "--keep-bindfs",
                "--remove-bindfs",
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
        ["containers", "recover-and-start"],
        ["containers", "delete"],
        ["images", "download"],
        ["images", "ls"],
        ["images", "upload"],
        ["containers", "ls"],
    ],
)
def test_hosts_and_repeatable_sync_host(tmp_path, args):
    assert complete(tmp_path, ["devtools/cli.py", *args, "--host", "server-"]) == [
        "server-one",
        "server-two",
    ]
    assert "--host" in complete(tmp_path, ["devtools/cli.py", *args, "--"])


def test_platform_and_localhost(tmp_path):
    assert complete(
        tmp_path, ["devtools/cli.py", "images", "ls", "--host", "local"]
    ) == ["localhost"]
    assert complete(
        tmp_path, ["devtools/cli.py", "containers", "create", "--npu-platform", ""]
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

def test_bare_cli_in_devtools(tmp_path):
    directory = tmp_path / "devtools"
    directory.mkdir()
    assert "binaries" in complete(tmp_path, ["cli.py", ""], cwd=directory)
    assert "binaries" in complete(tmp_path, ["python3", "./cli.py", ""], cwd=directory)


def test_other_python_completion_preserved(tmp_path):
    setup = "_original_python() { COMPREPLY=(original-result); }; complete -o nospace -F _original_python python3"
    assert complete(tmp_path, ["python3", "other.py", ""], setup=setup) == [
        "original-result"
    ]
    assert "binaries" in complete(
        tmp_path, ["python3", "devtools/cli.py", ""], setup=setup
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
        tmp_path, ["devtools/cli.py", "binaries", action, option, "plugin"]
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
        assert "--script" in options
        assert "--compile-ops" not in options
        assert "stop" in complete(tmp_path, [*prefix, resource, "serve", ""])
        assert "status" in complete(tmp_path, [*prefix, resource, "serve", ""])
        assert "show-log" in complete(tmp_path, [*prefix, resource, "serve", ""])
    options = complete(tmp_path, [*prefix, "vllm-ascend", "install", "--"])
    assert "--compile-ops" in options
    assert "--remove-csrc-build" in options
    assert "--worktree" in options
    gpu_options = complete(tmp_path, [*prefix, "vllm", "install", "--"])
    assert "--worktree" in gpu_options
    assert "--host" not in gpu_options
    (tmp_path / "feature checkout").mkdir()
    for resource in ("vllm", "vllm-ascend"):
        assert complete(
            tmp_path, [*prefix, resource, "install", "--worktree", "feature"]
        ) == ["feature checkout"]
    assert "serve" not in complete(tmp_path, [*prefix, "vllm-dev", ""])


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
        "--help", "--host", "--worktree", "--replace-head", "--container", "--remote-home",
    }
    assert complete(tmp_path, [*prefix, "--worktree", "feature"]) == ["feature checkout"]
    assert complete(tmp_path, [*prefix, "--host", "server-one", "--host", "server-t"]) == ["server-two"]
    assert "localhost" not in complete(tmp_path, [*prefix, "--host", ""])


def test_experiment_completion(tmp_path):
    prefix = ["python3", str(SSH.parent / "code/dev")]
    assert complete(tmp_path, [*prefix, "exp"]) == ["experiment"]
    experiment = [*prefix, "experiment"]
    assert set(complete(tmp_path, [*experiment, ""])) == {"-h", "--help", "run", "prepare", "return-time", "status"}
    run = [*experiment, "run"]
    assert set(complete(tmp_path, [*run, "--"])) == {
        "--help", "--prepared", "--config", "--step", "--group", "--stage", "--reuse",
        "--output", "--dry-run", "--return-at", "--serve-only", "--startup-only", "--allow-low-activity-processes",
    }
    (tmp_path / "site deployment.pkl").touch()
    (tmp_path / "site deployment.yaml").touch()
    assert complete(tmp_path, [*run, "--config", "site"]) == ["site deployment.pkl"]
    (tmp_path / "site configs").mkdir()
    assert complete(tmp_path, [*run, "--config", "site c"]) == ["site configs"]
    (tmp_path / "previous results").mkdir()
    assert complete(tmp_path, [*run, "--reuse", "prev"]) == ["previous results"]
    assert complete(tmp_path, [*run, "--prepared", "prev"]) == ["previous results"]
    assert complete(tmp_path, [*run, "--step", "2", "--d"]) == ["--dry-run"]
    assert complete(tmp_path, [*experiment, "return-time", "--a"]) == ["--at"]
    assert complete(tmp_path, [*experiment, "pre"]) == ["prepare"]
    assert set(complete(tmp_path, [*experiment, "prepare", "--"])) == {
        "--help", "--config", "--group", "--check", "--reuse", "--stage", "--serve-only", "--output", "--dry-run",
    }
    status = [*experiment, "status"]
    assert complete(tmp_path, [*status, "--target"]) == ["--target-correct"]
    assert "--all" in complete(tmp_path, [*status, "--a"])
    assert complete(tmp_path, [*status, "--mode", "p"]) == ["perf"]
    assert complete(tmp_path, [*status, "prev"]) == ["previous results"]


def test_aisbench_cli_completion(tmp_path):
    prefix = ["python3", str(SSH.parent / "code/dev"), "aisbench"]
    assert complete(tmp_path, [*prefix, "su"]) == ["summary"]
    (tmp_path / "results directory").mkdir()
    assert complete(tmp_path, [*prefix, "summary", "res"]) == ["results directory"]
    assert complete(tmp_path, [*prefix, "run", "--perf"]) == ["--perf-config"]
    assert complete(tmp_path, [*prefix, "run", "--pl"]) == ["--plan"]
    assert complete(tmp_path, [*prefix, "pr"]) == ["prepare"]
    assert "--" in complete(tmp_path, [*prefix, "--"])
    assert complete(tmp_path, [*prefix, "--", "res"]) == ["results directory"]
