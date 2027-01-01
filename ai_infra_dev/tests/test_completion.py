import os
from pathlib import Path
import shlex
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPLETION = REPO_ROOT / "completion.bash"


def complete(tmp_path, words, *, setup="", cwd=None):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True, exist_ok=True)
    (home / ".ssh/config").write_text("Host server-one server-two\nHost wildcard-*\n")
    script = f"""
{setup}
source {shlex.quote(str(COMPLETION))}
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


def test_unified_cli_and_host_completion(tmp_path):
    prefix = ["python3", str(REPO_ROOT)]
    assert set(complete(tmp_path, [*prefix, "binaries", "install-bindfs", "--"])) == {
        "--help",
        "--host",
    }
    assert complete(tmp_path, [*prefix, "binaries", "download", "--"]) == ["--help "]
    assert complete(
        tmp_path, [*prefix, "binaries", "install-socat", "--host", "server-"]
    ) == [
        "server-one",
        "server-two",
    ]
    assert complete(tmp_path, [*prefix, "images", "ls", "--host", "local"]) == [
        "localhost "
    ]
    assert complete(tmp_path, [*prefix, "repo-update", ""]) == [
        "-h",
        "--help",
        "dev-env",
        "vllm-all",
        "vllm-ascend",
        "vllm-ascend-worktree",
    ]
    assert complete(tmp_path, [*prefix, "experiment", "att"]) == ["attach "]
    assert complete(tmp_path, [*prefix, "bmc", "server-"]) == [
        "server-one",
        "server-two",
    ]
    bmc_sub = complete(tmp_path, [*prefix, "bmc", "server-one", ""])
    assert {"status", "sel", "reset", "screenshot"}.issubset(bmc_sub)
    assert complete(tmp_path, [*prefix, "npu-top", ""]) == [
        "-h",
        "--help",
        "query",
        "watch",
    ]
    assert complete(tmp_path, [*prefix, "proxy-test", "--host", "server-"]) == [
        "server-one",
        "server-two",
    ]
    assert "--apply" in complete(tmp_path, [*prefix, "createuser", "--"])
    assert complete(tmp_path, [*prefix, "createuser", "--group", "su"]) == ["suzhou "]
    assert "--directory-glob" in complete(tmp_path, [*prefix, "machine-info", "--"])
    assert complete(tmp_path, ["ssh2", "server-"]) == ["server-one", "server-two"]
    assert complete(
        tmp_path, ["python3", "./__main__.py", "bin"], cwd=REPO_ROOT
    ) == ["binaries "]


def test_preserves_existing_python_completion_and_spaces(tmp_path):
    setup = (
        "_orig() { COMPREPLY=(orig-result); }; complete -F _orig python3; "
        + f"source {shlex.quote(str(COMPLETION))}"
    )
    assert complete(tmp_path, ["python3", "other.py", ""], setup=setup) == [
        "orig-result"
    ]
    (tmp_path / "shared dir").mkdir()
    assert complete(
        tmp_path,
        ["python3", str(REPO_ROOT), "containers", "create", "--share", "shared"],
    ) == ["shared\\ dir/"]


def test_config_tree_and_worktree_completion(tmp_path):
    repo = tmp_path / "ai-infra-dev"
    manifests = repo / "ai_infra_dev/configs/experiment/manifests"
    for rel in ("a5/accuracy.pkl", "a5/tiny.pkl", "a3/perf.pkl"):
        path = manifests / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tmp_path / "local plan.pkl").touch()

    run = ["python3", str(repo), "experiment", "run"]
    assert complete(tmp_path, [*run, "--config", "a5/"]) == [
        str(manifests / "a5/accuracy.pkl"),
        str(manifests / "a5/tiny.pkl"),
    ]
    assert complete(tmp_path, [*run, "--config", "./local"]) == [
        "./local\\ plan.pkl "
    ]
    assert complete(
        tmp_path,
        ["python3", ".", "experiment", "run", "--config", "a5/"],
        cwd=repo,
    ) == [
        "ai_infra_dev/configs/experiment/manifests/a5/accuracy.pkl",
        "ai_infra_dev/configs/experiment/manifests/a5/tiny.pkl",
    ]

    workspace = repo / "code/vllm-ascend-workspace"
    main = workspace / "vllm-ascend"
    main.mkdir(parents=True)
    git = ["git", "-c", "user.name=Smoke", "-c", "user.email=smoke@example.test"]
    subprocess.run([*git, "init", "-q", str(main)], check=True)
    subprocess.run(
        [*git, "-C", str(main), "commit", "--allow-empty", "-qm", "init"], check=True
    )
    subprocess.run(
        [
            *git,
            "-C",
            str(main),
            "worktree",
            "add",
            "-q",
            "--detach",
            str(workspace / "feat wt"),
        ],
        check=True,
    )
    assert complete(tmp_path, [*run, "--worktree", "feat"]) == ["feat\\ wt "]
    assert complete(
        tmp_path,
        ["python3", str(repo), "repo-update", "vllm-ascend-worktree", "--worktree", "feat"],
    ) == ["feat\\ wt "]
