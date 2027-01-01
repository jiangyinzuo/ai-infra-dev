"""无网络、Docker 或实际 pip 安装依赖的构建入口测试。"""

import importlib.util
import shlex
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def builder(monkeypatch, tmp_path):
    from ai_infra_dev import cli as root_cli, repo as repo_mod
    from ai_infra_dev.dev import cli as module

    (tmp_path / "dev").mkdir()
    monkeypatch.setattr(module, "__file__", str(tmp_path / "dev/cli.py"))
    monkeypatch.setattr(module, "_code_dir", lambda: Path(module.__file__).resolve().parents[1])
    monkeypatch.setattr(repo_mod, "_code_dir", lambda: Path(module.__file__).resolve().parents[1])
    monkeypatch.setattr(module, "is_wsl", lambda: False)
    monkeypatch.setattr(module, "is_container", lambda: True)
    monkeypatch.setattr(module.sys, "prefix", sys.base_prefix)
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)

    def parse_args(argv=None):
        parser = root_cli.build_parser()
        return parser.parse_args(argv), parser

    def run_main(argv=None):
        args, _ = parse_args(argv)
        return args.handler(args) or 0

    monkeypatch.setattr(module, "parse_args", parse_args, raising=False)
    monkeypatch.setattr(module, "main", run_main, raising=False)
    return module


@pytest.mark.parametrize("verbose", [False, True])
def test_git_push_receiver_logging(builder, monkeypatch, capsys, verbose):
    from ai_infra_dev.common.git_command import git_command

    monkeypatch.delenv("AI_INFRA_GIT_VERBOSE", raising=False)
    if verbose:
        monkeypatch.setenv("AI_INFRA_GIT_VERBOSE", "1")
    repo = Path("repo with spaces")
    receiver = "--receive-pack=bash -c 'set -e\nprintf \"%s\\n\" \"$1\"'"
    target = "user@host:/remote repo"
    refspec = "a" * 40 + ":refs/heads/main"
    command = git_command(repo, "push", "--no-verify", receiver, "--", target, refspec)
    expected = ["git", "-C", str(repo), "push", "--no-verify", receiver, "--", target, refspec]
    assert command == expected
    output = capsys.readouterr().err
    if verbose:
        assert output == shlex.join(expected) + "\n"
    else:
        assert output.count("\n") == 1
        assert output.startswith("[Git 摘要] ")
        expected[5] = "--receive-pack=<内联脚本已省略>"
        assert shlex.split(output.removeprefix("[Git 摘要] ")) == expected


def test_git_command_does_not_fold_path_after_separator(builder, monkeypatch, capsys):
    from ai_infra_dev.common.git_command import git_command

    monkeypatch.delenv("AI_INFRA_GIT_VERBOSE", raising=False)
    git_command(None, "status", "--", "--receive-pack=literal path")
    assert capsys.readouterr().err == "git status -- '--receive-pack=literal path'\n"


@pytest.mark.parametrize(
    "resource,action,expected",
    [
        ("vllm", "install", "can not execute on remote"),
        ("vllm", "serve", "远端额外依赖：ai-infra-dev（与本地同一提交）"),
        ("vllm-ascend", "install", "远端额外依赖：ai-infra-dev（与本地同一提交）"),
        ("vllm-ascend", "serve", "远端额外依赖：ai-infra-dev（与本地同一提交）"),
        ("repo-update", "vllm-ascend-worktree", "远端额外依赖：vLLM-Ascend 主仓"),
        ("vllm-dev", "install", "远端额外依赖：ai-infra-dev（与本地同一提交）、外网、pip 从外网下载第三方依赖"),
    ],
)
def test_remote_dependency_help(builder, capsys, resource, action, expected):
    with pytest.raises(SystemExit) as error:
        builder.main([resource, action, "--help"])
    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert help_text.endswith(expected) or f"{expected}。" in help_text


def test_local_gpu_install_refuses_host(builder, monkeypatch, capsys):
    monkeypatch.setattr(builder, "is_wsl", lambda: True)
    with pytest.raises(SystemExit) as error:
        builder.main(["vllm", "install", "--host", "suzhou-one"])
    assert error.value.code == 2
    assert "unrecognized arguments: --host suzhou-one" in capsys.readouterr().err


@pytest.mark.parametrize("compile_ops", [False, True])
def test_editable_install_runs_in_project_and_preserves_failure(
    builder, monkeypatch, tmp_path, compile_ops
):
    project = tmp_path / "vllm-ascend-workspace/vllm-ascend"
    project.mkdir(parents=True)
    (project / "pyproject.toml").touch()
    # This executable accepts only the promised installation contract. A wrong
    # directory, option or compiler environment produces a different exit code.
    pip = tmp_path / "pip"
    pip.write_text(
        "#!/bin/sh\n"
        'test "$*" = "install -v -e . --no-deps --no-build-isolation" || exit 81\n'
        "test -f pyproject.toml || exit 82\n"
        'test "$VLLM_TARGET_DEVICE" = empty || exit 83\n'
        f'test "$COMPILE_CUSTOM_KERNELS" = {int(compile_ops)} || exit 84\n'
        "exit 17\n"
    )
    pip.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("COMPILE_CUSTOM_KERNELS", "opposite")
    monkeypatch.chdir(tmp_path.parent)
    args = ["vllm-ascend", "install"]
    if compile_ops:
        args.append("--compile-ops")
    assert builder.main(args) == 17


@pytest.mark.parametrize("case", ["match", "missing", "wrong-commit", "different-build-pin", "existing", "no-compile"])
def test_install_catlass_from_image(builder, monkeypatch, tmp_path, case):
    import os

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import ai_infra_dev.dev.ascend_build as ascend_build

    def git(repo, *args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    project = tmp_path / "project"
    project.mkdir()
    git(project, "init", "-q")
    (project / "setup.py").touch()
    sub = "csrc/third_party/catlass"
    image = tmp_path / "image source"
    source = image / sub
    source.mkdir(parents=True)
    git(source, "init", "-q")
    (source / "include").mkdir()
    (source / "include/header.h").write_text("pinned")
    git(source, "add", "include")
    git(source, "-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "header")
    pin = git(source, "rev-parse", "HEAD") if case != "wrong-commit" else "a" * 40
    url = "https://offline.invalid/catlass.git"
    for key, value in [("path", sub), ("url", url), ("commit", "b" * 40 if case == "different-build-pin" else pin)]:
        git(project, "config", "--file", ".gitmodules", f"submodule.{sub}.{key}", value)
    git(project, "add", ".gitmodules")
    git(project, "update-index", "--add", "--cacheinfo", f"160000,{pin},{sub}")
    monkeypatch.setattr(ascend_build, "_image_checkouts", lambda: [tmp_path / "missing" if case == "missing" else image])
    target = project / sub
    header = target / "include/header.h"
    if case == "existing":
        header.parent.mkdir(parents=True)
        header.write_text("local edit")
    elif case == "match":
        (source / "include/header.h").write_text("uncommitted image change")
    pip = tmp_path / "pip"
    pip.write_text("#!/bin/sh\nexit 0\n")
    pip.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    args = ["vllm-ascend", "install", "--worktree", str(project)]
    if case != "no-compile":
        args.append("--compile-ops")
    assert builder.main(args) == 0
    if case == "match":
        assert header.read_text() == "pinned"
        assert git(target, "rev-parse", "HEAD") == pin
        assert git(target, "config", "--get", "remote.origin.url") == url
        header.write_text("local edit")
        assert builder.main(args) == 0
        assert header.read_text() == "local edit"
    elif case == "existing":
        assert header.read_text() == "local edit"
    else:
        assert not header.exists() and not (target / ".git").exists()


@pytest.mark.parametrize("matching", [True, False])
def test_compile_ops_seeds_matching_image_cache(builder, monkeypatch, tmp_path, matching):
    import os

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import ai_infra_dev.dev.ascend_build as ascend_build

    image, project = tmp_path / "image", tmp_path / "project"
    for repo in (project, image):
        rules = repo / "csrc/cmake/third_party"
        rules.mkdir(parents=True)
        (rules / "package.cmake").write_text("v1" if matching or repo == image else "v2")
    source, target = (repo / "csrc/third_party" for repo in (image, project))
    for name in ("makeself/tool", "json/include/header", "pkg/a.tar.gz", "pkg/b.zip", "future/input", "owned/file"):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    (source / "future/link").symlink_to(tmp_path)
    (target / "makeself").mkdir(parents=True)  # Empty after an interrupted FetchContent run.
    (target / "pkg").mkdir()
    (target / "pkg/b.zip").write_text("local")
    (target / "owned").mkdir()
    (target / "owned/local").touch()
    (project / "setup.py").touch()
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    subprocess.run(["git", "-C", str(project), "add", "csrc/third_party/owned"], check=True)
    monkeypatch.setattr(ascend_build, "_image_checkouts", lambda: [image])
    pip = tmp_path / "pip"
    pip.write_text("#!/bin/sh\nexit 0\n")
    pip.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    args = ["vllm-ascend", "install", "--worktree", str(project), "--no-hints"]
    assert builder.main(args) == 0
    assert not (target / "makeself/tool").exists()
    assert builder.main([*args, "--compile-ops"]) == 0
    for name in ("makeself/tool", "json/include/header", "pkg/a.tar.gz", "future/input"):
        if matching:
            assert (target / name).read_text() == name
        else:
            assert not (target / name).exists()
    assert (target / "pkg/b.zip").read_text() == "local"
    assert not (target / "owned/file").exists() and not (target / "future/link").is_symlink()
    if matching:
        (target / "makeself/tool").write_text("local edit")
        assert builder.main([*args, "--compile-ops"]) == 0
        assert (target / "makeself/tool").read_text() == "local edit"
        assert (source / "makeself/tool").read_text() == "makeself/tool"


def test_vllm_dev_install_does_not_require_source_checkout(
    builder, monkeypatch, tmp_path
):
    requirements = tmp_path / "dev/requirements-dev.txt"
    requirements.write_text("pyrefly>=1.3.0\npylint\n")
    pip = tmp_path / "pip"
    pip.write_text(
        "#!/bin/sh\n"
        'test "$#" = 3 && test "$1" = install && test "$2" = -r || exit 81\n'
        'test -f "$3" || exit 82\n'
        "exit 19\n"
    )
    pip.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.chdir(tmp_path.parent)
    assert builder.main(["vllm-dev", "install"]) == 19


@pytest.mark.parametrize("resource", ["vllm-ascend", "vllm-dev"])
def test_host_forbidden_before_install(builder, monkeypatch, resource):
    monkeypatch.setattr(builder, "is_container", lambda: False)
    with pytest.raises(ValueError):
        builder.main([resource, "install"])


@pytest.mark.parametrize("variable", ["VIRTUAL_ENV", "CONDA_PREFIX"])
def test_virtual_environment_forbidden(builder, monkeypatch, variable):
    monkeypatch.setenv(variable, "/some/environment")
    with pytest.raises(ValueError):
        builder.main(["vllm-dev", "install"])


@pytest.mark.parametrize("use_worktree", [False, True])
def test_invalid_checkout_is_rejected(builder, tmp_path, use_worktree):
    args = ["vllm-ascend", "install"]
    if use_worktree:
        args.extend(["--worktree", str(tmp_path / "missing worktree")])
    else:
        (tmp_path / "vllm-ascend-workspace/vllm-ascend").mkdir(parents=True)
    with pytest.raises(ValueError, match="未找到 vllm-ascend 项目"):
        builder.main(args)


def test_missing_checkout_clones_selected_branch_before_install(
    builder, monkeypatch, tmp_path
):
    import subprocess
    import os

    origin = tmp_path / "origin"
    subprocess.run(
        ["git", "init", "-q", "--initial-branch=main", str(origin)], check=True
    )
    (origin / "setup.py").write_text("# fixture")
    subprocess.run(["git", "-C", str(origin), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(origin),
            "-c",
            "user.name=Smoke",
            "-c",
            "user.email=smoke@example.test",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    answers = iter([origin.as_uri(), ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    pip = tmp_path / "pip"
    pip.write_text("#!/bin/sh\ntest -f setup.py || exit 82\nexit 17\n")
    pip.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    assert builder.main(["vllm-ascend", "install"]) == 17
    checkout = tmp_path / "vllm-ascend-workspace/vllm-ascend"
    assert (
        subprocess.check_output(
            ["git", "-C", str(checkout), "remote", "get-url", "origin"], text=True
        ).strip()
        == origin.as_uri()
    )
    assert (
        subprocess.check_output(
            ["git", "-C", str(checkout), "branch", "--show-current"], text=True
        ).strip()
        == "main"
    )


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--host", "suzhou-one"],
        ["--container", "dev1"],
        ["--host", "suzhou-one", "--container", "-invalid"],
    ],
)
def test_wsl_requires_valid_remote_target(builder, monkeypatch, options):
    monkeypatch.setattr(builder, "is_wsl", lambda: True)
    with pytest.raises(SystemExit) as error:
        builder.main(["vllm-dev", "install", *options])
    assert error.value.code == 2


def test_unsupported_python_rejected(builder, monkeypatch):
    monkeypatch.setattr(builder.sys, "version_info", (3, 10, 0))
    with pytest.raises(ValueError):
        builder.main(["vllm-dev", "install"])


@pytest.mark.parametrize(
    "resource,operation",
    [("vllm-ascend", ["install"])] + [
        (resource, ["serve", action])
        for resource in ("vllm", "vllm-ascend")
        for action in ("stop", "status", "show-log")
    ],
)
def test_interactive_remote_uses_managed_user(
    builder, monkeypatch, tmp_path, operation, resource
):
    from ai_infra_dev.common import remote
    from ai_infra_dev.common.config import NO_PROXY_ENV_KEYS, SESSION_PROXY_ENV_KEYS

    expected_prefix = "docker exec --user root"
    if operation[0] == "install":
        for key in (*SESSION_PROXY_ENV_KEYS, *NO_PROXY_ENV_KEYS):
            expected_prefix += f" -e {key}"
    expected_prefix += " -it dev1"

    ssh = tmp_path / "ssh2"
    ssh.write_text(
        '#!/bin/sh\n'
        '[ "$1" = -t ] || exit 81\n'
        '[ "$2" = jiangyinzuo@suzhou-one ] || exit 82\n'
        f'case "$3" in *"{expected_prefix}"*) exit 0;; *) exit 83;; esac\n'
    )
    ssh.chmod(0o755)
    monkeypatch.setattr(remote, "SCRIPTS_DIR", tmp_path)
    monkeypatch.setattr(builder, "is_wsl", lambda: True)
    monkeypatch.setattr(builder, "checked_command", lambda host, command: command)
    assert (
        builder.main(
            [resource, *operation, "--host", "suzhou-one", "--container", "dev1"]
        )
        == 0
    )


def test_remote_vllm_dev_install_forwards_proxy_env_by_name(builder, monkeypatch):
    import shlex
    from ai_infra_dev.common.config import NO_PROXY_ENV_KEYS, SESSION_PROXY_ENV_KEYS

    monkeypatch.setattr(builder, "is_wsl", lambda: True)
    monkeypatch.setattr(builder, "checked_command", lambda host, command: command)
    captured = []

    def fake_ssh(host, command, *, interactive=False):
        captured.append((host, shlex.split(command), interactive))
        return 0

    monkeypatch.setattr(builder, "ssh_command", fake_ssh)
    assert (
        builder.main(["vllm-dev", "install", "--host", "xiaoqiaoling-a3-24", "--container", "dev1"])
        == 0
    )
    assert len(captured) == 1
    host, argv, interactive = captured[0]
    assert host == "xiaoqiaoling-a3-24"
    assert interactive is False
    expected_flags = []
    for key in (*SESSION_PROXY_ENV_KEYS, *NO_PROXY_ENV_KEYS):
        expected_flags += ["-e", key]
    assert argv[: 4 + len(expected_flags) + 1] == [
        "docker",
        "exec",
        "--user",
        "root",
        *expected_flags,
        "dev1",
    ]


@pytest.mark.parametrize(
    "command", [["vllm", "serve", "status"], ["vllm-ascend", "install"], ["vllm-dev", "install"]]
)
def test_remote_requires_matching_repository(builder, monkeypatch, tmp_path, capfd, command):
    from ai_infra_dev.common import remote

    ssh = tmp_path / "ssh2"
    ssh.write_text('#!/bin/bash\nexec bash -c "docker() { return 81; }; ${!#}"\n')
    ssh.chmod(0o755)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(remote, "SCRIPTS_DIR", tmp_path)
    monkeypatch.setattr(remote, "local_commit", lambda: "0" * 40)
    monkeypatch.setattr(builder, "is_wsl", lambda: True)

    assert builder.main([*command, "--host", "suzhou-one", "--container", "dev1"]) == 2
    assert "remote=missing" in capfd.readouterr().err


@pytest.mark.parametrize("use_worktree", [False, True])
@pytest.mark.parametrize("remove", [False, True])
def test_csrc_build_cleanup_is_opt_in_and_precedes_pip(
    builder, monkeypatch, tmp_path, remove, use_worktree
):
    import os

    project = tmp_path / (
        "vllm-ascend feature" if use_worktree else "vllm-ascend-workspace/vllm-ascend"
    )
    build = project / "csrc/build"
    build.mkdir(parents=True)
    (project / "setup.py").touch()
    (build / "CMakeCache.txt").write_text("/usr/local/python3.12.13/bin/ninja")
    cache = project / "csrc/build_cache"
    cache.mkdir()
    (cache / "keep").write_text("valid cache")
    pip = tmp_path / "pip"
    pip.write_text(
        "#!/bin/sh\n"
        + ("test ! -e csrc/build" if remove else "test -f csrc/build/CMakeCache.txt")
        + " || exit 81\nexit 17\n"
    )
    pip.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    arguments = ["vllm-ascend", "install"] + (["--remove-csrc-build"] if remove else [])
    if use_worktree:
        monkeypatch.chdir(tmp_path)
        arguments.extend(["--worktree", project.name])
    assert builder.main(arguments) == 17
    assert build.exists() == (not remove)
    assert (cache / "keep").read_text() == "valid cache"


def test_remote_install_options_reach_container(builder, monkeypatch):
    import shlex

    worktree = "~/work trees/feature's vllm-ascend"
    monkeypatch.setattr(builder, "is_wsl", lambda: True)
    monkeypatch.setattr(builder, "checked_command", lambda host, command: command)

    def ssh(host, command, **kwargs):
        container = shlex.split(command)
        args, _ = builder.parse_args(shlex.split(container[-1])[3:])
        assert args.remove_csrc_build
        assert args.worktree == worktree
        return 17

    monkeypatch.setattr(builder, "ssh_command", ssh)
    assert (
        builder.main(
            [
                "vllm-ascend",
                "install",
                "--remove-csrc-build",
                "--worktree",
                worktree,
                "--host",
                "suzhou-one",
                "--container",
                "dev1",
            ]
        )
        == 17
    )


def test_host_venv_can_stop_managed_service(builder, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import ai_infra_dev.dev.serve as serve

    monkeypatch.setattr(builder, "is_container", lambda: False)
    monkeypatch.setenv("VIRTUAL_ENV", "/active-venv")
    monkeypatch.setattr(serve, "state_directory", lambda resource, runtime_dir: tmp_path)
    assert builder.main(["vllm", "serve", "stop", "--no-hints"]) == 0


@pytest.mark.parametrize("use_worktree", [False, True])
@pytest.mark.parametrize("discovery_fails", [False, True])
def test_gpu_install_pins_wheel_or_skips_install(
    builder, monkeypatch, tmp_path, discovery_fails, use_worktree
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import os
    import ai_infra_dev.dev.precompiled as precompiled

    project = tmp_path / ("vllm feature" if use_worktree else "vllm-workspace/vllm")
    project.mkdir(parents=True)
    (project / "pyproject.toml").touch()
    marker = tmp_path / "installed"
    uv = tmp_path / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        'test "$*" = "pip install -e ." || exit 81\n'
        'test -f pyproject.toml || exit 82\n'
        'test "$VLLM_USE_PRECOMPILED" = 1 || exit 83\n'
        'test "$VLLM_PRECOMPILED_WHEEL_COMMIT" = verified || exit 84\n'
        'test "$VLLM_PRECOMPILED_WHEEL_VARIANT" = cu130 || exit 85\n'
        f'touch "{marker}"\nexit 17\n'
    )
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    monkeypatch.setenv("VLLM_PRECOMPILED_WHEEL_COMMIT", "stale")
    monkeypatch.setenv("VIRTUAL_ENV", "/active-venv")
    monkeypatch.setattr(builder, "is_container", lambda: False)
    monkeypatch.setattr(builder, "is_wsl", lambda: True)

    def discover():
        if discovery_fails:
            raise ValueError("wheel unavailable")
        return {"VLLM_USE_PRECOMPILED": "1", "VLLM_PRECOMPILED_WHEEL_COMMIT": "verified", "VLLM_PRECOMPILED_WHEEL_VARIANT": "cu130"}

    monkeypatch.setattr(precompiled, "find_vllm_precompiled_commit", discover)
    args = ["vllm", "install"]
    if use_worktree:
        args.extend(["--worktree", str(project)])
    if discovery_fails:
        with pytest.raises(ValueError, match="wheel unavailable"):
            builder.main(args)
        assert not marker.exists()
    else:
        assert builder.main(args) == 17
        assert marker.exists()


@pytest.fixture
def workspace_git(monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "git-config"))

    def git(repo, *args):
        return subprocess.check_output(
            ["git", "-C", str(repo), "-c", "user.name=Smoke",
             "-c", "user.email=smoke@example.test", *args],
            text=True,
        ).strip()

    return git


@pytest.fixture
def worktree_sync(builder, monkeypatch, tmp_path, workspace_git):
    from ai_infra_dev.common import remote

    git = workspace_git
    local = tmp_path / "local home"
    relative = Path("ai-infra-dev/code/vllm-ascend-workspace")
    workspace = local / relative
    workspace.mkdir(parents=True)
    monkeypatch.setattr(builder, "__file__", str(workspace.parent / "dev/__main__.py"))
    main = workspace / "vllm-ascend"
    git(workspace, "init", "-q", "--initial-branch=main", str(main))
    (main / "tracked").write_text("main\n")
    (main / "deleted").touch()
    (main / ".gitignore").write_text("cache/\n")
    git(main, "add", ".")
    git(main, "commit", "-qm", "main")
    git(main, "tag", "-am", "release", "v1.0.0")

    homes = tmp_path / "remote homes"
    for host in ("suzhou-one", "suzhou-two"):
        destination = homes / host / relative
        destination.mkdir(parents=True)
        git(destination, "clone", "-q", "--depth=1", main.as_uri(), "vllm-ascend")
    worktree = workspace / "Ascend's feature"
    git(main, "worktree", "add", "-q", "-b", "feature/sync", str(worktree))
    (worktree / "tracked").write_text("local commit\n")
    git(worktree, "commit", "-qam", "local-only commit")
    git(worktree, "tag", "-am", "local release", "v1.1.0")

    ssh = tmp_path / "ssh2"
    ssh.write_text(
        '#!/bin/bash\n'
        'target=${@: -2:1}\n'
        '[[ $target == jiangyinzuo@suzhou-* ]] || exit 81\n'
        'export HOME="$TEST_HOMES/${target#*@}"\n'
        'if [[ ${TEST_TRUNCATED:-} && ${!#} == *"tar -xf -"* ]]; then exec bash -c "${!#}" </dev/null; fi\n'
        'exec bash -c "${!#}"\n'
    )
    ssh.chmod(0o755)
    monkeypatch.setenv("TEST_HOMES", str(homes))
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "ssh")
    monkeypatch.setattr(remote, "SCRIPTS_DIR", tmp_path)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    command = ["repo-update", "vllm-ascend-worktree", "--worktree", worktree.name]
    return command, worktree, homes, relative


def test_worktree_sync_preserves_layout_and_uncommitted_state(builder, worktree_sync, workspace_git):
    git = workspace_git
    command, source, homes, relative = worktree_sync
    (source / "tracked").write_text("staged version\n")
    (source / "staged added").write_bytes(b"\x00binary")
    git(source, "add", "tracked", "staged added")
    (source / "tracked").write_text("working version\n")
    (source / "deleted").unlink()
    (source / "cache").mkdir()
    (source / "cache/debug.log").write_text("ignored output\n")
    (source / "local.sh").write_text("#!/bin/sh\n")
    (source / "local.sh").chmod(0o755)
    (source / "symlink").symlink_to("local.sh")
    git(source, "update-index", "--split-index")
    source_status = git(source, "status", "--short", "--ignored")

    hosts = ["suzhou-one", "suzhou-two"]
    assert builder.main([*command, "--host", hosts[0], "--host", hosts[1]]) == 0
    for host in hosts:
        workspace = homes / host / relative
        main = workspace / "vllm-ascend"
        destination = workspace / source.name
        assert git(destination, "rev-parse", "HEAD") == git(source, "rev-parse", "HEAD")
        assert git(destination, "branch", "--show-current") == "feature/sync"
        assert git(destination, "rev-parse", "--path-format=absolute", "--git-common-dir") == str(main / ".git")
        assert f"worktree {destination}" in git(main, "worktree", "list", "--porcelain")
        assert git(destination, "describe", "--tags") == "v1.1.0"
        assert git(destination, "status", "--short", "--ignored") == source_status
        assert git(destination, "show", ":tracked") == "staged version"
        assert (destination / "tracked").read_text() == "working version\n"
        assert (destination / "staged added").read_bytes() == b"\x00binary"
        assert (destination / "cache/debug.log").read_text() == "ignored output\n"
        assert (destination / "local.sh").stat().st_mode & 0o777 == 0o755
        assert (destination / "symlink").readlink() == Path("local.sh")
        assert (main / "tracked").read_text() == "main\n"


def test_worktree_sync_preserves_detached_head(builder, worktree_sync, workspace_git):
    git = workspace_git
    command, source, homes, relative = worktree_sync
    git(source, "switch", "--detach")
    assert builder.main([*command, "--host", "suzhou-one"]) == 0
    destination = homes / "suzhou-one" / relative / source.name
    assert git(destination, "rev-parse", "HEAD") == git(source, "rev-parse", "HEAD")
    assert git(destination, "branch", "--show-current") == ""


def test_interrupted_worktree_sync_leaves_no_checkout(builder, worktree_sync, workspace_git, monkeypatch):
    command, _, homes, relative = worktree_sync
    workspace = homes / "suzhou-one" / relative
    monkeypatch.setenv("TEST_TRUNCATED", "1")
    assert builder.main([*command, "--host", "suzhou-one"]) != 0
    assert list(workspace.iterdir()) == [workspace / "vllm-ascend"]
    assert workspace_git(workspace / "vllm-ascend", "branch", "--list", "feature/sync") == ""


def test_worktree_sync_preserves_existing_destination(builder, worktree_sync):
    command, source, homes, relative = worktree_sync
    destination = homes / "suzhou-one" / relative / source.name
    destination.mkdir()
    marker = destination / "already here"
    marker.write_text("existing checkout")
    assert builder.main([*command, "--host", "suzhou-one"]) != 0
    assert marker.read_text() == "existing checkout"
    assert list(destination.iterdir()) == [marker]


@pytest.fixture
def existing_worktree(builder, worktree_sync):
    command, source, homes, relative = worktree_sync
    command = [*command, "--host", "suzhou-one"]
    assert builder.main(command) == 0
    return command, source, homes / "suzhou-one" / relative / source.name


@pytest.mark.parametrize("answer", ["yes", "n", "", "eof", None], ids=["yes", "no", "default", "eof", "no-tty"])
def test_worktree_force_previews_both_histories_before_replacing(
    builder, existing_worktree, workspace_git, monkeypatch, capsys, answer,
):
    command, source, destination = existing_worktree
    git = workspace_git
    for side, checkout in (("local", source), ("remote", destination)):
        for index in range(6):
            (checkout / "tracked").write_text(f"{side} {index}\n")
            git(checkout, "commit", "-qam", f"{side} history {index}")
    remote_head = git(destination, "rev-parse", "HEAD")
    (source / "tracked").write_text("uncommitted local edit\n")
    local_log = git(source, "log", "-5", "--oneline", "--no-decorate", "--no-color")
    remote_log = git(destination, "log", "-5", "--oneline", "--no-decorate", "--no-color")
    capsys.readouterr()

    def check_preview(output):
        assert f"本机 {source} 最近 5 条提交\n{local_log}\n" in output
        assert f"最近 5 条提交\n{remote_log}\n" in output
        assert "local history 0" not in output
        assert "remote history 0" not in output

    def respond(prompt):
        assert "[y/N]" in prompt
        check_preview(capsys.readouterr().out)
        assert git(destination, "rev-parse", "HEAD") == remote_head
        if answer == "eof":
            raise EOFError
        assert answer is not None
        return answer

    monkeypatch.setattr(sys.stdin, "isatty", lambda: answer is not None)
    monkeypatch.setattr("builtins.input", respond)
    status = builder.main([*command, "--force"])
    output = capsys.readouterr().out
    if answer is None:
        check_preview(output)
    backups = git(destination, "for-each-ref", "--format=%(objectname)", "refs/ai-infra-dev/worktree-backup/")
    if answer == "yes":
        assert status == 0
        assert backups == remote_head
        assert git(destination, "rev-parse", "HEAD") == git(source, "rev-parse", "HEAD")
        assert (destination / "tracked").read_text() == "local 5\n"
    else:
        assert status == 1
        assert "已取消覆盖" in output
        assert not backups
        assert git(destination, "rev-parse", "HEAD") == remote_head
        assert (destination / "tracked").read_text() == "remote 5\n"


def test_worktree_force_creates_missing_target_then_skips_matching_head(
    builder, worktree_sync, workspace_git, capsys,
):
    command, source, homes, relative = worktree_sync
    (source / "untracked").write_text("copy on first sync\n")
    args = [*command, "--host", "suzhou-one", "--force"]
    assert builder.main(args) == 0
    destination = homes / "suzhou-one" / relative / source.name
    assert (destination / "untracked").read_text() == "copy on first sync\n"
    capsys.readouterr()
    (destination / "untracked").write_text("keep remote edit\n")
    assert builder.main(args) == 0
    assert "HEAD 已与本机一致" in capsys.readouterr().out
    assert workspace_git(destination, "rev-parse", "HEAD") == workspace_git(source, "rev-parse", "HEAD")
    assert (destination / "untracked").read_text() == "keep remote edit\n"


@pytest.mark.parametrize("change", ["local-head", "remote-head", "remote-dirty"])
def test_worktree_force_preserves_changes_made_during_confirmation(
    builder, existing_worktree, workspace_git, monkeypatch,
    change,
):
    command, source, destination = existing_worktree
    git = workspace_git
    git(source, "commit", "--allow-empty", "-qm", "previewed local commit")
    original_head = git(destination, "rev-parse", "HEAD")

    def respond(_prompt):
        if change == "local-head":
            git(source, "commit", "--allow-empty", "-qm", "new local commit")
        elif change == "remote-head":
            git(destination, "commit", "--allow-empty", "-qm", "new remote commit")
        else:
            (destination / "tracked").write_text("keep remote edit\n")
        return "y"

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", respond)
    args = [*command, "--force"]
    if change == "local-head":
        with pytest.raises(ValueError, match="本机工作树 HEAD 已变化"):
            builder.main(args)
    else:
        assert builder.main(args) != 0
    if change == "remote-head":
        assert git(destination, "log", "-1", "--format=%s") == "new remote commit"
    else:
        assert git(destination, "rev-parse", "HEAD") == original_head
    if change == "remote-dirty":
        assert (destination / "tracked").read_text() == "keep remote edit\n"
    assert not git(destination, "for-each-ref", "refs/ai-infra-dev/worktree-backup/")


@pytest.mark.parametrize(
    "options, error_text",
    [
        (["--worktree", "feature"], "--host"),
        (["--host", "suzhou-one"], "--worktree"),
        (["--host", "localhost", "--worktree", "feature"], "远程 SSH Host"),
        (["--host", "suzhou-one", "--worktree", "../feature"], "工作树目录名"),
        (["--host", "suzhou-one", "--worktree", "feature", "--replace-head", "deadbeef", "cafebabe"], "完整 Git SHA"),
        (["--host", "suzhou-one", "--host", "suzhou-two", "--worktree", "feature",
          "--replace-head", "a" * 40, "b" * 40], "只允许指定一台"),
        (["--host", "suzhou-one", "--worktree", "feature", "--container", "container"], "仅用于 --force 或 --replace-head"),
        (["--host", "suzhou-one", "--worktree", "feature", "--force",
          "--replace-head", "a" * 40, "b" * 40], "not allowed with argument"),
    ],
)
def test_worktree_sync_requires_remote_host_and_directory_name(builder, options, error_text, capsys):
    with pytest.raises(SystemExit) as error:
        builder.main(["repo-update", "vllm-ascend-worktree", *options])
    assert error.value.code == 2
    assert error_text in capsys.readouterr().err


@pytest.fixture
def repo_upstream(monkeypatch, tmp_path, workspace_git):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))

    def create(name):
        git = workspace_git
        origin = tmp_path / f"{name}-origin"
        git(tmp_path, "init", "-q", "--initial-branch=main", str(origin))
        git(origin, "commit", "--allow-empty", "-qm", "first commit")
        git(origin, "config", "uploadpack.allowReachableSHA1InWant", "true")
        git(tmp_path, "config", "--global", f"url.{origin.as_uri()}.insteadOf",
            f"git@github.com:vllm-project/{name}.git")
        return origin

    return create


@pytest.mark.parametrize(
    "origin_url",
    [
        "https://github.com/vllm-project/vllm-ascend.git",
        "ssh://git@github.com/vllm-project/vllm-ascend",
    ],
)
def test_repo_update_ascend_only_skips_vllm(
    builder, workspace_git, repo_upstream, tmp_path, monkeypatch, origin_url,
):
    import ai_infra_dev.dev.repositories as repositories

    monkeypatch.setattr(builder.sys, "version_info", (3, 9, 0))
    monkeypatch.setattr(
        repositories,
        "latest_nightly_commit",
        lambda *a, **kw: pytest.fail("vllm-ascend 单独更新不应查询 nightly 镜像"),
    )
    git = workspace_git
    upstream = repo_upstream("vllm-ascend")
    (tmp_path / "vllm-workspace/vllm").mkdir(parents=True)  # Would fail preflight for all.
    command = ["repo-update", "vllm-ascend"]
    assert builder.main(command) == 0
    checkout = tmp_path / "vllm-ascend-workspace/vllm-ascend"
    git(tmp_path, "config", "--global", "--add", f"url.{upstream.as_uri()}.insteadOf", origin_url)
    git(checkout, "remote", "set-url", "origin", origin_url)
    git(upstream, "commit", "--allow-empty", "-qm", "new main")
    assert builder.main(command) == 0
    assert git(checkout, "rev-parse", "HEAD") == git(upstream, "rev-parse", "HEAD")
    assert git(checkout, "config", "--get", "remote.origin.url") == origin_url
    assert not (checkout.parent / "vllm").exists()


def test_repo_update_all_aligns_vllm_worktree(
    builder, workspace_git, repo_upstream, tmp_path, monkeypatch,
):
    import ai_infra_dev.dev.repositories as repositories

    git = workspace_git
    upstream = repo_upstream("vllm")
    verified = git(upstream, "rev-parse", "HEAD")
    git(upstream, "commit", "--allow-empty", "-qm", "new vllm main")
    ascend_origin = repo_upstream("vllm-ascend")
    nightly_first = git(ascend_origin, "rev-parse", "HEAD")
    version_file = ascend_origin / ".github/vllm-main-verified.commit"
    version_file.parent.mkdir()
    version_file.write_text(verified + "\n")
    git(ascend_origin, "add", ".")
    git(ascend_origin, "commit", "-qm", "pin older vllm")
    nightly_target = [nightly_first]
    calls = []

    def fake_nightly_commit(chip, os_name="openeuler", *, arch=None, **kwargs):
        calls.append((chip, os_name, arch))
        return nightly_target[0]

    monkeypatch.setattr(repositories, "latest_nightly_commit", fake_nightly_commit)
    command = ["repo-update", "vllm-all"]
    assert builder.main(command) == 0
    base = tmp_path / "vllm-workspace/vllm"
    ascend = tmp_path / "vllm-ascend-workspace/vllm-ascend"
    worktree = tmp_path / "vllm-ascend-workspace/vllm"
    assert calls == [("a5", "openeuler", "arm64")]
    assert git(base, "rev-parse", "HEAD") == git(upstream, "rev-parse", "HEAD")
    assert git(worktree, "rev-parse", "HEAD") == verified
    assert git(worktree, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert git(worktree, "rev-parse", "--path-format=absolute", "--git-common-dir") == str(base / ".git")
    assert git(ascend, "branch", "--show-current") == "main"
    assert git(ascend, "rev-parse", "refs/heads/nightly-image") == nightly_first

    git(upstream, "commit", "--allow-empty", "-qm", "advance vllm main again")
    latest = git(upstream, "rev-parse", "HEAD")
    version_file.write_text(latest + "\n")
    git(ascend_origin, "commit", "-qam", "pin latest vllm")
    nightly_second = git(ascend_origin, "rev-parse", "HEAD")
    nightly_target[0] = nightly_second
    assert builder.main(command) == 0
    assert git(base, "rev-parse", "HEAD") == latest
    assert git(worktree, "rev-parse", "HEAD") == latest
    assert git(ascend, "rev-parse", "refs/heads/nightly-image") == nightly_second


def test_repo_update_all_rejects_checked_out_nightly_branch(
    builder, workspace_git, repo_upstream, tmp_path, monkeypatch, capfd,
):
    import ai_infra_dev.dev.repositories as repositories

    git = workspace_git
    upstream = repo_upstream("vllm")
    verified = git(upstream, "rev-parse", "HEAD")
    ascend_origin = repo_upstream("vllm-ascend")
    nightly_first = git(ascend_origin, "rev-parse", "HEAD")
    version_file = ascend_origin / ".github/vllm-main-verified.commit"
    version_file.parent.mkdir()
    version_file.write_text(verified + "\n")
    git(ascend_origin, "add", ".")
    git(ascend_origin, "commit", "-qm", "pin vllm")
    nightly_target = [nightly_first]
    monkeypatch.setattr(repositories, "latest_nightly_commit", lambda *a, **kw: nightly_target[0])
    assert builder.main(["repo-update", "vllm-all"]) == 0

    ascend = tmp_path / "vllm-ascend-workspace/vllm-ascend"
    checked_out = tmp_path / "vllm-ascend-workspace/nightly-wt"
    git(ascend, "worktree", "add", "-q", str(checked_out), "nightly-image")
    git(ascend_origin, "commit", "--allow-empty", "-qm", "advance ascend")
    nightly_target[0] = git(ascend_origin, "rev-parse", "HEAD")
    before_main = git(ascend, "rev-parse", "HEAD")
    capfd.readouterr()
    assert builder.main(["repo-update", "vllm-all"]) != 0
    assert "分支 nightly-image 正在被 worktree 检出" in capfd.readouterr().err
    assert git(ascend, "rev-parse", "HEAD") == before_main
    assert git(ascend, "rev-parse", "refs/heads/nightly-image") == nightly_first


@pytest.fixture
def remote_git_home(tmp_path, monkeypatch):
    from ai_infra_dev.common import remote

    ssh = tmp_path / "ssh2"
    ssh.write_text(
        '#!/bin/bash\n'
        'test "${@: -2:1}" = jiangyinzuo@suzhou-one || exit 81\n'
        'export HOME="$TEST_GIT_REMOTE_HOME"\n'
        'exec "$SHELL" -c "${!#}"\n'
    )
    ssh.chmod(0o755)
    home = tmp_path / "remote HOME"
    home.mkdir()
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("TEST_GIT_REMOTE_HOME", str(home))
    monkeypatch.setattr(remote, "SCRIPTS_DIR", tmp_path)
    return home


@pytest.fixture
def push_workspace(tmp_path, workspace_git, repo_upstream, remote_git_home):
    git = workspace_git
    origin = repo_upstream("vllm-ascend")
    (origin / "tracked").write_text("upstream main\n")
    git(origin, "add", ".")
    git(origin, "commit", "-qm", "shallow tip")
    git(origin, "tag", "-am", "release", "v1.0.0")
    source = tmp_path / "vllm-ascend-workspace/vllm-ascend"
    git(tmp_path, "clone", "-q", "--depth=1", origin.as_uri(), str(source))
    git(source, "switch", "-c", "feature/ascend's-port")
    (source / "tracked").write_text("local feature\n")
    git(source, "commit", "-qam", "local only")
    destination = remote_git_home / "ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend"
    command = ["repo-update", "vllm-ascend", "--host", "suzhou-one"]
    return command, source, origin, remote_git_home, destination


@pytest.mark.parametrize("target", [[], ["--host", "localhost"]])
def test_repo_update_github_flag_requires_remote(builder, capsys, target):
    with pytest.raises(SystemExit) as error:
        builder.main(["repo-update", "vllm-ascend", "--pull-from-github", *target])
    assert error.value.code == 2
    assert "--pull-from-github 需要指定远程 --host" in capsys.readouterr().err


@pytest.mark.parametrize("plain_directory", [False, True])
def test_repo_update_push_requires_ai_infra_dev(builder, push_workspace, capfd, plain_directory):
    command, _, _, home, destination = push_workspace
    if plain_directory:
        (home / "ai-infra-dev").mkdir()
    assert builder.main(command) != 0
    assert "远程 ai-infra-dev Git 仓库不存在或无效" in capfd.readouterr().err
    assert not destination.exists()


def test_repo_update_push_preserves_existing_non_repo(builder, push_workspace, workspace_git, capfd):
    command, _, _, home, destination = push_workspace
    workspace_git(home, "init", "-q", "ai-infra-dev")
    destination.mkdir(parents=True)
    marker = destination / "existing"
    marker.write_text("preserve this directory\n")
    assert builder.main(command) != 0
    assert "远程目标已存在且不是可用的 Git 工作树" in capfd.readouterr().err
    assert list(destination.iterdir()) == [marker]
    assert marker.read_text() == "preserve this directory\n"


@pytest.mark.parametrize("existing_empty_directory", [False, True])
def test_repo_update_pushes_cached_origin_main(
    builder, push_workspace, workspace_git, existing_empty_directory,
):
    git = workspace_git
    command, source, origin, home, destination = push_workspace
    git(home, "init", "-q", "ai-infra-dev")
    if existing_empty_directory:
        destination.mkdir(parents=True)
    (origin / "tracked").write_text("next upstream commit\n")
    git(origin, "commit", "-qam", "advance main")
    assert builder.main(command) == 0
    assert git(destination, "rev-parse", "HEAD") == git(source, "rev-parse", "origin/main")
    assert git(destination, "branch", "--show-current") == "main"
    assert git(destination, "rev-parse", "--is-shallow-repository") == "true"
    assert git(destination, "describe", "--tags") == "v1.0.0"
    assert (destination / "tracked").read_text() == "upstream main\n"

    git(source, "fetch", "origin", "main")
    (source / "tracked").write_text("uncommitted local edit\n")
    assert builder.main(command) == 0
    assert git(destination, "rev-parse", "HEAD") == git(origin, "rev-parse", "HEAD")
    assert (destination / "tracked").read_text() == "next upstream commit\n"


@pytest.mark.parametrize("commit_remote", [False, True])
def test_repo_update_push_preserves_remote_changes(builder, push_workspace, workspace_git, commit_remote):
    git = workspace_git
    command, source, origin, home, destination = push_workspace
    git(home, "init", "-q", "ai-infra-dev")
    assert builder.main(command) == 0
    (destination / "tracked").write_text("remote edit\n")
    if commit_remote:
        git(destination, "commit", "-qam", "remote commit")
    remote_head = git(destination, "rev-parse", "HEAD")
    (origin / "tracked").write_text("upstream edit\n")
    git(origin, "commit", "-qam", "upstream commit")
    git(source, "fetch", "origin", "main")
    assert builder.main(command) != 0
    assert git(destination, "rev-parse", "HEAD") == remote_head
    assert (destination / "tracked").read_text() == "remote edit\n"


@pytest.mark.parametrize("pull_from_github", [False, True])
def test_repo_update_all_aligns_remote_worktree(
    builder, workspace_git, repo_upstream, remote_git_home, monkeypatch, tmp_path, pull_from_github,
):
    import ai_infra_dev.dev.repositories as repositories

    git = workspace_git
    vllm = repo_upstream("vllm")
    pinned = git(vllm, "rev-parse", "HEAD")
    git(vllm, "commit", "--allow-empty", "-qm", "advance vllm main")
    ascend = repo_upstream("vllm-ascend")
    nightly_commit = git(ascend, "rev-parse", "HEAD")
    pin_file = ascend / ".github/vllm-main-verified.commit"
    pin_file.parent.mkdir()
    pin_file.write_text(pinned + "\n")
    git(ascend, "add", ".")
    git(ascend, "commit", "-qm", "pin an older vllm")
    monkeypatch.setattr(repositories, "latest_nightly_commit", lambda *a, **kw: nightly_commit)
    remote_root = remote_git_home / "ai-infra-dev"
    git(remote_git_home, "init", "-q", str(remote_root))
    command = ["repo-update", "vllm-all", "--host", "suzhou-one"]
    if pull_from_github:
        command.append("--pull-from-github")
    else:
        assert builder.main(["repo-update", "vllm-all"]) == 0
        monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "ssh")

    assert builder.main(command) == 0
    base = remote_root / "code/vllm-workspace/vllm"
    remote_ascend = remote_root / "code/vllm-ascend-workspace/vllm-ascend"
    worktree = remote_root / "code/vllm-ascend-workspace/vllm"
    assert git(base, "rev-parse", "HEAD") == git(vllm, "rev-parse", "HEAD")
    assert git(worktree, "rev-parse", "HEAD") == pinned
    assert git(worktree, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert git(worktree, "rev-parse", "--path-format=absolute", "--git-common-dir") == str(base / ".git")
    assert git(remote_ascend, "branch", "--show-current") == "main"
    assert git(remote_ascend, "rev-parse", "refs/heads/nightly-image") == nightly_commit
    if pull_from_github:
        assert not (tmp_path / "vllm-workspace").exists()


def test_repo_update_all_push_requires_local_nightly_commit(
    builder, workspace_git, repo_upstream, remote_git_home, monkeypatch,
):
    import ai_infra_dev.dev.repositories as repositories

    git = workspace_git
    vllm = repo_upstream("vllm")
    pinned = git(vllm, "rev-parse", "HEAD")
    ascend = repo_upstream("vllm-ascend")
    nightly_commit = git(ascend, "rev-parse", "HEAD")
    pin_file = ascend / ".github/vllm-main-verified.commit"
    pin_file.parent.mkdir()
    pin_file.write_text(pinned + "\n")
    git(ascend, "add", ".")
    git(ascend, "commit", "-qm", "pin vllm")
    monkeypatch.setattr(repositories, "latest_nightly_commit", lambda *a, **kw: nightly_commit)
    assert builder.main(["repo-update", "vllm-all"]) == 0

    missing_commit = "a" * 40
    monkeypatch.setattr(repositories, "latest_nightly_commit", lambda *a, **kw: missing_commit)
    with pytest.raises(ValueError, match=f"本机 vLLM-Ascend 缺少 nightly 提交 {missing_commit}"):
        builder.main(["repo-update", "vllm-all", "--host", "suzhou-one"])
