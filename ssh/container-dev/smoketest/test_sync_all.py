from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "devtools"))
from cli import build_parser
from workflow import sync_all, binaries


@pytest.mark.parametrize("flags", [[], ["--prune", "--pull-from-github"]])
@pytest.mark.parametrize("fail", [None, 0, 1, 2, 3])
def test_order_local_download_and_stop_on_failure(monkeypatch, fail, flags):
    monkeypatch.setattr(sync_all, "is_wsl", lambda: True)
    calls = []

    def step(index):
        def execute(args):
            calls.append((index, args))
            return 23 if index == fail else 0

        return execute

    def update(checkouts, host, *, pull_from_github, **_):
        assert host == "suzhou-one"
        assert pull_from_github == ("--pull-from-github" in flags)
        return step(0)(checkouts)

    monkeypatch.setattr(sync_all.update_git_repo, "update_repositories", update)

    def binary(args):
        return step(1 if args.binaries_action == "download" else 3)(args)

    monkeypatch.setattr(binaries, "execute", binary)
    monkeypatch.setattr(sync_all.sync, "execute", step(2))
    args = build_parser().parse_args(
        ["sync-all", "--host", "suzhou-one", "--jobs", "3", *flags]
    )
    assert sync_all.execute(args) == (0 if fail is None else 23)
    assert [i for i, _ in calls] == list(range(4 if fail is None else fail + 1))
    assert [repo.path.as_posix() for repo in calls[0][1]] == [
        "ai-infra-dev",
        "vimrc",
        "ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend",
    ]
    if len(calls) > 1:
        assert calls[1][1].host is None
        assert calls[1][1].jobs == 3
        assert calls[1][1].prune == bool(flags)
    if len(calls) > 2:
        assert calls[2][1].apply and calls[2][1].host == ["suzhou-one"]
        assert calls[2][1].prune == bool(flags)


def test_sync_all_rejects_server_before_actions(monkeypatch):
    monkeypatch.setattr(sync_all, "is_wsl", lambda: False)
    args = build_parser().parse_args(["sync-all", "--host", "suzhou-one"])
    with pytest.raises(ValueError, match="WSL"):
        sync_all.execute(args)
