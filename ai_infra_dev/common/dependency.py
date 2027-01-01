"""Remote prerequisites shared by the Python command-line tools."""

from argparse import ArgumentParser
from enum import Flag, auto
from typing import Callable


class DependencyWhenExecuteOnRemote(Flag):
    NONE = 0
    CAN_NOT_EXECUTE_ON_REMOTE = auto()
    REMOTE_HAS_AI_INFRA_DEV = auto()
    REMOTE_HAS_INTERNET = auto()
    REMOTE_NEED_YUM = auto()
    REMOTE_NEED_PIP_INSTALL_DEPENDENCIES = auto()  # pip --no-deps 不算
    REMOTE_HAS_VLLM_ASCEND = auto()

    @property
    def can_execute_on_remote(self) -> bool:
        return DependencyWhenExecuteOnRemote.CAN_NOT_EXECUTE_ON_REMOTE not in self

    def format_help(self) -> str:
        if not self.can_execute_on_remote:
            return "can not execute on remote"
        labels = "、".join(label for flag, label in _LABELS if flag in self)
        return f"远端额外依赖：{labels or '无'}"

    def add_parser(
        self, subparsers, name: str, *, summary: str, **kwargs
    ) -> ArgumentParser:
        remote_help = self.format_help()
        parser = subparsers.add_parser(name, help=f"{summary}。{remote_help}", **kwargs)
        parser.set_defaults(remote_dependencies=self)
        parser.epilog = f"{remote_help}。{parser.epilog}" if parser.epilog else remote_help
        return parser

    def prepare_command(
        self, host: str, command: str, check_repository: Callable[[str, str], str]
    ) -> str:
        if DependencyWhenExecuteOnRemote.REMOTE_HAS_AI_INFRA_DEV in self:
            return check_repository(host, command)
        return command


_LABELS = (
    (DependencyWhenExecuteOnRemote.REMOTE_HAS_AI_INFRA_DEV, "ai-infra-dev（与本地同一提交）"),
    (DependencyWhenExecuteOnRemote.REMOTE_HAS_VLLM_ASCEND, "vLLM-Ascend 主仓"),
    (DependencyWhenExecuteOnRemote.REMOTE_HAS_INTERNET, "外网"),
    (DependencyWhenExecuteOnRemote.REMOTE_NEED_YUM, "yum"),
    (DependencyWhenExecuteOnRemote.REMOTE_NEED_PIP_INSTALL_DEPENDENCIES, "pip 从外网下载第三方依赖"),
)
