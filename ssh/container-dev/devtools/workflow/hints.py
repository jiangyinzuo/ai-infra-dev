"""面向用户的后续命令；JSON 输出不附加提示。"""

from pathlib import Path
import shlex
import sys
from ssh_common.remote import is_wsl
from ssh_common.config import is_internet_access_host
from ssh_common.terminal import color


def groups(args) -> list:
    host = getattr(args, "host", None)
    hosts = (
        host
        if isinstance(host, list)
        else ([host] if host and host != "localhost" else [])
    )
    remote = ["--host", hosts[0]] if hosts else []
    wsl = is_wsl()
    internet = bool(hosts and is_internet_access_host(hosts[0]))
    target = remote if remote or not wsl else ["--host", "<HOST>"]
    sync_hosts = hosts or ["<HOST>"]
    workflow = [
        ("拉取仓库", ["git-repo", "update", *target]),
    ]
    if internet:
        workflow += [
            ("远端下载工具", ["binaries", "download", *target]),
            ("远端解压工具", ["binaries", "extract", *target]),
        ]
    else:
        workflow += [
            ("下载至本地 WSL" if wsl else "本地下载", ["binaries", "download"]),
            (
                "同步资源",
                [
                    "binaries",
                    "sync",
                    *[word for h in sync_hosts for word in ("--host", h)],
                    "--apply",
                ],
            ),
            ("解压安装", ["binaries", "extract", *target]),
        ]
    if wsl:
        workflow.append(
            (
                "一键执行远端下载和解压" if internet else "一键执行以上四步",
                ["sync-all", *target],
            )
        )
    workflow.append(("检查开发环境", ["checkhealth", *target]))
    container = [
        ("创建容器", ["containers", "create", *target]),
        ("查看容器和映射", ["containers", "ls", *target]),
        ("删除容器或清理映射", ["containers", "delete", *target]),
    ]
    images = [("查看镜像", ["images", "ls", *target])]
    if wsl:
        images.append(
            (
                "上传并导入镜像",
                ["images", "upload", *target, "--archive", "<LOCAL_ARCHIVE>"],
            )
        )
    model = [("发现模型", ["models", "discovery", *target])]
    if wsl:
        model.append(
            (
                "拉取服务器模型",
                ["models", "fetch", *target, "--output", str(Path.home() / "models")],
            )
        )
        model.append(
            (
                "上传模型",
                [
                    "models",
                    "upload",
                    *target,
                    "--model",
                    str(Path.home() / "models/<MODEL>"),
                ],
            )
        )
    return [
        ("Workflow", workflow),
        ("Containers", container),
        ("Images", images),
        ("Model", model),
    ]


def suggestions(args) -> list:
    return [row for _, rows in groups(args) for row in rows]


def show(args) -> None:
    if getattr(args, "command", None) == "checkhealth":
        return
    if getattr(args, "no_hints", False) or getattr(args, "json", False):
        return
    stream = sys.stderr
    cli = Path(__file__).resolve().parents[1] / "cli.py"
    print("\n" + color("接下来可以…", "1;35", stream), file=stream)
    host = getattr(args, "host", None)
    if isinstance(host, list) and len(host) > 1:
        print(f"  单主机操作以 {host[0]} 为例；同步保留全部主机。", file=stream)
    for title, rows in groups(args):
        print("  " + color(title, "1;35", stream), file=stream)
        for label, command in rows:
            line = shlex.join(["python3", str(cli), *command])
            if command[0] == "sync-all":
                print("    " + color(f"★ {label}  {line}", "1;93", stream), file=stream)
            else:
                print(
                    "    {}  {}".format(color(label, "36", stream), line), file=stream
                )
    if getattr(args, "command", None) != "containers":
        return
    show_dev(args, resource="vllm-ascend")


def show_dev(args, *, resource=None):
    stream = sys.stderr
    host = getattr(args, "host", None)
    dev = Path(__file__).resolve().parents[4] / "code/dev"
    selected_host = host[0] if isinstance(host, list) and host else host
    connection = []
    if is_wsl() or (selected_host and selected_host != "localhost"):
        name = (
            getattr(args, "container", None) or getattr(args, "name", None)
            if getattr(args, "container_action", "create") == "create"
            else None
        )
        connection = [
            "--host",
            selected_host or "<HOST>",
            "--container",
            name or "<CONTAINER>",
        ]
    config = "qwen3.5-0.8b.py"
    resource = resource or getattr(args, "resource", None)
    resource = resource if resource in ("vllm", "vllm-ascend") else "vllm-ascend"
    title = "vLLM GPU Dev" if resource == "vllm" else "vLLM Ascend Dev"
    print("  " + color(title, "1;35", stream), file=stream)
    install_commands = {
        "vllm": [("安装 vllm", ["vllm", "install"])],
        "vllm-ascend": [
            ("安装 vllm-ascend", ["vllm-ascend", "install"]),
            ("编译算子并安装 vllm-ascend", ["vllm-ascend", "install", "--compile-ops"]),
        ],
    }
    for label, arguments in [
        ("安装 vLLM 开发工具", ["vllm-dev", "install"]),
        *install_commands[resource],
        ("启动服务", [resource, "serve", "--script", config]),
        ("服务状态", [resource, "serve", "status"]),
        ("查看日志", [resource, "serve", "show-log"]),
        ("停止服务", [resource, "serve", "stop"]),
    ]:
        line = shlex.join(["python3", str(dev), *arguments, *connection])
        print("    {}  {}".format(color(label, "36", stream), line), file=stream)
