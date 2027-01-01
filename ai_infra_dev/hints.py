"""面向用户的后续命令；JSON 输出不附加提示。"""

from pathlib import Path
import shlex
import sys
from ai_infra_dev.common.remote import REPO_ROOT, devtools_command, is_wsl
from ai_infra_dev.common.terminal import color


def groups(args) -> list:
    host = getattr(args, "host", None)
    hosts = (
        host
        if isinstance(host, list)
        else ([host] if host and host != "localhost" else [])
    )
    remote = ["--host", hosts[0]] if hosts else []
    wsl = is_wsl()
    target = remote if remote or not wsl else ["--host", "<HOST>"]
    workflow = [
        ("更新开发环境仓库", ["repo-update", "dev-env", *target]),
        ("下载本机运行期二进制", ["binaries", "download"]),
        ("安装远端 bindfs", ["binaries", "install-bindfs", *target]),
        ("安装远端 socat", ["binaries", "install-socat", *target]),
    ]
    if wsl:
        workflow.append(("一键同步仓库与运行期二进制", ["sync-all", *target]))
    workflow.append(("检查开发环境", ["checkhealth", *target]))
    container = [
        ("创建容器", ["containers", "create", *target]),
        ("查看容器和映射", ["containers", "ls", *target]),
        ("进入容器（打印命令并透传代理）", ["containers", "exec", *target]),
        ("删除容器或清理映射", ["containers", "delete", *target]),
    ]
    images = [
        ("下载当前平台日构建镜像", ["images", "download", *target]),
        ("查看镜像", ["images", "ls", *target]),
    ]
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


def container_exec_proxy_hint(args) -> str:
    container = (
        getattr(args, "created_container", None)
        if getattr(args, "command", None) == "containers"
        and getattr(args, "container_action", None) == "create"
        else None
    )
    target = shlex.quote(container) if container else "<container>"
    return (
        "docker exec -e DEVTOOLS_HTTP_PROXY= -e http_proxy -e https_proxy"
        + " -e all_proxy= -e HTTP_PROXY -e HTTPS_PROXY -e ALL_PROXY="
        + f" -it {target} bash"
    )


def show(args) -> None:
    command = getattr(args, "command", None)
    if command in (
        "checkhealth",
        "experiment",
        "aisbench",
        "proxy-test",
        "bmc",
        "npu-top",
        "machine-info",
        "createuser",
    ):
        return
    if command == "containers" and getattr(args, "container_action", None) == "exec":
        return
    if getattr(args, "no_hints", False) or getattr(args, "json", False):
        return
    if command in ("vllm", "vllm-ascend", "vllm-dev"):
        show_dev(args)
        return
    stream = sys.stderr
    print("\n" + color("接下来可以…", "1;35", stream), file=stream)
    host = getattr(args, "host", None)
    if isinstance(host, list) and len(host) > 1:
        print(f"  单主机操作以 {host[0]} 为例；同步保留全部主机。", file=stream)
    for title, rows in groups(args):
        print("  " + color(title, "1;35", stream), file=stream)
        for label, command in rows:
            line = shlex.join(devtools_command(*command))
            if command[0] == "sync-all":
                print("    " + color(f"★ {label}  {line}", "1;93", stream), file=stream)
            else:
                print(
                    "    {}  {}".format(color(label, "36", stream), line), file=stream
                )
        if title == "Containers":
            print(
                "    {}  {}".format(
                    color("手敲进入容器（透传宿主机代理）", "36", stream),
                    container_exec_proxy_hint(args),
                ),
                file=stream,
            )
    if getattr(args, "command", None) != "containers":
        return
    show_dev(args, resource="vllm-ascend")


def show_dev(args, *, resource=None):
    stream = sys.stderr
    host = getattr(args, "host", None)
    configs = REPO_ROOT / "ai_infra_dev/configs"
    selected_host = host[0] if isinstance(host, list) and host else host
    connection = []
    if is_wsl() or (selected_host and selected_host != "localhost"):
        name = (
            getattr(args, "container", None) or getattr(args, "created_container", None)
            if getattr(args, "container_action", "create") == "create"
            else None
        )
        connection = [
            "--host",
            selected_host or "<HOST>",
            "--container",
            name or "<CONTAINER>",
        ]
    config = getattr(args, "config", None)
    recipe = ["--config", str(config)] if config is not None else []
    resource = resource or getattr(args, "resource", None)
    resource = resource if resource in ("vllm", "vllm-ascend") else "vllm-ascend"
    default_recipe = {
        "vllm": configs / "vllm/single/deepseek-v3.2-hisparse.pkl",
        "vllm-ascend": configs / "vllm-ascend/single/glm53-w4a4c8-mxfp4-tp8.pkl",
    }[resource]
    launch_source = recipe or ["--config", str(default_recipe)]
    title = "vLLM GPU Dev" if resource == "vllm" else "vLLM Ascend Dev"
    print("  " + color(title, "1;35", stream), file=stream)
    if getattr(args, "command", None) == "containers":
        target = (
            selected_host
            if selected_host and selected_host != "localhost"
            else "<HOST>"
        )
        sync = shlex.join(
            devtools_command(
                "repo-update", "vllm-ascend-worktree", "--host", target, "--worktree", "<NAME>"
            )
        )
        print(
            f"    {color('同步 vLLM-Ascend 工作树', '36', stream)}  {sync}", file=stream
        )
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
        ("启动服务", [resource, "serve", *launch_source]),
        ("服务状态", [resource, "serve", "status", *recipe]),
        ("查看日志", [resource, "serve", "show-log", *recipe]),
        ("停止服务", [resource, "serve", "stop", *recipe]),
    ]:
        line = shlex.join(devtools_command(*arguments, *connection))
        print("    {}  {}".format(color(label, "36", stream), line), file=stream)
