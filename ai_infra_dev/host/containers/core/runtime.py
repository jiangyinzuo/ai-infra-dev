"""容器命令共用的宿主机检查、Docker 列表与 bindfs 映射输出。"""

import json

from ai_infra_dev.common.container import is_container
from ai_infra_dev.common.remote import is_wsl
from ai_infra_dev.common.terminal import run, title


def require_host() -> None:
    if is_wsl():
        raise ValueError("不能在 WSL 本机创建容器，请通过 --host 指定服务器")
    if is_container():
        raise ValueError("不能在容器内创建容器，请在服务器宿主机执行")


def containers() -> list:
    ids = run("docker", "ps", "-aq", capture_output=True, text=True).stdout.split()
    if not ids:
        return []
    return json.loads(
        run("docker", "inspect", *ids, capture_output=True, text=True).stdout
    )


def print_mappings(rows: list) -> None:
    print(title("bindfs 映射："))
    if not rows:
        print("  无")
    for row in rows:
        status = (
            "可清理"
            if row["cleanup_allowed"]
            else "保留：" + (",".join(row["containers"]) or "无法验证")
        )
        print(
            "  {} -> {} | {} | 源目录{} | {}".format(
                row["source"],
                row["target"],
                "已挂载" if row["mounted"] else "未挂载",
                "存在" if row["source_exists"] else "已删除",
                status,
            )
        )
