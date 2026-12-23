"""
WSL 与远程服务器共用的配置，不得存储密钥值
"""

from dataclasses import dataclass
import os
from pathlib import Path

"""
hidevlab服务器：
参数面通，ping不通也不影响，部署PD分离时需要配置UBoE，在脚本加上：
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}
参考链接：https://wiki.huawei.com/domains/181518/wiki/391688/WIKI2026070111687428
"""
HOST_GROUPS = {
    "suzhou": "windows",
    "xiaoqiaoling": "wsl",
    "lianqiuhu": "wsl",
    "hidevlab": "wsl",
}
INTERNET_ACCESS_GROUPS = frozenset({"hidevlab"})


def is_internet_access_host(host):
    return any(host.startswith(group) for group in INTERNET_ACCESS_GROUPS)


SSH_ROUTES = {
    "suzhou": ("/mnt/c/Windows/System32/OpenSSH/ssh.exe", "USG0_IP"),
    "lianqiuhu": ("/usr/bin/ssh", None),
    "xiaoqiaoling": ("/usr/bin/ssh", None),
    "hidevlab": ("/usr/bin/ssh", None),
}


@dataclass(frozen=True)
class SSHSource:
    config: str
    ssh_config: str
    public_key: str
    password_method: str


SSH_SOURCES = {
    "windows": SSHSource(
        "${WINDOWS_SSH_CONFIG}",
        "${WINDOWS_SSH_CONFIG_NATIVE}",
        "${WINDOWS_SSH_HOME}/id_ed25519.pub",
        "windows-askpass",
    ),
    "wsl": SSHSource(
        "~/.ssh/config", "~/.ssh/config", "${WSL_SSH_HOME}/id_ed25519.pub", "sshpass"
    ),
}

# 宿主机 SSH 登录用户与容器内执行用户分别配置。
REMOTE_USER = "jiangyinzuo"
USER_IN_CONTAINER = "root"
CONTAINER_DEV_DIR = Path(__file__).resolve().parents[1] / "container-dev"
REMOTE_CONTAINER_DEV_DIR = "~/ai-infra-dev/ssh/container-dev"
REMOTE_DEVTOOLS_DATA_DIR = f"{REMOTE_CONTAINER_DEV_DIR}/devtools"
NVIM_PLUGIN_EXCLUDES = frozenset(
    {
        "blackjack.nvim",
        "fscreen.nvim",
        "mo.nvim",
        "snake.nvim",
        "tetris.nvim",
        "wezterm.nvim",
    }
)
PROXY_ENV_KEYS = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
)
NO_PROXY_ENV_KEYS = (
    "no_proxy",
    "NO_PROXY",
)
SESSION_PROXY_ENV_KEYS = (
    "DEVTOOLS_HTTP_PROXY",
    *PROXY_ENV_KEYS,
)

HOST_ENV_DEFAULTS = {"NODE_TLS_REJECT_UNAUTHORIZED": "0"}
HOST_ENV_KEYS = (
    "USG_IP",
    *SESSION_PROXY_ENV_KEYS,
    "SUDOCODE_API_KEY",
    "TOTOKENS_GEMINI_API_KEY",
    "TOTOKENS_OPENAI_API_KEY",
    "LINGSUAN_GEMINI_API_KEY",
    "LINGSUAN_OPENAI_API_KEY",
    "OPENAI_API_KEY",
    "HINDSIGHT_API_TOKEN",
    "OPENAI_BASE_URL",
    "OPENROUTER_API_KEY",
    "GO111MODULE",
    "GOPROXY",
    "GONOSUMDB",
    *HOST_ENV_DEFAULTS,
)
# 代理属于易变的会话配置，不固化到容器 .Config.Env 中，避免代理端口或地址变化后旧容器失效。
# SoC 由服务器宿主机决定，不能从 WSL 经 SSH 覆盖。
CONTAINER_ENV_KEYS = (
    *(key for key in HOST_ENV_KEYS if key not in SESSION_PROXY_ENV_KEYS),
    # NOTE: 该变量仅用于交互式 Bash 提示符，不得用于脚本判断逻辑。
    # 因为用户可能直接用ssh直连服务器，此时该环境变量不存在
    "SSH_HOSTNAME_ALIAS",
    "SOC_VERSION",
)
ARM64_TOOL_PLATFORM = "openeuler24.03-lts-aarch64"
TOOL_PLATFORMS = {
    ("openeuler", "aarch64"): ARM64_TOOL_PLATFORM,
    ("openeuler", "arm64"): ARM64_TOOL_PLATFORM,
}
NPU_PLATFORMS = ("a2", "a3", "a5")


def devtools_data_root() -> Path:
    override = os.environ.get("DEVTOOLS_DATA_DIR")
    if not override:
        return CONTAINER_DEV_DIR / "devtools"
    data_root = Path(override).expanduser()
    if not data_root.is_absolute():
        raise ValueError("DEVTOOLS_DATA_DIR 必须是绝对路径")
    return data_root
