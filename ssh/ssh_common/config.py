"""WSL 与服务器共用的配置；不存储密钥值。"""

from dataclasses import dataclass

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
REMOTE_DIR = "~/ai-infra-dev/ssh/container-dev/devtools"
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
HOST_ENV_DEFAULTS = {"NODE_TLS_REJECT_UNAUTHORIZED": "0"}
HOST_ENV_KEYS = (
    "USG_IP",
    "DEVTOOLS_HTTP_PROXY",
    *PROXY_ENV_KEYS,
    "SUDOCODE_API_KEY",
    "LINGSUAN_API_KEY",
    "OPENAI_API_KEY",
    "HINDSIGHT_API_TOKEN",
    "OPENAI_BASE_URL",
    "OPENROUTER_API_KEY",
    "GO111MODULE",
    "GOPROXY",
    "GONOSUMDB",
    *HOST_ENV_DEFAULTS,
)
# SoC 由服务器宿主机决定，不能从 WSL 经 SSH 覆盖。
CONTAINER_ENV_KEYS = (
    *HOST_ENV_KEYS,
    # NOTE: 该变量仅用于交互式 Bash 提示符，不得用于脚本判断逻辑。
    # 因为用户可能直接用ssh直连服务器，此时该环境变量不存在
    "SSH_HOSTNAME_ALIAS",
    "SOC_VERSION",
)
TOOL_PLATFORMS = {
    ("openeuler", "aarch64"): "openeuler24.03-lts-aarch64",
    ("openeuler", "arm64"): "openeuler24.03-lts-aarch64",
}
NPU_PLATFORMS = ("a2", "a3", "a5")
