# WSL 网络连接与代理说明

本目录所有主机分组（`suzhou*`、`lianqiuhu*`、`xiaoqiaoling*`、`hidevlab*`）统一通过 WSL 的 `/usr/bin/ssh` 连接，不再依赖 Windows OpenSSH（`ssh.exe`）或 Windows 侧 `.ssh/config`。

## WSL 网络模式

依赖 **WSL 默认 NAT 网络模式**（`wslinfo --networking-mode` 返回 `nat`，不要在 `.wslconfig` 启用 `networkingMode=mirrored`）：

```text
WSL /usr/bin/ssh
  └─> vEthernet (WSL) [Windows Hyper-V NAT + 路由表]
        ├─ 80.0.0.0/7   ──> usg0  (suzhou*)
        ├─ 141.0.0.0/8  ──> usg1  (lianqiuhu*)
        └─ 0.0.0.0/0    ──> 默认网卡 (xiaoqiaoling* / hidevlab*)
```

WSL 内核只需把出站包发给默认网关，Windows 宿主机按目标网段自动选路并完成 SNAT，因此 WSL 中无需 `-b` 绑定网卡地址，也无需区分 Windows/WSL 两套 SSH 密钥与配置。

## `~/.ssh/config` 示例

所有托管主机统一写入 WSL 的 `~/.ssh/config`：

```sshconfig
IgnoreUnknown Password,BMCHost

Host suzhou-a3-xx
    HostName 80.5.9.xx
    User root
    Password xxxxx

Host xiaoqiaoling-a3-xx
    HostName 10.246.63.xx
    User root
    Password xxxxx

Host lianqiuhu-a5-xx
    HostName 141.61.141.xx
    User root
    Password xxxxx

Host hidevlab-xx
    HostName 10.x.x.x
    User root
    Password xxxxx
```

## `ssh2` 会话环境与代理

[scripts/ssh2](../../scripts/ssh2)（可把 `~/ai-infra-dev/scripts` 加入 `PATH` 直接敲 `ssh2`）固定调用 `/usr/bin/ssh`，按 `ai_infra_dev/common/config.py` 中的 `HOST_GROUPS` 与 `INTERNET_ACCESS_GROUPS` 决定代理策略：

- `suzhou*`、`lianqiuhu*`、`xiaoqiaoling*`：透传 WSL 中的 `DEVTOOLS_HTTP_PROXY`，非空时统一覆盖远端六个大小写 HTTP/HTTPS/ALL 代理变量；未设置时透传已有代理变量。
- `hidevlab*`：直连外网，自动屏蔽会话代理环境变量。
- 其余已设置的 API Key 与工具配置（见 `HOST_ENV_KEYS`）按需透传，未设置的不覆盖远端值；SFTP、仅转发（`-N`）及配置查询（`-G`）不注入环境。

> `DEVTOOLS_HTTP_PROXY` 的端口和域名偶尔会变化（例如 `8080` / `8888`）。

## 远端 GitHub SSH 代理与排查

对非直连主机，`createuser` 会在远端 `~/.ssh/config` 部署 `github.com -> ssh.github.com:443`，通过 `~/.ssh/github-proxy.py` 读取 `DEVTOOLS_HTTP_PROXY` 走 HTTP CONNECT（优先 `ncat`，无 `ncat` 时回退到随 `createuser` / `binaries install-socat` 部署的静态 `~/.ssh/socat`）。支持 URL 编码的用户名和密码；认证信息可能出现在进程参数中，请勿分享调试输出。

排查代理连通性（可直接从 WSL 指定 `--host`，或在远端服务器本机执行）：

```bash
python3 ~/ai-infra-dev proxy-test --host HOST
```
