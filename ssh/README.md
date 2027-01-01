# SSH连接相关脚本

以下命令均在当前 `ssh/` 目录执行。

## Install Dependencies

本目录脚本使用 Python 3.9+；请确保 `python3 --version` 满足要求。

```bash
python3 -m pip install -r requirements-wsl.txt
uv tool install --force --with ansible ansible-core
sudo apt install sshpass
```

## 网络连接与 `ssh2`

所有主机组统一通过 WSL 的 `/usr/bin/ssh` 和 `~/.ssh/config` 连接（依赖 WSL 默认 NAT 模式由 Windows 宿主机按网段路由），不再依赖 Windows SSH。详见 [网络连接与代理说明](network.md)。

```bash
./ssh2 suzhou-a3-130
./ssh2 lianqiuhu-950pr-193 'curl -k -I https://github.com'
./ssh2 xiaoqiaoling-a3-24
./ssh2 hidevlab-1
```

### 共享配置

`ai_infra_dev/common/config.py` 统一维护主机分组、远端用户、平台和环境变量名单。组名加 `*` 匹配主机；所有组通过 `ssh2` 连接。

SSH argv 统一由 `ai_infra_dev.common.remote.ssh_arguments()` 构造，rsync 传输入口复用 `ai_infra_dev.common.transfer.rsync_command()`；调用方仍决定传输权限、部分文件策略和进程执行方式。Docker exec 参数由 `ai_infra_dev.common.container_command.container_exec()` 统一构造。

## 模型发现与容器开发环境

容器、镜像、模型、仓库同步与运行期二进制（`bindfs`、`socat`）已收编进顶层 CLI `python3 ~/ai-infra-dev`：

```bash
python3 ~/ai-infra-dev sync-all --host HOST
python3 ~/ai-infra-dev repo-update dev-env --host HOST
python3 ~/ai-infra-dev models discovery --host HOST --json
python3 ~/ai-infra-dev containers ls --host HOST
```

普通远程操作要求两端 `ai-infra-dev` 的 HEAD 一致，版本有差异时先运行 `repo-update dev-env --host HOST`，再重试。手动排查 NFS 挂载可参考 [nfs.md](nfs.md)。

## machine-info: 查看机器基本情况

`machine-info/machines-output.md` 保存本次报告，`machine-info/machines-output.csv` 按 Host 更新 `OS,Arch,NPUPlatform,HDKVersion`，保留未查询或采集失败的数据。旧三列或四列 CSV 会自动升级。

`sudo -n npu-smi info -t board -i 0` 查询第 0 张 NPU。`NPUPlatform` 根据 `PCI Device ID` 或 `Device ID` 判断，`0xD803` 为 `a3`、`0xD802` 为 `a2`、`0xD80A` 为 `a5`，其他为 `unknown`。`HDKVersion` 取同次查询的 `Software Version`，版本不可用时保留 CSV 中已有的值，无历史值则留空。查询需要免密 sudo，缺少 npu-smi 不算采集错误。

## npu-top: 查看npu使用率

```bash
python3 npu-top/ query --group suzhou --host-glob '*-130'
python3 npu-top/ query --group xiaoqiaoling --containers
python3 npu-top/ query --group hidevlab --containers
# -f、--limit、--become 等参数直接传给 Ansible
python3 npu-top/ query --group lianqiuhu -f 20
# 自定义 inventory
python3 npu-top/ query -i /path/to/inventory --containers
```

## BMC管理：bmc.py

主机的 `BMCHost` 指向独立的 BMC `Host` 段。文件开头的 `IgnoreUnknown` 需包含 `Password,BMCHost`，让 OpenSSH 接受这两个自定义字段。

```sshconfig
IgnoreUnknown Password,BMCHost
Host lianqiuhu-a5-xx
    HostName 192.0.2.10
    User root
    BMCHost bmc-lianqiuhu-a5-xx

Host bmc-lianqiuhu-a5-xx
    HostName 192.0.2.20
    User Administrator
    Password example-password
```

`python3 bmc.py lianqiuhu-a5-xx status` 和 `python3 bmc.py bmc-lianqiuhu-a5-xx status` 都会读取 BMC 段的账号。`--user` 可覆盖 `User`。密码依次取 `--password`、`BMC_PASSWORD`、BMC 段的 `Password`，最后交互输入。

`reset --wait-ssh` 默认等待带 `BMCHost` 的服务器别名。直接指定 BMC 别名或地址时，使用 `reset --wait-ssh lianqiuhu-a5-xx`。

## createuser: 批量创建用户
