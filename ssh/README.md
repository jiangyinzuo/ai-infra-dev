# SSH连接相关脚本

以下命令均在当前 `ssh/` 目录执行。

## Install Dependencies

本目录脚本使用 Python 3.9+；请确保 `python3 --version` 满足要求。

```bash
python3 -m pip install -r requirements-wsl.txt
uv tool install --force --with ansible ansible-core
sudo apt install sshpass
```

## sshconfig示例

`$HOME/.ssh/config`
```sshconfig
IgnoreUnknown Password,BMCHost
Host xiaoqiaoling-a3-xx
    Hostname 10.246.63.xx
    User root
    PassWord xxxxx
Host lianqiuhu-950pr-xx
    HostName 141.61.41.xx
    User root
    PassWord  xxxxx
Host lianqiuhu-950dt-xx
    HostName 141.61.141.xx
    User root
    PassWord  xxxxx
Host github.com
    HostName ssh.github.com
    Port 443
    User git
    ProxyCommand ncat --proxy 172.23.125.152:3128 --proxy-type http %h %p
```

`/mnt/c/.../.ssh/config`
```sshconfig
IgnoreUnknown Password
Host suzhou-a3-xx
    HostName 80.5.9.xx
    User root
    PassWord  xxxxx
Host suzhou-a3-xx
    HostName 80.5.17.xx
    User root
    PassWord  xxxxx
```

## ssh连接基础脚本

### ssh2

Python 3.9+ 入口，按 Host 前缀选择客户端，配置维护在 `ssh_common/config.py`：
- `suzhou*`：Windows SSH，绑定 `$USG0_IP`。
- `lianqiuhu*` 使用 WSL 的 `/usr/bin/ssh`，读取 `~/.ssh/config`。
- `xiaoqiaoling*`：WSL `/usr/bin/ssh`，不绑定网卡。
- `hidevlab*`：WSL `/usr/bin/ssh`，不绑定网卡。

```bash
./ssh2 suzhou-a3-130
./ssh2 lianqiuhu-950pr-193 'curl -k -I https://github.com'
./ssh2 xiaoqiaoling-a3-24
./ssh2 hidevlab-1
```

`suzhou*` 保留 `USG_IP`，并使用 `http://<USG_IP>:3128` 作为代理。
`lianqiuhu*` 和 `xiaoqiaoling*` 共用 WSL 上的 `DEVTOOLS_HTTP_PROXY`。
`ssh2` 将选中的值通过同名会话变量传入远端。代理非空时统一覆盖六个大小写 HTTP/HTTPS/ALL 代理变量，未设置时仍透传已有代理变量。
`hidevlab*` 直连。

已设置的 `SUDOCODE_API_KEY`、`OPENAI_API_KEY` 会传入远端，未设置的不覆盖远端值。SFTP、仅转发及配置查询不注入环境。

GitHub SSH 通过 createuser 部署的 `~/.ssh/config` 和 Python 代理读取 `DEVTOOLS_HTTP_PROXY`，支持 URL 编码的用户名和密码；远端需 ncat，首次克隆前需完成 createuser 配置。认证信息可能出现在进程参数中，请勿分享相关调试输出。

> DEVTOOLS_HTTP_PROXY环境变量的端口可能会变，有时候是8888，有时候是8080

### 共享配置

`ssh_common/config.py` 统一维护主机分组、Windows/WSL SSH 路由、配置路径、公钥、远端用户、平台和环境变量名单。组名加 `*` 匹配主机；所有组通过 `ssh2` 连接。

SSH argv 统一由 `ssh_common.remote.ssh_arguments()` 构造，rsync 传输入口复用 `ssh_common.transfer.rsync_command()`；调用方仍决定传输权限、部分文件策略和进程执行方式。bindfs 查询与额度修复共用身份识别，提权修复保持严格读取及源/目标匹配。workspace dev 的 Docker exec 参数由 `dev/container_command.py` 统一构造，不改变服务环境或生命周期。

## NFS 检查与恢复

手动排查可参考 [用 Linux 命令检查、恢复和测速 /mnt/share](nfs.md)，其中记录了两台 hidevlab 宿主机重启后的挂载日志。

默认检查 `/mnt/share`。省略 `--host` 时在本机执行，重复指定时依次检查各台机器。任一目标失败会返回非零状态。

```bash
python3 nfs.py check --host hidevlab-3-51 --host hidevlab-4-52
python3 nfs.py mount --host hidevlab-3-51 --host hidevlab-4-52
```

`check` 用 `findmnt -M` 检查挂载点、NFS 类型和来源，并试读目录。可用 `--mount-point /mnt/weight` 指定其他挂载点，或用 `--container NAME` 检查运行中的容器。容器里没有 `/etc/fstab` 时，检查以容器实际挂载表为准。

`mount` 使用每台宿主机自己的 `/etc/fstab`。共享已挂载时只做检查。未挂载时，脚本核对空目录与 systemd 挂载源，执行 `sudo -n systemctl start mnt-share.mount`（单元名按路径生成），再检查实际挂载。它不会修改 fstab、卸载已有共享或重启容器。容器若使用私有的 `/mnt` 绑定挂载，建议先恢复宿主机共享再启动容器。

给 `check` 加上 `--speed-test` 可在目标机只读测速，参数接受共享内的文件或模型目录。选目录时按文件名排序读取第一个 `.safetensors` 分片。

```bash
python3 nfs.py check --host hidevlab-3-51 --host hidevlab-4-52 \
  --speed-test /mnt/share/weight/GLM-5.3-w4a4c8-mxfp4 --read-mib 256
```

默认单线程用 `O_DIRECT` 顺序读取至多 256 MiB，输出打开文件到读完首块的延迟和平均吞吐量。计时在读取端进行，SSH 只传回结果。可加 `--buffered` 使用普通读取，此时可能命中客户端页缓存。两种模式都可能命中存储端缓存，结果仅反映该次文件读取。

## 模型发现

使用 `python3 container-dev models discovery --host HOST --json`，参见 [容器开发工具](container-dev/README.md)。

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

## container-dev: 初始化容器开发环境

运行 `python3 ./container-dev git-repo update --host HOST`，先从本机缓存的 `origin` 主线推送开发仓库，再同步资源。加 `--pull-from-github` 时由目标机从 GitHub 拉取。省略 `--host` 时更新本机。两端资源均默认保存在仓库的 `container-dev/devtools/` 目录。普通远程操作要求两端 `ai-infra-dev` 的 HEAD 一致，版本有差异时先更新，再重试。参见[开发环境说明](container-dev/README.md)。
