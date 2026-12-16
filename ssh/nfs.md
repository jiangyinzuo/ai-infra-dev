# 用 Linux 命令排查和恢复 /mnt/share

2026 年 12 月 16 日，两台 hidevlab 宿主机重启后，实验预检找不到模型目录。两台机器都保留了 `/etc/fstab` 配置，开机挂载却超时了。后来分别启动已有的 `mnt-share.mount`，共享盘恢复。

以下命令在**各自的宿主机**上用 Bash 执行。预检命令来自实验的 `host-prepare.log`，查日志和恢复挂载的命令可在宿主机的 sudo 日志中核对。其余只读检查和测速在恢复后实测过。

| 宿主机 | 本机 /mnt/share 对应的 NFS 源 | 挂载成功时间（北京时间） |
| --- | --- | --- |
| `hidevlab-3-51` | `172.27.1.12:/Share` | 12:33:39 |
| `hidevlab-4-52` | `172.27.1.13:/Share` | 12:33:42 |

## 1. 先看模型目录和挂载表

实验预检当时执行了这条命令，`-f` 查询路径所在的文件系统，`%T` 输出文件系统类型。

```bash
stat -f -c %T -- /mnt/share/weight/GLM-5.3-w4a4c8-mxfp4
```

两端当时都报 `No such file or directory`，恢复后输出 `nfs`。路径不存在可能是模型名写错，也可能是共享盘没挂上。用下面两条命令把当前挂载和开机配置分开看。

```bash
findmnt -M /mnt/share -o TARGET,SOURCE,FSTYPE
findmnt --fstab -M /mnt/share -o TARGET,SOURCE,FSTYPE,OPTIONS
```

`-M` 精确匹配挂载点，`--fstab` 让第二条命令查询配置文件。在 `hidevlab-3-51` 上，第一条命令显示共享盘已经恢复。

```text
TARGET     SOURCE             FSTYPE
/mnt/share 172.27.1.12:/Share nfs
```

- 第一条没有输出、第二条有 NFS 记录时，继续查挂载日志。
- 两条都显示 NFS 且来源一致时，跳到第 4 步验证实际读取。
- 如果来源不同、已挂载其他文件系统，或 `fstab` 没有该条目，先核对本机配置。两台机器的源地址不同，不能互抄。

另一个常用选项是 `findmnt -T 路径`，它查的是哪个文件系统包含这个路径。当 `/mnt/share` 只是本地空目录时，`-T` 仍可能返回根文件系统。判断共享盘是否挂上时用 `-M`。

## 2. 查开机挂载为什么失败

```bash
uptime -s
systemd-escape --path --suffix=mount -- /mnt/share
systemctl show mnt-share.mount -p SourcePath -p What -p Where -p ActiveState -p Result
sudo -n journalctl -b -u mnt-share.mount --no-pager -n 9
```

`systemd-escape` 把路径转换成单元名 `mnt-share.mount`。`SourcePath` 指向 `/etc/fstab`，`What` 是 NFS 源，`Where` 是本地挂载点。`journalctl -b` 只看本次开机，`-u` 选中该单元，`-n 9` 取最后 9 条。

这是 `hidevlab-3-51` 的日志节选。开机挂载失败后，12:27 的手动重试也超时了，12:33 再次启动才成功。

```text
12:23:39 Failed to mount /mnt/share.
12:27:18 Mounting /mnt/share...
12:28:48 mnt-share.mount: Mounting timed out. Terminating.
12:33:39 Mounted /mnt/share.
```

### 超时时如何检查到 NFS 服务器的网络

这两台机器的 `fstab` 都指定了 `vers=3,nolock,nconnect=8,_netdev,nofail`。复查时，实际挂载选项中有 `proto=tcp` 和 `mountproto=udp`。下面以本例的 IPv4 地址和 NFSv3 为准。

```bash
findmnt -rn -M /mnt/share -o OPTIONS
nfs_source=$(findmnt --fstab -rn -M /mnt/share -o SOURCE)
server=${nfs_source%%:*}
printf '%s\n' "$server"
ip -4 route get "$server"
timeout 5 rpcinfo -T tcp "$server" 100003 3
timeout 5 rpcinfo -T udp "$server" 100005 3
```

`${nfs_source%%:*}` 去掉冒号及后面的导出路径。`ip route get` 显示本机选用的出口和源 IP，两端都走 `data0.172`。`rpcinfo` 分别向 NFS 服务（100003）和挂载服务 mountd（100005）发请求，末尾的 `3` 是 RPC 程序版本。两台机器在复查时都返回 `ready and waiting`。这只能确认复查时服务可达，无法据此确定开机超时的根因。

## 3. 用原有的 systemd 单元恢复挂载

仅当 `findmnt -M /mnt/share` 确认未挂载时，检查本地目录和挂载源。

```bash
ls -ld /mnt/share
realpath -e -- /mnt/share
timeout 5 find /mnt/share -mindepth 1 -maxdepth 1 -printf '目录非空\n' -quit
findmnt --fstab -rn -M /mnt/share -o SOURCE
systemctl show --value -p What mnt-share.mount
```

确认真实路径仍是 `/mnt/share`，`find` 成功且没有输出，最后两行给出的源完全相同。目录非空时先核对本地文件，直接挂载会遮住它们。任何检查报错或超时都先停下排查。

当时在两台宿主机上分别执行了下面这条命令，只启动 `/mnt/share` 对应的挂载单元。

```bash
sudo -n systemctl start mnt-share.mount
```

`sudo -n` 在需要输入密码时直接报错。systemd 使用本机已有配置，无需手写服务器地址或改动 `/etc/fstab`。执行后重复第 1 步的 `findmnt`，若仍失败则回看第 2 步的日志。

## 4. 分别验证宿主机和 Docker 容器

先在宿主机确认模型目录属于预期的 NFS 源，再从模型配置文件读取一个字节。

```bash
model=/mnt/share/weight/GLM-5.3-w4a4c8-mxfp4
findmnt -T "$model" -o TARGET,SOURCE,FSTYPE
timeout 5 head -c 1 "$model/config.json" > /dev/null && echo '宿主机读取成功'
```

接着在同一个终端检查运行中的容器。按 `docker ps` 输出替换示例容器名。

```bash
docker ps --format '{{.Names}}'
container=jiangyinzuo-bindfs-a5-oe-261214-r306-06e388-v1
docker inspect --format '{{range .Mounts}}{{if eq .Destination "/mnt"}}{{.Source}} -> {{.Destination}} {{.Propagation}}{{end}}{{end}}' "$container"
docker exec "$container" findmnt -M /mnt/share -o TARGET,SOURCE,FSTYPE
docker exec "$container" stat -f -c %T -- "$model"
docker exec "$container" timeout 5 head -c 1 "$model/config.json" > /dev/null && echo '容器读取成功'
```

本例的 `docker inspect` 输出为 `/mnt -> /mnt rprivate`。这种绑定挂载下，宿主机后续新增的子挂载不会自动传播进已运行的容器。若宿主机可读、容器看不到共享盘，先确认容器内没有正在运行的任务，再安排重启容器并复查。

## 5. 只读测速

在宿主机上用 `dd` 顺序读取现有权重分片的前 256 MiB，输出丢到 `/dev/null`。先核对 `findmnt -T` 的来源和类型，避免测到本地盘。

```bash
file=/mnt/share/weight/GLM-5.3-w4a4c8-mxfp4/quant_model_weights-00001-of-00104.safetensors
findmnt -T "$file" -o TARGET,SOURCE,FSTYPE
stat -c '%n  %s bytes' -- "$file"
timeout 30 dd if="$file" of=/dev/null bs=1M count=256 iflag=direct,fullblock
```

`bs=1M` 指每块 1 MiB，`count=256` 指最多读 256 块。`direct` 请求直接读取，绕过客户端页缓存，`fullblock` 让短读继续补足一块。命令没有向共享盘写文件，也没有清理整机缓存。

| 复测宿主机 | 实际读取 | 用时 | dd 输出 |
| --- | ---: | ---: | ---: |
| `hidevlab-3-51` | 256 MiB | 0.512 秒 | 525 MB/s |
| `hidevlab-4-52` | 256 MiB | 0.450 秒 | 597 MB/s |

`dd` 此处按十进制 MB/s 显示速度。存储端仍可能命中缓存，这个数字只反映单个进程顺序读一个分片的吞吐量。
