重新挂载/mnt/share共享盘：
```bash
sudo -n systemctl start mnt-share.mount
```

查看挂载：
```bash
findmnt -M /mnt/share -o TARGET,SOURCE,FSTYPE
findmnt --fstab -M /mnt/share -o TARGET,SOURCE,FSTYPE,OPTIONS
```

`-M` 精确匹配挂载点，`--fstab` 让第二条命令查询配置文件。

预期输出
```text
TARGET     SOURCE             FSTYPE
/mnt/share 172.27.1.12:/Share nfs
```

## 只读测速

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
