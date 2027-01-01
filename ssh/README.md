# `ssh2`

本目录保留终端 `PATH` 中的薄入口 [ssh2](ssh2)，用于通过 WSL `/usr/bin/ssh` 连接托管主机并按分组透传会话环境变量。

```bash
ssh2 suzhou-a3-130
ssh2 lianqiuhu-950pr-193 'curl -k -I https://github.com'
ssh2 hidevlab-1
```

其余运维、诊断、容器与部署工具均已收编进顶层统一 CLI：

```bash
python3 ~/ai-infra-dev -h
```

相关网络、NFS、防火墙与账号运维文档已归档至 [../note/ops/](../note/ops/)：

- [网络连接与代理说明](../note/ops/network.md)
- [批量账号管理（createuser）](../note/ops/createuser.md)
- [NFS 挂载排查](../note/ops/nfs.md)
- [防火墙与双机网络](../note/ops/firewalld.md)
- [129 机器网卡重置配置](../note/ops/129机器网卡重置配置.md)
