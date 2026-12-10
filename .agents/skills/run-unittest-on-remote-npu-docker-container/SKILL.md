---
name: run-unittest-on-remote-npu-docker-container
description: 用远程NPU docker容器运行单元测试
---

docker容器是私有的，但远程服务器是公共的，你可以使用ssh2脚本来ssh远程登录。ssh2脚本是对一些环境变量的简单封装。

2. 使用以下示例命令（强制）推送worktree；
```bash
python3 ~/ai-infra-dev/code/dev/ repo-update vllm-ascend-worktree --host <hostname> --worktree vllm-ascend-xxxxxxx --force
```

3. 我们的远程服务器环境都要在Docker容器内执行，可以使用以下命令查看属于我们的容器：
```bash
python3 ~/ai-infra-dev/ssh/container-dev/ containers ls --host <hostname>
```

如果没有容器，可以用其它
- `python3 ~/ai-infra-dev/ssh/container-dev/ containers`命令创建容器
- `python3 ~/ai-infra-dev/ssh/container-dev images`命令管理镜像

下面两个脚本很有用，感兴趣你可以看看它们的作用
```
python3 ~/ai-infra-dev/code/dev/
python3 ~/ai-infra-dev/ssh/container-dev/
```
