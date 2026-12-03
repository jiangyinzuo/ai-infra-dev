# 预先准备

## sync ai-infra-dev, vllm-ascend（主仓和worktree）

```bash
python3 ssh/container-dev/devtools/cli.py sync-all --host lianqiuhu-a5-128 --host lianqiuhu-a5-129
```

## 创建容器

备注：可以提前通过以下命令查看镜像，创建容器
```bash
python3 ssh/container-dev/devtools/cli.py  images ls --host <机器>
```

```bash
./ssh/container-dev/devtools/cli.py containers
```

## 上传commit
