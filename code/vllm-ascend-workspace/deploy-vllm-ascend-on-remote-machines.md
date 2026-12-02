# 临时远程服务器安装/部署 vLLM-Ascend

临时的远程服务器，假设外网不可用，无法在远程服务器上git pull/push, yum install ...

## 上传同步ai-infra-dev

用 `./ssh/container-dev/devtools/cli.py git-repo update --host HOST` 推送 `ai-infra-dev` 和 `vimrc` 的本机缓存主线。加 `--with-vllm-ascend` 可一并更新下文的源码仓库。

## 通过 Git SSH 更新远程 vLLM-Ascend

在本地 `ai-infra-dev` 根目录运行，必填的 `--host` 取 `ssh2` 的 SSH 别名。

```bash
python3 code/dev repo-update vllm-ascend --host suzhou-a3-130
```

远程须已有 `~/ai-infra-dev` Git 仓库。首次推送会初始化 `code/vllm-ascend-workspace/vllm-ascend` 并签出 `main`。推送的内容取自本机缓存的 `origin/main` 和它可达的 annotated tag。目标机能直接访问 GitHub 时，可加 `--pull-from-github` 让目标机拉取。

## 上传本地 worktree（无需依赖远程服务器ai-infra-dev）

用 [`git bundle`](https://git-scm.com/docs/git-bundle) 打包所选 worktree 的 `HEAD` 历史及可达 tag，经 `ssh2` 传输。不直接复制 linked worktree 的 `.git` 文件，因为它指向本机仓库；bundle 可以在远端还原为独立 checkout，并保留安装时生成版本号所需的 tag。

在 WSL 的 `ai-infra-dev` 根目录执行。`--worktree` 填本地 Git 工作树根目录；`--host` 填 `ssh2` 使用的 SSH 别名，可重复指定。

```bash
python3 code/dev vllm-ascend upload-worktree \
  --worktree code/vllm-ascend-workspace/vllm-ascend-hisparse-dcp \
  --host suzhou-a3-130 --host suzhou-a3-131
```

目标服务器需要能通过 `ssh2` 登录，有 Git 和 Bash；无需外网、`sync-all`、远端 `ai-infra-dev` 或向 GitHub 推送提交。
每台服务器会在 `~/vllm-ascend-worktrees/<工作树目录名>-<提交号前12位>` 签出该提交，命令会打印实际路径。已有目录不覆盖；若其中一台失败，修复后只重跑失败和未上传的主机。

本地工作树须有完整 Git 历史，且没有未提交改动或未被忽略的未跟踪文件。本地已提交但未推送的代码可以上传。命令不会传子模块内容（如 Catlass）、忽略的构建产物、模型或镜像。创建容器时挂载命令打印的源码目录；离线编译自定义算子还需单独准备相应依赖。

## 查询可用镜像，创建容器

使用服务器上已缓存的镜像创建容器。加 `--no-download-package` 可跳过创建时的软件包安装。通过 `--host` 调用时，两端 `ai-infra-dev` 须在同一提交。

```bash
python3 ssh/container-dev/devtools/cli.py containers create \
  --host lianqiuhu-a5-129 --npu-platform a5 --image fbf4704a0852 \
  --no-bindfs --no-download-package
```

## 查找模型

已知模型名时，可以直接探测目标机上的候选目录及其直接子目录。路径清单见 [model_roots.json](../../ssh/container-dev/devtools/model_roots.json)。加载前确认量化格式与硬件匹配，并按权重索引核对分片是否齐全。

两端仓库提交一致时，也可以用脚本一次扫描清单中的目录。

```bash
python3 ssh/container-dev/devtools/cli.py models discovery --host hidevlab-2
```

缺少本地权重时，通常优先从 ModelScope 下载。

## pip install 本地源码安装vllm-ascend

python3 code/dev vllm-ascend install --worktree ...

## 查询空余NPU

~/ai-infra-dev/ssh/npu-top/cli.py 可以用于查询NPU使用情况。查询时最好指定--group缩小查询范围。
