# 临时远程服务器安装/部署 vLLM-Ascend

临时的远程服务器，假设外网不可用，无法在远程服务器上git pull/push, yum install ...

## 上传同步ai-infra-dev

用 `python3 ~/ai-infra-dev repo-update dev-env --host HOST` 推送 `ai-infra-dev` 和 `vimrc` 的本机缓存主线。加 `--with-vllm-ascend` 可一并更新下文的源码仓库。

## 通过 Git SSH 更新远程 vLLM-Ascend

在本地 `ai-infra-dev` 根目录运行，必填的 `--host` 取 `ssh2` 的 SSH 别名。

```bash
python3 ~/ai-infra-dev repo-update vllm-ascend --host suzhou-a3-130
```

远程须已有 `~/ai-infra-dev` Git 仓库。首次推送会初始化 `code/vllm-ascend-workspace/vllm-ascend` 并签出 `main`。推送的内容取自本机缓存的 `origin/main` 和它可达的 annotated tag。目标机能直接访问 GitHub 时，可加 `--pull-from-github` 让目标机拉取。

## 离线同步本地 vLLM-Ascend 工作树

在本地 `ai-infra-dev` 根目录执行。`--worktree` 填 `code/vllm-ascend-workspace/` 下的工作树目录名。`--host` 填 `ssh2` 的远程 SSH 别名，可重复指定。

```bash
python3 ~/ai-infra-dev repo-update vllm-ascend-worktree \
  --worktree vllm-ascend-hisparse-dcp \
  --host suzhou-a3-130 --host suzhou-a3-131
```

两端主仓均位于 `~/ai-infra-dev/code/vllm-ascend-workspace/vllm-ascend`，工作树位于旁边的同名目录。远端须已有主仓，并提供 Git、Bash 和 tar。Git 对象和工作树文件都通过 SSH 从本地传输，目标机无需访问外网。

同步保留分支或 detached HEAD、暂存区、未暂存修改、未跟踪及忽略的文件。子模块目录中的文件也会复制，子模块的 Git 元数据须独立管理。同名目标目录已存在，或远端同名分支指向不同提交时，命令会报错。

加 `--force` 可更新已有的同名工作树。两端 HEAD 不同时，命令先显示各自最近 5 条提交，收到 `y` 或 `yes` 后才备份远端旧 HEAD 并检出本机提交。覆盖只同步已提交源码，要求远端工作区和暂存区干净。两端 HEAD 一致时跳过该目标。首次创建仍同步工作区文件和暂存区。

## 查询可用镜像，创建容器

使用服务器上已缓存的镜像创建容器，沿用镜像自带的软件包和软件源配置。通过 `--host` 调用时，两端 `ai-infra-dev` 须在同一提交。

```bash
python3 ~/ai-infra-dev containers create \
  --host lianqiuhu-a5-129 --npu-platform a5 --image fbf4704a0852 \
  --no-bindfs
```

## 查找模型

已知模型名时，可以直接探测目标机上的候选目录及其直接子目录。路径清单见 [model_roots.json](../../ai_infra_dev/host/model_roots.json)。加载前确认量化格式与硬件匹配，并按权重索引核对分片是否齐全。

两端仓库提交一致时，也可以用脚本一次扫描清单中的目录。

```bash
python3 ~/ai-infra-dev models discovery --host hidevlab-2
```

缺少本地权重时，通常优先从 ModelScope 下载。

## pip install 本地源码安装vllm-ascend

python3 ~/ai-infra-dev vllm-ascend install --worktree ...

加 `--compile-ops` 时，安装命令按工作树锁定的提交初始化 Catlass，并核对工作树与镜像的 `csrc/cmake/third_party` 声明和补丁。匹配时从镜像 `csrc/third_party` 补齐本次构建的依赖目录及 `pkg/` 归档，已有文件保留。换用依赖声明不同的 worktree、镜像缺包或编译其它可选组件时，上游构建仍可能需要相应的下载源。

## 查询空余NPU

`python3 ~/ai-infra-dev npu-top query` 可以用于查询NPU使用情况。查询时最好指定--group缩小查询范围。
