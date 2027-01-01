# Docker 容器开发环境

在仓库根目录运行 `python3 ssh/container-dev`，可更新 Git 仓库、同步工具、管理容器和镜像、发现及传输模型。

在服务器上可从任意目录运行 `python3 ~/ai-infra-dev/ssh/container-dev`。入口兼容 Python 3.9。

两端资源默认都保存在仓库的 `ssh/container-dev/devtools/`，不依赖运行目录；可用绝对路径 `DEVTOOLS_DATA_DIR` 覆盖本机数据目录。

各操作均支持 `--host HOST`；服务器本地执行时省略。WSL 更新仓库或解压时必须指定远程主机。使用 `--help` 查看选项，入口处加 `--no-hints` 可关闭后续步骤提示。

`python3 ssh/container-dev checkhealth --host HOST` 快速只读检查两个 Git 仓库、bindfs/nvim/fzf 版本和插件目录数量，不输出插件清单、不联网、不 sudo；WARN 时退出 1。插件仅检查目录存在且非空，不代表版本或内容一致。

## 发现模型

```bash
python3 ssh/container-dev models discovery --host suzhou-a3-130 --json
# 服务器本地可省略 --host；--root 可重复，覆盖默认搜索目录
python3 ssh/container-dev models discovery --root /data/weights
```

默认搜索目录列在 [model_roots.json](model_roots.json)。每个搜索根目录只检查自身及直接子目录，不递归深入。候选目录需有 `config.json` 和 safetensors 或 pytorch_model bin 权重；不验证模型完整性。WSL 必须指定远端，远程执行要求仓库 commit 一致；`--timeout` 默认 60 秒。

## 拉取服务器模型（仅 WSL）

```bash
python3 ssh/container-dev models fetch \
  --host suzhou-a3-130 --output ~/models
# 已知远端路径：跳过发现和交互
python3 ssh/container-dev models fetch \
  --host suzhou-a3-130 --model /data/models/Qwen3-1.7B --output ~/models
```

复用 `models discovery` 的发现逻辑，列出模型后输入编号选择，`q` 取消；`--root` 可重复指定扫描目录。也可用 `--model` 指定远端绝对路径直接拉取，与 `--root` 互斥。下载到 `--output/远端模型目录名`。两端需 rsync，复用 ssh2 路由及 commit 校验；显示传输进度并保留部分文件供重跑使用。解引用符号链接，下载实际权重；同名文件可能更新，不删除本地额外文件。`--timeout` 仅限制模型发现，不限制大模型传输。

## 上传模型（仅 WSL）

```bash
python3 ssh/container-dev models upload \
  --host suzhou-a3-130 --model ~/models/Qwen3-1.7B
```

按编号选择远端父目录，默认使用 discovery 的搜索根目录；`--root` 可重复指定候选位置。每项显示目录是否非空、是否软链接、jiangyinzuo 的读写及进入权限，以及目标模型目录状态。无权限项和软链接模型目标不可选择；已有目标需再次确认。上传使用 rsync，解引用本地链接，保留远端额外文件。上传文件设置为 0644、目录为 0755，不开放公共写权限；不更改父目录权限。所有人可达标记按父目录的传统 Unix 权限位判断，ACL/安全策略可能另有限制。

## `python3 ssh/container-dev sync-all`

从仓库根目录先运行 `./ssh/machine-info/machine-info.py` 更新机器信息。先运行 `git-repo update`，再同步资源；同步只传资源，不传管理脚本，目标为远端仓库的 `ssh/container-dev/devtools/`。

运行 `python3 ssh/container-dev sync-all --host suzhou-a3-130`，依次更新 `ai-infra-dev`、`vimrc` 和 vLLM-Ascend 主线，再下载、同步和远程解压工具。任一步失败即停止。加 `--pull-from-github` 可让目标机从 GitHub 更新仓库。

`bindfs` 使用 release `0.0.1` 中固定 SHA-256 的 ARM64 二进制。下载阶段复用本机资源目录中校验通过的 `openeuler24.03-lts-aarch64/bindfs`，同步阶段上传该文件，远程解压阶段安装到 `~/.local/bin/bindfs`，跳过旧源码归档。目标机需提供 `libfuse.so.2` 和 glibc 2.34 或更高版本。

默认只预览，`--apply` 才执行；多个目标重复指定 `--host`：

```bash
python3 ssh/container-dev git-repo update --host suzhou-a3-130
python3 ssh/container-dev binaries sync --host suzhou-a3-130
python3 ssh/container-dev git-repo update --host suzhou-a3-131
python3 ssh/container-dev binaries sync --host suzhou-a3-130 --host suzhou-a3-131 --apply
```

## 更新开发 Git 仓库

省略 `--host` 时，在本机从 GitHub 更新 `~/ai-infra-dev` 和 `~/vimrc`。指定远端时，默认通过 SSH 推送本机缓存的 `origin` 主线。指定远端并加 `--pull-from-github` 时，由目标机从 GitHub 拉取。首次初始化 `vimrc` 后执行 `install/setup.sh`。加 `--with-vllm-ascend` 可用同一模式更新 Ascend 源码。连接失败可加 `--debug`。

```bash
# 推送本机缓存的 origin 主线到目标机
python3 ssh/container-dev git-repo update --host suzhou-a3-130
python3 ssh/container-dev binaries sync --host suzhou-a3-130 --apply
# 让目标机从 GitHub 更新，包括 vLLM-Ascend
python3 ssh/container-dev git-repo update --host suzhou-a3-130 --pull-from-github --with-vllm-ascend
# 从 GitHub 更新本机
python3 ~/ai-infra-dev/ssh/container-dev git-repo update
```

远程 CLI 在执行普通操作前会比较两端 `ai-infra-dev` 的 HEAD。若版本不一致，先把所需提交同步到本机的 `origin` 主线，再运行 `python3 ssh/container-dev git-repo update --host HOST`，然后重试原命令。

## 更新命令行工具和 Neovim 插件

`binaries download` 一并下载工具和插件归档，插件默认读取 `~/.config/nvim/lazy-lock.json`，全部下载成功后自动清理本地被替代的旧版本工具归档；`binaries sync` 默认只同步当前版本工具归档，并在远端预览或（`--apply` 时）清理旧版本归档；`binaries extract` 一并解压。WSL 执行：

```bash
python3 ssh/container-dev binaries download --jobs 8
python3 ssh/container-dev git-repo update --host suzhou-a3-130
python3 ssh/container-dev binaries sync --host suzhou-a3-130 --apply
python3 ssh/container-dev binaries extract --host suzhou-a3-130 --jobs 8
```

插件下载在来源 URL 和归档哈希均匹配时跳过；解压在归档和目标状态均未变化时跳过，目标缺失或被修改时重新解压。

Tree-sitter CLI 固定使用官方 Linux ARM64 v0.25.10，以兼容服务器的 glibc 2.38。解压时会安装缺失的 bindfs。首次解压后在服务器运行 `source ~/.bashrc`，再执行 `tree-sitter --version`。

## 容器

镜像仓库、内网归档地址和下载命令见[下载 vLLM Ascend 镜像](image-download.md)。

`images ls --host HOST` 列出宿主机上已缓存的 vLLM-Ascend 镜像。支持的仓库见 [镜像仓库清单](../ssh_common/images.py)。

`images nightly` 从官方公开的 OBS `build-info` 查询 `main` 分支最新日构建地址及镜像内 `vllm-ascend` 源码对应的 Git Commit（支持 `--json` 输出结构化结果）。`images download --host HOST` 使用同一套查询，探测目标机的 A2、A3 或 A5 平台，并在目标机拉取对应的最新 openEuler 镜像。`INTERNET_ACCESS_GROUPS` 中的主机使用 SWR，其余目标使用 Harbor。其他内部脚本可直接复用 [nightly_images.py](../ssh_common/nightly_images.py) 查询最新日构建镜像和源码 Commit。

`images upload` 从 WSL 上传并导入 Docker：远端已有精确镜像 tag 时跳过全部操作；已有归档则直接导入；否则上传到 `~/ai-infra-dev/ssh/container-dev/devtools/containers/` 后导入并核对 tag。文件名可用 `vllm-ascend:TAG.tar.gz`、`vllm-ascend_TAG.tar.gz` 或文档中的 Quay 归档名。传输中的部分文件单独保存在 `.rsync-partial/`，不会作为完整归档导入。

```bash
python3 ssh/container-dev images upload --host suzhou-a3-130 --archive ssh/container-dev/devtools/containers/镜像.tar.gz
# 以下命令在服务器本地执行，也可在 WSL 加 --host 远程执行
python3 ~/ai-infra-dev/ssh/container-dev containers create
python3 ~/ai-infra-dev/ssh/container-dev containers create --image vllm-ascend:TAG
python3 ~/ai-infra-dev/ssh/container-dev containers create \
  --npu-platform a5 --image 'quay.io/ascend/vllm-ascend:nightly-main-a5-openeuler' \
  --no-bindfs
python3 ~/ai-infra-dev/ssh/container-dev containers ls
python3 ~/ai-infra-dev/ssh/container-dev containers ls --json
python3 ~/ai-infra-dev/ssh/container-dev containers exec
python3 ssh/container-dev containers exec --host xiaoqiaoling-a3-24
```

`containers exec` 进入运行中的容器（省略 `--name` 时自动选择唯一的运行中托管容器，多个时交互选择；支持末尾 `-- <命令>`，默认 `bash`）。进入前会在终端打印完整的 `docker exec` 命令，按宿主机当前环境通过 `-e KEY` 透传会话代理、`no_proxy`/`NO_PROXY` 与 `SSH_HOSTNAME_ALIAS`（不暴露密码），并用 `-e KEY=` 清空未设置的代理变量以覆盖老容器残留配置。

`containers ls` 在每个容器下显示 Docker 的绑定挂载。直接挂载显示「宿主机路径 -> 容器路径」，bindfs 显示「宿主机原目录 -> bindfs 视图 -> 容器路径」。
每条挂载同时显示宿主机原目录的文件系统类型和来源（块设备或 NFS 导出路径）。原目录下单独挂载的 NFS 会另起一行列出。

创建支持 Atlas 800I A2、A3 和 Ascend 950DT/A5，并根据宿主机上实际存在的昇腾设备生成挂载选项。在服务器宿主机上使用有 Docker 权限的普通用户运行，可用 `--npu-platform a2`、`a3` 或 `a5` 显式选择。A5 会额外挂载 `/dev/ummu` 和 `/dev/uburma`，同时传入所有已发现的 `/dev/davinci*` 设备。通过 `--host` 远程执行时，平台取自机器清单，显式参数必须与清单一致。

创建容器时直接使用镜像提供的软件包和软件源配置；不再把 `DEVTOOLS_HTTP_PROXY` 及 `http_proxy`/`https_proxy`/`all_proxy` 等易变会话代理固化到容器环境变量中。进入容器需要临时透传宿主机当前代理（并清理老容器残留代理）时，可使用：

```bash
docker exec -e DEVTOOLS_HTTP_PROXY= -e http_proxy -e https_proxy -e all_proxy= -e HTTP_PROXY -e HTTPS_PROXY -e ALL_PROXY= -it <container> bash
```

默认通过 bindfs 共享 HOME，容器内 root 创建的文件归宿主机当前用户。`--no-bindfs` 使用 Docker 直接挂载，容器创建不需要 bindfs 或挂载映射所用的 sudo，容器新文件可能归宿主机 root 所有。`--share PATH` 添加共享目录，`--test-home PATH` 使用隔离目录代替真实 HOME。

`/mnt` 和显式共享的 `/mnt` 子目录直接从宿主机挂入容器，NFS 权重沿用原文件系统及其权限。`experiment run` 核对 `/mnt` 的 Docker 挂载来源。模型位于 `/mnt` 下时，检查模型目录实际所在的文件系统是否为 NFS；模型位于其他路径时，检查 `/mnt` 或其子挂载是否有 NFS。创建或恢复容器前先检查宿主机，容器运行后再核对容器内的结果。已有容器若将 bindfs 视图挂在 `/mnt`，需重建才能改变挂载源。

实验统一通过 `python3 code/dev experiment run --config MANIFEST` 启动，运行前可用 `python3 code/dev experiment inspect --config MANIFEST` 做只读预检（自动匹配镜像、计算容器名、检查宿主机与容器、预览步骤与命令）。控制端 `ai-infra-dev` 工作区须干净，远端容器中的 `$HOME/ai-infra-dev` 须与运行记录的 commit 一致。AISBench config 和 preparer 必须保存在 `ai-infra-dev` 内，运行时直接使用同一提交的文件，不复制脚本快照。单个 runtime 目录保存展开后的部署清单、运行记录、环境证据、日志和结果。NPU 未就绪时加 `--npu-not-ready`；准备完成后按输出的命令使用 `python3 code/dev experiment run --runtime-dir PATH` 在同一 commit 下继续。

默认不共享宿主机 `/tmp`，保留容器原生临时目录，避免 bindfs 的 `.fuse_hidden*` 行为导致 Triton JIT 临时目录清理失败（#11）。已有容器需重建才能移除原 `/tmp` 挂载；不会自动卸载共享映射或修改服务的 TMPDIR。重建前备份容器可写层及匿名 volume 中需要保留的数据。显式 `--share /tmp` 会重新引入这一风险。

默认交互选择镜像；容器名不再手工指定，统一由配置自动计算为 `jiangyinzuo-(no)bindfs-<镜像简写>-<6位hash>-v1`（并把完整规格写入 Docker label，详见 [container.py](../ssh_common/container.py)）。`--image` 可直接指定宿主机已有的镜像，接受完整仓库名加 tag 或镜像 ID。交互镜像列表与 `images ls` 共用镜像查询，按创建时间从新到旧排列。使用 `--host` 时，由本地 CLI 查询目标机镜像并显示菜单，再把选中的镜像传给远端创建命令。

新建或复用托管 bindfs 挂载时提高守护进程的 open-files 限制，防止并行编译受默认 1024 上限影响；不需要改变容器自身的限制。

删除容器及匿名 volume，不删除共享源目录；仍被其他容器使用的映射不会卸载：

```bash
python3 ~/ai-infra-dev/ssh/container-dev containers delete
python3 ~/ai-infra-dev/ssh/container-dev containers delete --name jiangyinzuo-dev1 --keep-bindfs
python3 ~/ai-infra-dev/ssh/container-dev containers delete --name jiangyinzuo-dev1 --cleanup-bindfs
python3 ~/ai-infra-dev/ssh/container-dev containers delete --cleanup-bindfs
```

`--cleanup-bindfs` 的作用范围由 `--name` 决定。指定名称会删除该容器及匿名卷，并清理它释放的托管映射。省略名称则只清理当前用户未被容器引用的映射，输入 `y` 确认，也可加 `--yes` 跳过确认。直接运行 `containers delete` 时，如果没有可管理的容器，也会进入交互式映射清理。

宿主机重启后，恢复托管 bindfs 映射并启动已有容器：
```bash
python3 ~/ai-infra-dev/ssh/container-dev containers recover-and-start \
  --name jiangyinzuo-bindfs-dev1
```

## 测试

```bash
uv run --with pytest python -m pytest ssh/container-dev/smoketest -q
```
