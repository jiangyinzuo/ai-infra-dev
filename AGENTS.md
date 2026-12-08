# AI Infra Dev

vLLM-Ascend, vLLM等大模型推理引擎的个人开发环境。

两个重要脚本：
```bash
python3 ssh/container-dev/devtools/
python3 code/dev/
```

## systemd 服务命名

ai-infra-dev 新建的 systemd 服务名统一用 `ai-infra-dev-` 前缀。使用 `systemd-run` 时显式指定 `--unit=ai-infra-dev-NAME`。历史服务继续按原名查询。

## 部署与实验目录

双机 P/D 的 `prepare` 在容器 `~/ai-infra-dev` 下同步工作区；部署清单只用 `vllm_ascend_worktree` 选择源码。准备完成后，`run --prepared` 使用实验目录下的脚本快照及两端独立的源码和 runtime，不修改或同步 HOME 工作区。在 `~/ai-infra-dev-runtime-data/` 下按实验分目录存放新的快照、Python runtime、日志、数据缓存和测评结果。保留已有工作区和历史产物的位置。

我们假设容器可以随时删除，宿主机的$HOME目录会给容器共享，因此不用担心容器删除后产生的数据丢失，详见 `~/ai-infra-dev/ssh/container-dev/devtools/containers/commands/create.py`
