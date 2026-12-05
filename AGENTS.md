## systemd 服务命名

ai-infra-dev 新建的 systemd 服务名统一用 `ai-infra-dev-` 前缀。使用 `systemd-run` 时显式指定 `--unit=ai-infra-dev-NAME`。历史服务继续按原名查询。

## 部署与实验目录

双机 P/D 实验使用容器内的 `~/ai-infra-dev` 工作区；部署清单只用 `vllm_ascend_worktree` 选择其中 `code/vllm-ascend-workspace/` 下的工作树。独立于这套部署流程临时创建的实验副本仍放在 `~/ai-infra-dev-runtime-data/ai-infra-dev/`。在 `~/ai-infra-dev-runtime-data/` 下按实验分目录存放新的 Python runtime、日志、数据缓存和测评结果。保留已有工作区和历史产物的位置。

我们假设容器可以随时删除，宿主机的$HOME目录会给容器共享，因此不用担心容器删除后产生的数据丢失，详见 `~/ai-infra-dev/ssh/container-dev/devtools/containers/commands/create.py`
