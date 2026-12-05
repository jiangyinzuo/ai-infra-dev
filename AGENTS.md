## systemd 服务命名

ai-infra-dev 新建的 systemd 服务名统一用 `ai-infra-dev-` 前缀。使用 `systemd-run` 时显式指定 `--unit=ai-infra-dev-NAME`。历史服务继续按原名查询。

## 部署与实验目录

后续在本机或远端为实验新建 `ai-infra-dev` 部署副本时，放在目标用户的 `~/ai-infra-dev-runtime-data/ai-infra-dev/`，部署清单通过 `repo_dir` 指定该路径。同一根目录下按实验分目录存放 Python runtime、日志、数据缓存和测评结果。容器使用自己的 `HOME`，需挂载对应宿主机目录。保留已有工作区和历史产物的位置。

我们假设容器可以随时删除，宿主机的$HOME目录会给容器共享，因此不用担心容器删除后产生的数据丢失，详见 `~/ai-infra-dev/ssh/container-dev/devtools/containers/commands/create.py`
