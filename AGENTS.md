```
.
├── AGENTS.md
├── code
│   ├── vllm-workspace  # vllm开发工作区
│   │   ├── pyrefly.toml
│   │   └── vllm  # vllm主仓库
│   └── vllm-ascend-workspace # vllm-ascend项目目录
│       ├── vllm  # 和vllm-ascend对齐的vllm commit，是主仓库的一个git worktree
│       └── vllm-ascend
├── note  # 一些有价值的经验结论可以记录到笔记中。
│   ├── python.md
│   └── vllm.md
└── scripts
    └── test.sh
```

## systemd 服务命名

ai-infra-dev 新建的 systemd 服务名统一用 `ai-infra-dev-` 前缀。使用 `systemd-run` 时显式指定 `--unit=ai-infra-dev-NAME`。历史服务继续按原名查询。

## 部署与实验目录

后续在本机或远端为实验新建 `ai-infra-dev` 部署副本时，放在目标用户的 `~/ai-infra-dev-runtime-data/ai-infra-dev/`，部署清单通过 `repo_dir` 指定该路径。同一根目录下按实验分目录存放 Python runtime、日志、数据缓存和测评结果。容器使用自己的 `HOME`，需挂载对应宿主机目录。保留已有工作区和历史产物的位置。
