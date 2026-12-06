mindie-agent/coordinator依赖mindie-agent/remote-dev

## remote-dev

mindIE Agent可能会选择的自动开发的流程：
- 本地修改代码
- git archive 打包了当前 Ascend HEAD 和分支锁定的 vLLM Core，再单独加上改过的测试文件，通过 remote_artifact_push
- remote_bash（可以指定container） 在指定 A5 容器内执行单元测试

## omp可能因为codex持有知识库锁而查询失败

omp无法查询知识库时，可能是codex持有了知识库的所，此时直接给 Codex 启动的本机 MindIE 知识服务发个 stop_if_idle RPC，可以让codex释放锁，解决问题。
