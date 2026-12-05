mindie-agent/coordinator依赖mindie-agent/remote-dev

## remote-dev

mindIE Agent可能会选择的自动开发的流程：
- 本地修改代码
- git archive 打包了当前 Ascend HEAD 和分支锁定的 vLLM Core，再单独加上改过的测试文件，通过 remote_artifact_push
- remote_bash（可以指定container） 在指定 A5 容器内执行单元测试
