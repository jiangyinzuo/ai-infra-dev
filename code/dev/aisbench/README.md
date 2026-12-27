# AISBench 数据准备

`experiment run` 会在 Decode 容器中检查任务数据。缺少可生成的数据文件时，准备阶段会调用任务声明的准备器。

GPQA Diamond 原始文件位于共享盘：

```text
/mnt/share/datasets/gpqa_diamond/train.jsonl
```

部署清单通过 `benchmark.dataset_source_dir` 指定原始数据目录，当前默认值是 `/mnt/share/datasets/gpqa_diamond`。GPQA 任务通过相对路径 `train.jsonl` 引用源文件。实验会直接读取共享盘上的原始文件，不复制原始数据。准备器生成的 AISBench CSV 保存在每次实验自己的 `aisbench-inputs` 缓存中。

JSONL 每行需要包含 `Question`、`Correct Answer` 和三个 `Incorrect Answer` 字段。

其他任务可以在任务计划中声明各自的 `source` 相对路径，并复用同一个 `dataset_source_dir`。文件型准备器通过 `DatasetPreparer.input_kind = "file"` 声明此输入类型。

`leval_coursera/` 提供 L-Eval Coursera 长上下文多选题配置（`coursera.jsonl`，每篇长文稿下连续多道客观选择题，适合验证跨多 DCP block 的外部 KV 池写入与读回精度）；开启本地 `--enable-prefix-caching` 的部署可在后续任务设置 `reset_prefix_cache = true`，在执行前清理本地 HBM 前缀缓存并保留外部 KV 池。
