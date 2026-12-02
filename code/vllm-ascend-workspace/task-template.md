<!-- 这是任务模板，按需填写 -->

# 任务

## 任务列表

- [x] AISBench精度测试, 参数配置gpqa, temperature=1, top_p=0.95, 输出64K

- [x] AISBench性能测试

## 时间

凌晨2点~4点

## 机器

hidevlab-2

## vLLM-Ascend部署方式

双机16卡PD分离

- 机器: hidevlab-2
- 模型: /home/jiangyinzuo/GLM-5.3

备注：可以通过以下命令启发式查找一台远程服务器下的模型目录
```bash
python3 ssh/container-dev/devtools/cli.py  models discovery --host <机器>
```

## Docker容器

备注：可以提前通过以下命令查看镜像，创建容器
```bash
python3 ssh/container-dev/devtools/cli.py  images ls --host <机器>
```

## vLLM-Ascend代码分支

main分支
