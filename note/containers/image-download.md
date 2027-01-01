# 下载 vLLM Ascend 镜像

## GitHub CI

脚本通过公开的 OBS `build-info`（`https://vllm-ascend.obs.cn-north-4.myhuaweicloud.com/ci/build-info/index_main.json`）查询 `main` 最新日构建，无需 `gh` 登录，为 a2、a3、a5、310p 各输出对应的 `vllm-ascend` 源码 Git Commit 以及 Ubuntu 和 openEuler 的 `docker pull` 命令（加 `--json` 输出结构化 JSON）：

```bash
python3 ssh/container-dev images nightly
python3 ssh/container-dev images nightly --json
```

开启 VPN 时，若 HTTPS 代理连接被重置或超时，命令会对 OBS `build-info` 请求自动尝试直连。

在https://github.com/vllm-project/vllm-ascend/actions中，找到 Nightly Image Build (with base) #215

https://github.com/vllm-project/vllm-ascend/actions/runs/46777452632

找到自己想要的镜像，比如nightly-a5 (openeuler) 总共有a2/a3/310p/a5 ubuntu/openeuler

Merge multi-arch nightly-a5

Create multi-arch manifest

找到其中的日志

swr.cn-north-12.myhuaweicloud.com/atlas_ci/vllm-atlas-temp:nightly-ci-main-a5-openeuler-cann9.3.0_20261201230000-20261202-r215-amd64 to swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend

最后得到：
```
docker pull swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_20261201230000-20261202-r215
```

swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend -> harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend

/etc/hosts配置加上
```
80.5.1.30 harbor.computing.lab.rnd.huawei.com sh-harbor.computing.lab.rnd.huawei.com
80.5.1.30 sz-harbor.computing.lab.rnd.huawei.com
```

/etc/docker/daemon.json 的`insecure-registries`加上
```json
{
  "runtimes": {
    "ascend": {
      "path": "/usr/local/Ascend/Ascend-Docker-Runtime/ascend-docker-runtime",
      "runtimeArgs": []
    }
  },
  "data-root": "/data3/docker_root",
  "default-runtime": "ascend",
  "exec-opts": [
    "native.cgroupdriver=systemd"
  ],
  "insecure-registries": [
    "quay.io",
    "ghcr.io",
    "nabo.codimd.dev",
    "cr.rnd.huawei.com",
    "registry-cbu.huawei.com",
    "https://quay.io",
    "https://registry-1.docker.io",
    "swr.cn-southwest-2.myhuaweicloud.com",
    "quay.nju.edu.cn",
    "harbor.computing.lab.rnd.huawei.com" <- 加载这里
  ],
  "registry-mirrors": [
    "https://proxy.1panel.live",
    "https://docker.1ms.run",
    "https://docker.ketches.cn",
    "https://registry.hub.docker.com",
    "https://mirror.baidubce.com",
    "https://hub-mirror.c.163.com",
    "https://docker.mirrors.ustc.edu.cn",
    "https://quay.io",
    "https://registry-1.docker.io"
  ],
  "live-restore": true
}
```
修改完后执行：`sudo systemctl reload docker`

## Quay Registry

```bash
# 南京大学镜像站
ssh hidevlab-2 'docker pull quay.nju.edu.cn/ascend/vllm-ascend:nightly-main-a5-openeuler'
# 打tag
ssh hidevlab-2 'docker tag quay.nju.edu.cn/ascend/vllm-ascend:nightly-main-a5-openeuler quay.io/ascend/vllm-ascend:nightly-main-a5-openeuler'

# Quay 上游
ssh hidevlab-2 'docker pull quay.io/ascend/vllm-ascend:nightly-main-a5-openeuler'
```

## CMC归档

```bash
# CMC-LFG Quay 归档
archive=nightly-main-a3-openeuler.tar.gz
curl -fL -o "$archive" \
  "https://cmc-lfg-artifactory.cmc.tools.huawei.com/artifactory/generic-8166/hw-cr/quay.io/ascend/vllm-ascend/$archive" &&
  docker load --input "$archive"

# CMC-NKG daily 归档
archive='vllm-ascend:dev-26.2.0.B109-day20261019-800I-A3-py311-openEuler24.03-lts-aarch64.tar.gz'
curl -fL -o "$archive" \
  "https://cmc-nkg-artifactory.cmc.tools.huawei.com/artifactory/cmc-nkg-inner/MindIE/vLLM%20Ascend/26.2.0.daily/202610/20261019/vLLM-Ascend-images/$archive" &&
  docker load --input "$archive"
```
