# 下载 vLLM Ascend 镜像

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
