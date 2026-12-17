昇腾 DSA Ascend910 架构梳理 - hal3515的文章 - 知乎
https://zhuanlan.zhihu.com/p/1978037417261946625

## PD分离 + HiSparse A5用到的memfabric依赖HDK 26.3.0.B080+

B060版本有参数面网口DOWN的问题。

npu-smi info可以看HDK版本（Software Version）
```
(base) [root@141-61-133-127 ~]# npu-smi info -t board -i 0
        NPU ID                         : 0
        Product Name                   : IT23HMDB_D22
        NPU Name                       : 9582
        Chip Name                      : Ascend950DT
        Chip Version                   : V120
        Model                          : IT23HMDB_D22
        Manufacturer                   : Huawei
        Serial Number                  : 036VJB10S5100037
        Software Version               : 25.6.rc1
        Firmware Version               : 9.0.0.200.200
        Compatibility                  : UNKNOWN
        Board ID                       : 0x31
        Main Board ID                  : 0x27
        PCB ID                         : A
        BOM ID                         : 1
        PCIe Bus Info                  : NA
        Slot ID                        : 0
        Class ID                       : NA
        Vendor ID                      : 0xCC08
        Device ID                      : 0xD80A
        Module Vendor ID               : 0xCC08
        Module ID                      : 0x0223
        Chip Count                     : 1
        DDie ID                        : 670410BB 20C0ED08 A886391A BEB40A0A 62100203
        Chip Position ID               : 0
```

```
memfabric 版本建议使用最新的日构建包
日构建包地址： https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/

memfabric 1.5.0.dev20261201+也行
https://github.com/vllm-project/vllm-ascend/commit/d2035a4e516547646d1d8c0135c0f44a7b235912

通过pip方式安装memfabric的话，会缺少libmf_hybm_accoffload.so。 需要手动进行编译 mfcli kernel install --soc-version A5

HDK 必须>= 26.3.0.B050
https://cmc-szv.clouddragon.huawei.com/cmcversion/index/componentVersionView?deltaId=15745684504660352&isSelect=Software

如果HDK升级失败，需升级BIOS，版本建议 >= 20.11
```

## 升级HDK

升级结束后`npu-smi info -t board -i 0`的Firmware Version显示NA，需要重启。
重启后还是NA，用这个命令查看固件版本：
`sudo /usr/local/Ascend/driver/tools/upgrade-tool   --device_index -1 --component -1 --version`


## npu-smi 查看npu

只能看出是910，看不出具体型号
```
[root@node-97-30 ~]# npu-smi info
+------------------------------------------------------------------------------------------------------------------+
| npu-smi 26.1.0                              Version: 26.1.0                                                      |
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)             Temp(C)                 Hugepages-Usage(page)   |
| Chip  Phy-ID              | Bus-Id        | AICore(%)            Memory-Usage(MB)        HBM-Usage(MB)           |
+===========================+===============+======================================================================+
| 0     Ascend910           | OK            | 169.9                51                      0    / 0                |
| 0     0                   | 0000:9D:00.0  | 0                    0    / 0                3127 / 65536            |
+------------------------------------------------------------------------------------------------------------------+
```

0xD803 对应 Ascend 910C / Atlas A3，而 0xD802 对应 Ascend 910B
```
[root@node-97-30 ~]# npu-smi info -t board -i 0
        NPU ID                         : 0
        Product Name                   : NA
        Model                          : NA
        Manufacturer                   : Huawei
        Serial Number                  : NA
        Software Version               : 26.1.0
        Firmware Version               : 9.0.0.6.200
        Compatibility                  : OK
        Board ID                       : 0x70
        Main Board ID                  : 0x18
        PCB ID                         : B
        BOM ID                         : 2
        PCIe Bus Info                  : 0000:9D:00.0
        Slot ID                        : 0
        Class ID                       : NA
        PCI Vendor ID                  : 0x19E5
        PCI Device ID                  : 0xD803
        Subsystem Vendor ID            : 0x19E5
        Subsystem Device ID            : 0x3000
        Chip Count                     : 2
```

NPU算子取消验证签名
```bash
for id in 0 1 2 3 4 5 6 7; do
    npu-smi set -t custom-op-secverify-enable -i "$id" -d 1
    npu-smi set -t custom-op-secverify-mode -i "$id" -d 0
done
```
