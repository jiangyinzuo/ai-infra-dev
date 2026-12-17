#!/usr/bin/env bash
# 先在服务端执行，再在客户端执行
# 在本端和对端分别查询对应卡的 IP，卡 0 用 bond0，卡 1 用 bond1，以此类推
# hccn_tool -g -ip -i 0 -d bond0
# 查询 UB 设备名和 EID，从 UBoE 的 EID 行读取 Name，例如 udmac0d1e3
# hccn_tool -g -dev_info -i 0
# ./a5-uboe-test.sh server 0 udmac0d1e3 20.0.244.31 20.0.244.41
# ./a5-uboe-test.sh client 0 udmac0d1e3 20.0.244.41 20.0.244.31

if [[ $# != 5 || -z $3 || ( $1 != server && $1 != client ) ]]; then
    echo "用法  $0 server|client 卡号 UB_DEVICE 本端IP 对端IP" >&2
    exit 2
fi

extra=()
[[ $1 == client ]] && extra=(-S "$5")
hccn_tool -t -urma_perftest -i "$2" -d "$3" --eid_idx 0 \
    -s 16384 -B -D 10 -type write_bw --tp_aware -C 12800 -J 1 -Q 256 \
    -T 4096 -l 256 --hugepage_size 2MB -w --sip "$4" --dip "$5" "${extra[@]}"
