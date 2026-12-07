#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

arch=${CMAKE_ASC_ARCHITECTURES:-dav-3510}
bisheng=${BISHENG:-bisheng}
case "$arch" in
    dav-2201|dav-3510) ;;
    *) printf 'Unsupported NPU architecture: %s (use dav-2201 or dav-3510)\n' "$arch" >&2; exit 2 ;;
esac
if ! command -v "$bisheng" >/dev/null; then
    printf 'BiSheng not found. Source the CANN set_env.sh first.\n' >&2
    exit 127
fi
cann=${ASCEND_HOME_PATH:-$(dirname -- "$(dirname -- "$(realpath -- "$(command -v "$bisheng")")")")}

mkdir -p build
"$bisheng" -std=c++17 -O2 --npu-arch="$arch" -c --asc-aicore-lang stress_cube.asc -o build/stress_cube.o
"$bisheng" -std=c++17 -O2 -pthread -I "$cann/include" -DSTRESS_NPU_ARCH="${arch#dav-}" \
    -c stress_host.cpp -o build/stress_host.o
"$bisheng" --npu-arch="$arch" -pthread build/stress_host.o build/stress_cube.o -o build/npu_stress
