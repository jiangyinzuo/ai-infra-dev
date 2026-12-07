#pragma once

#include <cstdint>
#include "acl/acl_rt.h"

namespace stress {
inline constexpr uint32_t M = 128;
inline constexpr uint32_t N = 256;
inline constexpr uint32_t K = 64;
inline constexpr uint32_t tile = 16;
inline constexpr uint32_t elementsA = M * K;
inline constexpr uint32_t elementsB = K * N;
inline constexpr uint32_t elementsC = M * N;
inline constexpr uint32_t repeats = 2048;

void LaunchCube(uint32_t cores, aclrtStream stream, void* tensors);
}  // namespace stress
