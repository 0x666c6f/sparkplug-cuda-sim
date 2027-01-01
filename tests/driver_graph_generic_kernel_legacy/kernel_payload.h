// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda.h>
#include <cstddef>
#include <cstring>

inline CUDA_KERNEL_NODE_PARAMS get_kernel_payload(const CUgraphNodeParams& node) {
  CUDA_KERNEL_NODE_PARAMS params{};
  static_assert(sizeof(params) <= sizeof(node.asBytes));
  const auto* bytes = reinterpret_cast<const unsigned char*>(&node);
  std::memcpy(&params, bytes + offsetof(CUgraphNodeParams, asBytes), sizeof(params));
  return params;
}

inline void set_kernel_payload(CUgraphNodeParams& node, const CUDA_KERNEL_NODE_PARAMS& params) {
  static_assert(sizeof(params) <= sizeof(node.asBytes));
  auto* bytes = reinterpret_cast<unsigned char*>(&node);
  std::memcpy(bytes + offsetof(CUgraphNodeParams, asBytes), &params, sizeof(params));
}
