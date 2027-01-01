// SPDX-License-Identifier: Apache-2.0
#include "kernel_payload.h"
#include <cstdlib>
#include <cstring>

extern "C" CUresult CUDAAPI __real_cuGraphNodeSetParams(CUgraphNode, CUgraphNodeParams*);

extern "C" CUresult CUDAAPI __wrap_cuGraphNodeSetParams(CUgraphNode node, CUgraphNodeParams* params) {
  const char* mutation = std::getenv("DRIVER_GRAPH_KERNEL_MUTATION");
  if (mutation && params && params->type == CU_GRAPH_NODE_TYPE_KERNEL) {
    auto overridden = *params;
    auto kernel = get_kernel_payload(*params);
    if (std::strcmp(mutation, "discard-shared-size") == 0) {
      kernel.sharedMemBytes = 0;
      set_kernel_payload(overridden, kernel);
      return __real_cuGraphNodeSetParams(node, &overridden);
    }
    if (std::strcmp(mutation, "accept-oversized-block") == 0 &&
        kernel.blockDimX > 1024) {
      kernel.blockDimX = 512;
      set_kernel_payload(overridden, kernel);
      return __real_cuGraphNodeSetParams(node, &overridden);
    }
    if (std::strcmp(mutation, "accept-oversized-product") == 0 &&
        kernel.blockDimX == 32 && kernel.blockDimY == 33) {
      kernel.blockDimY = 32;
      set_kernel_payload(overridden, kernel);
      return __real_cuGraphNodeSetParams(node, &overridden);
    }
    if (std::strcmp(mutation, "accept-reserved-parameters") == 0 &&
        (params->reserved0[0] || params->reserved2)) {
      overridden.reserved0[0] = 0;
      overridden.reserved2 = 0;
      set_kernel_payload(overridden, kernel);
      return __real_cuGraphNodeSetParams(node, &overridden);
    }
    if (std::strcmp(mutation, "accept-zero-block") == 0 && !kernel.blockDimX) {
      kernel.blockDimX = 1;
      set_kernel_payload(overridden, kernel);
      return __real_cuGraphNodeSetParams(node, &overridden);
    }
  }
  return __real_cuGraphNodeSetParams(node, params);
}
