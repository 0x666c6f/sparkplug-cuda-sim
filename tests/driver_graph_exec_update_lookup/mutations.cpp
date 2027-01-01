// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdlib>
#include <cstring>

using Legacy = CUresult (CUDAAPI *)(CUgraphExec, CUgraph, CUgraphNode*, CUgraphExecUpdateResult*);
static Legacy original;

static CUresult CUDAAPI modern_diagnostic(CUgraphExec exec, CUgraph graph, CUgraphNode* error,
                                          CUgraphExecUpdateResult* result) {
  const auto status = original(exec, graph, error, result);
  if (result && *result == CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED) {
    *result = CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED;
  }
  return status;
}

extern "C" CUresult CUDAAPI __real_cuGetProcAddress_v2(
    const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
extern "C" CUresult CUDAAPI __wrap_cuGetProcAddress_v2(
    const char* symbol, void** function, int version, cuuint64_t flags,
    CUdriverProcAddressQueryResult* detail) {
  const char* mutation = std::getenv("GRAPH_EXEC_UPDATE_MUTATION");
  if (mutation && std::strcmp(symbol, "cuGraphExecUpdate") == 0 && (version == 10020 || version == 11999)) {
    if (std::strcmp(mutation, "modern-abi") == 0) {
      return __real_cuGetProcAddress_v2(symbol, function, 12000, flags, detail);
    }
    const auto status = __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
    if (*function && std::strcmp(mutation, "modern-diagnostic") == 0) {
      original = reinterpret_cast<Legacy>(*function);
      *function = reinterpret_cast<void*>(&modern_diagnostic);
    }
    return status;
  }
  return __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
}
