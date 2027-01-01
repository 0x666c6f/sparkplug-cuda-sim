// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdlib>
#include <cstring>

using Legacy = CUresult (CUDAAPI *)(CUgraphExec*, CUgraph, CUgraphNode*, char*, size_t);
static Legacy original_instantiate;

static CUresult CUDAAPI keep_log(CUgraphExec* exec, CUgraph graph, CUgraphNode* error,
                                 char* log, size_t size) {
  const char sentinel = log && size ? log[0] : '\0';
  const auto status = original_instantiate(exec, graph, error, log, size);
  if (log && size) log[0] = sentinel;
  return status;
}

extern "C" CUresult CUDAAPI __real_cuGetProcAddress_v2(
    const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
extern "C" CUresult CUDAAPI __wrap_cuGetProcAddress_v2(
    const char* symbol, void** function, int version, cuuint64_t flags,
    CUdriverProcAddressQueryResult* detail) {
  const char* mutation = std::getenv("GRAPH_INSTANTIATE_MUTATION");
  if (mutation && std::strcmp(symbol, "cuGraphInstantiate") == 0) {
    if (std::strcmp(mutation, "alias-flags") == 0 && version == 13000) {
      return __real_cuGetProcAddress_v2("cuGraphInstantiateWithFlags",
                                      function, version, flags, detail);
    }
    if (std::strcmp(mutation, "collapse-legacy") == 0 && version == 10000) {
      return __real_cuGetProcAddress_v2(symbol, function, 11000, flags, detail);
    }
    if (std::strcmp(mutation, "keep-log") == 0 && version == 10000) {
      const auto status = __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
      if (status == CUDA_SUCCESS && *function) {
        original_instantiate = reinterpret_cast<Legacy>(*function);
        *function = reinterpret_cast<void*>(&keep_log);
      }
      return status;
    }
  }
  return __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
}
