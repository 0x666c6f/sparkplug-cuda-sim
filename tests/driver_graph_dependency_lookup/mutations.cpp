// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdlib>
#include <cstring>

using OldEdges = CUresult (CUDAAPI *)(CUgraph, CUgraphNode*, CUgraphNode*, size_t*);
static OldEdges original_edges;

static CUresult CUDAAPI mask_lossy_edges(CUgraph graph, CUgraphNode* from,
                                         CUgraphNode* to, size_t* count) {
  const auto status = original_edges(graph, from, to, count);
  return status == CUDA_ERROR_LOSSY_QUERY ? CUDA_SUCCESS : status;
}

extern "C" CUresult CUDAAPI __real_cuGetProcAddress_v2(
    const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
extern "C" CUresult CUDAAPI __wrap_cuGetProcAddress_v2(
    const char* symbol, void** function, int version, cuuint64_t flags,
    CUdriverProcAddressQueryResult* detail) {
  const char* mutation = std::getenv("GRAPH_DEPENDENCY_LOOKUP_MUTATION");
  if (!mutation || !symbol || std::strcmp(symbol, "cuGraphGetEdges") != 0 ||
      version < 10000 || version >= 12030) {
    return __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
  }
  if (std::strcmp(mutation, "alias-old-to-new") == 0) {
    return __real_cuGetProcAddress_v2(symbol, function, 12030, flags, detail);
  }

  const auto status = __real_cuGetProcAddress_v2(symbol, function, version, flags, detail);
  if (std::strcmp(mutation, "mask-lossy-edge-query") == 0 && status == CUDA_SUCCESS &&
      function && *function) {
    original_edges = reinterpret_cast<OldEdges>(*function);
    *function = reinterpret_cast<void*>(&mask_lossy_edges);
  }
  return status;
}
