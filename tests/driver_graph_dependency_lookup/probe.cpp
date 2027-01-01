// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#ifdef GRAPH_DEPENDENCY_RUNTIME_READS
#include <cuda_runtime_api.h>
#endif
#include <cstdio>
#include <initializer_list>
#ifdef __CUDACC__
#include <cudaTypedefs.h>
#include <type_traits>
#endif

using OldEdges = CUresult (CUDAAPI *)(CUgraph, CUgraphNode*, CUgraphNode*, size_t*);
using NewEdges = CUresult (CUDAAPI *)(CUgraph, CUgraphNode*, CUgraphNode*, CUgraphEdgeData*, size_t*);
using OldNeighbors = CUresult (CUDAAPI *)(CUgraphNode, CUgraphNode*, size_t*);
using NewNeighbors = CUresult (CUDAAPI *)(CUgraphNode, CUgraphNode*, CUgraphEdgeData*, size_t*);
using OldLink = CUresult (CUDAAPI *)(CUgraph, const CUgraphNode*, const CUgraphNode*, size_t);
using NewLink = CUresult (CUDAAPI *)(CUgraph, const CUgraphNode*, const CUgraphNode*,
                                     const CUgraphEdgeData*, size_t);
#ifdef __CUDACC__
static_assert(std::is_same_v<OldEdges, PFN_cuGraphGetEdges_v10000>);
static_assert(std::is_same_v<NewEdges, PFN_cuGraphGetEdges_v12030>);
static_assert(std::is_same_v<OldNeighbors, PFN_cuGraphNodeGetDependencies_v10000>);
static_assert(std::is_same_v<NewNeighbors, PFN_cuGraphNodeGetDependencies_v12030>);
static_assert(std::is_same_v<OldNeighbors, PFN_cuGraphNodeGetDependentNodes_v10000>);
static_assert(std::is_same_v<NewNeighbors, PFN_cuGraphNodeGetDependentNodes_v12030>);
static_assert(std::is_same_v<OldLink, PFN_cuGraphAddDependencies_v10000>);
static_assert(std::is_same_v<NewLink, PFN_cuGraphAddDependencies_v12030>);
static_assert(std::is_same_v<OldLink, PFN_cuGraphRemoveDependencies_v10000>);
static_assert(std::is_same_v<NewLink, PFN_cuGraphRemoveDependencies_v12030>);
#endif

struct Lookup {
  void* function{};
  CUresult status{};
  CUdriverProcAddressQueryResult detail{};
};

static Lookup lookup(const char* name, int version) {
  Lookup result{};
  result.status = cuGetProcAddress(name, &result.function, version, 0, &result.detail);
  return result;
}

template <class Old, class New>
struct Route {
  Old older;
  New newer;
  bool distinct;
};

template <class Old, class New>
static Route<Old, New> route(const char* name) {
  const auto below = lookup(name, 9990);
  const auto older = lookup(name, 10000);
  const auto older_high = lookup(name, 12029);
  const auto newer = lookup(name, 12030);
  const auto newer_high = lookup(name, 13000);
  const bool distinct = older.function && newer.function && older.function != newer.function;
  std::printf("%s: %d %d %d %d %d %d %d %d %d\n", name, int(below.status), int(below.detail),
              int(below.function != nullptr), int(older.status), int(older.detail),
              int(newer.status), int(newer.detail), int(distinct),
              int(older.function && older.function == older_high.function &&
                  newer.function && newer.function == newer_high.function));
  return {reinterpret_cast<Old>(older.function), reinterpret_cast<New>(newer.function), distinct};
}

static bool ok(CUresult status) {
  if (status == CUDA_SUCCESS) return true;
  std::fprintf(stderr, "setup failed: %d\n", int(status));
  return false;
}

static void read_edges(const Route<OldEdges, NewEdges>& edges, CUgraph graph,
                       CUgraphNode from, CUgraphNode to) {
  CUgraphNode read_from{}, read_to{};
  size_t count = 1;
  const auto old_count = edges.older(graph, nullptr, nullptr, &count);
  std::printf("old edge count: %d %zu\n", int(old_count), count);
  count = 1;
  const auto old_status = edges.older(graph, &read_from, &read_to, &count);
  std::printf("old edge read: %d %zu %d %d\n", int(old_status), count,
              read_from == from, read_to == to);
  read_from = read_to = nullptr;
  CUgraphEdgeData metadata{};
  count = 1;
  const auto new_status = edges.newer(graph, &read_from, &read_to, &metadata, &count);
  std::printf("new edge read: %d %zu %d %d %u %u %u\n", int(new_status), count,
              read_from == from, read_to == to, unsigned(metadata.type),
              unsigned(metadata.from_port), unsigned(metadata.to_port));
}

static void read_neighbor(const char* label, const Route<OldNeighbors, NewNeighbors>& api,
                          CUgraphNode node, CUgraphNode expected) {
  CUgraphNode neighbor{};
  size_t count = 1;
  const auto counted = api.older(node, nullptr, &count);
  std::printf("%s old count: %d %zu\n", label, int(counted), count);
  count = 1;
  const auto older = api.older(node, &neighbor, &count);
  std::printf("%s old: %d %zu %d\n", label, int(older), count, neighbor == expected);
  CUgraphEdgeData metadata{};
  neighbor = nullptr;
  count = 1;
  const auto newer = api.newer(node, &neighbor, &metadata, &count);
  std::printf("%s new: %d %zu %d %u %u\n", label, int(newer), count, neighbor == expected,
              unsigned(metadata.type), unsigned(metadata.from_port));
}

static void read_lossy_capacities(const Route<OldEdges, NewEdges>& edges,
                                  const Route<OldNeighbors, NewNeighbors>& deps,
                                  const Route<OldNeighbors, NewNeighbors>& dependents,
                                  CUgraph graph, CUgraphNode from, CUgraphNode to) {
  for (bool modern : {false, true}) {
    CUgraphNode sources[] = {to, to};
    CUgraphNode targets[] = {from, from};
    size_t count = 2;
    const auto edge = modern ? edges.newer(graph, sources, targets, nullptr, &count)
                             : edges.older(graph, sources, targets, &count);
    std::printf("lossy capacity %d edges: %d %zu %d %d %d %d\n", int(modern), int(edge),
                count, sources[0] == to, targets[0] == to, sources[1] == to, targets[1] == from);
    CUgraphNode neighbors[] = {to, to};
    count = 2;
    const auto dependency = modern ? deps.newer(to, neighbors, nullptr, &count)
                                   : deps.older(to, neighbors, &count);
    std::printf("lossy capacity %d deps: %d %zu %d %d\n", int(modern), int(dependency),
                count, neighbors[0] == from, neighbors[1] == to);
    neighbors[0] = neighbors[1] = from;
    count = 2;
    const auto dependent = modern ? dependents.newer(from, neighbors, nullptr, &count)
                                  : dependents.older(from, neighbors, &count);
    std::printf("lossy capacity %d dependents: %d %zu %d %d\n", int(modern), int(dependent),
                count, neighbors[0] == to, neighbors[1] == from);
  }
  CUgraphNode source = to, target = from;
  size_t count = 0;
  const auto empty = edges.older(graph, &source, &target, &count);
  std::printf("lossy zero capacity: %d %zu %d %d\n", int(empty), count, source == to,
              target == from);
}

static void read_mixed(const Route<OldEdges, NewEdges>& edges,
                       const Route<OldNeighbors, NewNeighbors>& deps,
                       const Route<OldNeighbors, NewNeighbors>& dependents,
                       CUgraph graph, CUgraphNode from, CUgraphNode to, CUgraphNode extra) {
  CUgraphNode sources[] = {to, to, to, to}, targets[] = {from, from, from, from};
  size_t count = 4;
  const auto edge_status = edges.older(graph, sources, targets, &count);
  int programmatic = 0, defaults = 0, empty = 0;
  for (size_t i = 0; i != 4; ++i) {
    if (!sources[i] && targets[i] == to) ++programmatic;
    if ((sources[i] == from && targets[i] == extra) ||
        (sources[i] == extra && targets[i] == to)) ++defaults;
    if (!sources[i] && !targets[i]) ++empty;
  }
  std::printf("mixed edges: %d %zu %d %d %d\n", int(edge_status), count, programmatic,
              defaults, empty);
  CUgraphNode neighbors[] = {to, to, to};
  count = 3;
  const auto dependency = deps.older(to, neighbors, &count);
  std::printf("mixed deps: %d %zu %d %d %d\n", int(dependency), count,
              int(neighbors[0] == from || neighbors[1] == from),
              int(neighbors[0] == extra || neighbors[1] == extra), neighbors[2] == to);
  neighbors[0] = neighbors[1] = neighbors[2] = from;
  count = 3;
  const auto dependent = dependents.older(from, neighbors, &count);
  std::printf("mixed dependents: %d %zu %d %d %d\n", int(dependent), count,
              int(neighbors[0] == to || neighbors[1] == to),
              int(neighbors[0] == extra || neighbors[1] == extra), neighbors[2] == from);
}

#ifdef GRAPH_DEPENDENCY_RUNTIME_READS
static CUresult CUDAAPI runtime_edges(CUgraph graph, CUgraphNode* from,
                                     CUgraphNode* to, size_t* count) {
  return static_cast<CUresult>(cudaGraphGetEdges(graph, from, to, nullptr, count));
}

static CUresult CUDAAPI runtime_dependencies(CUgraphNode node, CUgraphNode* out, size_t* count) {
  return static_cast<CUresult>(cudaGraphNodeGetDependencies(node, out, nullptr, count));
}

static CUresult CUDAAPI runtime_dependents(CUgraphNode node, CUgraphNode* out, size_t* count) {
  return static_cast<CUresult>(cudaGraphNodeGetDependentNodes(node, out, nullptr, count));
}
#endif

int main() {
  if (!ok(cuInit(0))) return 1;
  auto edges = route<OldEdges, NewEdges>("cuGraphGetEdges");
  auto deps = route<OldNeighbors, NewNeighbors>("cuGraphNodeGetDependencies");
  auto dependents = route<OldNeighbors, NewNeighbors>("cuGraphNodeGetDependentNodes");
  const auto add = route<OldLink, NewLink>("cuGraphAddDependencies");
  const auto remove = route<OldLink, NewLink>("cuGraphRemoveDependencies");
  if (!(edges.distinct && deps.distinct && dependents.distinct && add.distinct && remove.distinct)) {
    return 0;
  }
#ifdef GRAPH_DEPENDENCY_RUNTIME_READS
  edges.older = &runtime_edges;
  deps.older = &runtime_dependencies;
  dependents.older = &runtime_dependents;
#endif
  CUdevice device{};
  CUcontext ctx{};
  CUmodule module{};
  CUfunction function{};
  CUgraph graph{};
  CUgraphNode from{}, to{};
  const char ptx[] = ".version 8.0\n.target sm_80\n.address_size 64\n"
                     ".visible .entry noop() { ret; }\n";
  if (!ok(cuDeviceGet(&device, 0)) || !ok(cuDevicePrimaryCtxRetain(&ctx, device)) ||
      !ok(cuCtxSetCurrent(ctx)) || !ok(cuModuleLoadData(&module, ptx)) ||
      !ok(cuModuleGetFunction(&function, module, "noop")) || !ok(cuGraphCreate(&graph, 0))) {
    return 1;
  }
  CUDA_KERNEL_NODE_PARAMS kernel{};
  kernel.func = function;
  kernel.gridDimX = kernel.gridDimY = kernel.gridDimZ = 1;
  kernel.blockDimX = kernel.blockDimY = kernel.blockDimZ = 1;
  if (!ok(cuGraphAddKernelNode(&from, graph, nullptr, 0, &kernel)) ||
      !ok(cuGraphAddKernelNode(&to, graph, nullptr, 0, &kernel))) return 1;

  const CUgraphEdgeData default_edge{};
  const auto added_old = add.older(graph, &from, &to, 1);
  std::printf("default add old: %d\n", int(added_old));
  read_edges(edges, graph, from, to);
  read_neighbor("deps", deps, to, from);
  read_neighbor("dependents", dependents, from, to);
  CUgraphNode zero_from{}, zero_to{}, zero_neighbor{};
  size_t zero = 0;
  const auto zero_edge = edges.older(graph, &zero_from, &zero_to, &zero);
  const auto zero_dep = deps.older(to, &zero_neighbor, &zero);
  const auto zero_dependent = dependents.older(from, &zero_neighbor, &zero);
  std::printf("default zero capacity: %d %d %d %zu\n", int(zero_edge), int(zero_dep),
              int(zero_dependent), zero);
  const auto removed_new = remove.newer(graph, &from, &to, &default_edge, 1);
  std::printf("default remove new: %d\n", int(removed_new));
  const auto added_new = add.newer(graph, &from, &to, &default_edge, 1);
  const auto removed_old = remove.older(graph, &from, &to, 1);
  std::printf("default add new, remove old: %d %d\n", int(added_new), int(removed_old));

  CUgraphEdgeData programmatic{};
  programmatic.type = 1;
  programmatic.from_port = 1;
  const auto added_programmatic = add.newer(graph, &from, &to, &programmatic, 1);
  std::printf("programmatic add: %d\n", int(added_programmatic));
  if (added_programmatic == CUDA_SUCCESS) {
    read_edges(edges, graph, from, to);
    read_neighbor("deps", deps, to, from);
    read_neighbor("dependents", dependents, from, to);
    read_lossy_capacities(edges, deps, dependents, graph, from, to);
    const auto old_remove = remove.older(graph, &from, &to, 1);
    size_t count = 0;
    const auto count_after = edges.older(graph, nullptr, nullptr, &count);
    std::printf("programmatic remove old: %d %d %zu\n", int(old_remove), int(count_after), count);
    if (count) {
      const auto new_remove = remove.newer(graph, &from, &to, &programmatic, 1);
      std::printf("programmatic remove new: %d\n", int(new_remove));
    }
  }
  CUgraphNode extra{};
  if (!ok(cuGraphAddKernelNode(&extra, graph, nullptr, 0, &kernel)) ||
      !ok(add.newer(graph, &from, &to, &programmatic, 1)) ||
      !ok(add.older(graph, &extra, &to, 1)) || !ok(add.older(graph, &from, &extra, 1))) {
    return 1;
  }
  read_mixed(edges, deps, dependents, graph, from, to, extra);
  return !(ok(cuGraphDestroy(graph)) && ok(cuModuleUnload(module)) &&
           ok(cuDevicePrimaryCtxRelease(device)));
}
