// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <initializer_list>

using Legacy = CUresult (CUDAAPI *)(CUgraphExec*, CUgraph, CUgraphNode*, char*, size_t);
using Flags = CUresult (CUDAAPI *)(CUgraphExec*, CUgraph, unsigned long long);

static void* lookup(const char* name, int version) {
  void* pointer = nullptr;
  CUdriverProcAddressQueryResult status{};
  const auto result = cuGetProcAddress(name, &pointer, version, 0, &status);
  std::printf("lookup %s %d %d %d %d\n", name, version, result, status, pointer != nullptr);
  return pointer;
}

static void probe_legacy(Legacy instantiate, const char* label, CUgraph graph,
                         bool output, size_t log_size, bool diagnostics = true) {
  const auto sentinel = reinterpret_cast<CUgraphNode>(1);
  CUgraphNode error = sentinel;
  CUgraphExec exec{};
  char log[8] = "abcdefg";
  const auto status = instantiate(output ? &exec : nullptr, graph, diagnostics ? &error : nullptr, diagnostics ? log : nullptr, log_size);
  std::printf("legacy %s %d %d %d %d %d %d\n", label, status, exec != nullptr,
              error == nullptr, error == sentinel, static_cast<unsigned char>(log[0]),
              static_cast<unsigned char>(log[1]));
  if (exec) {
    const auto launch = cuGraphLaunch(exec, nullptr);
    const auto sync = cuCtxSynchronize();
    const auto destroy = cuGraphExecDestroy(exec);
    if (launch || sync || destroy) std::printf("exec failure %d %d %d\n", launch, sync, destroy);
  }
}

int main() {
  CUdevice dev{};
  CUcontext ctx{};
  CUgraph graph{};
  if (cuInit(0) || cuDeviceGet(&dev, 0) || cuDevicePrimaryCtxRetain(&ctx, dev) ||
      cuCtxSetCurrent(ctx) || cuGraphCreate(&graph, 0)) return 1;
  lookup("cuGraphInstantiate", 9999);
  auto legacy = lookup("cuGraphInstantiate", 10000);
  auto legacy2 = lookup("cuGraphInstantiate", 11000);
  auto legacy_last = lookup("cuGraphInstantiate", 11039);
  auto flags = lookup("cuGraphInstantiate", 11040);
  auto current = lookup("cuGraphInstantiate", 13000);
  lookup("cuGraphInstantiateWithFlags", 11039);
  auto named_flags = lookup("cuGraphInstantiateWithFlags", 11040);
  lookup("cuGraphInstantiate_v2", 11000);
  if (!legacy || !legacy2 || !legacy_last || !flags || !current) return 2;
  std::printf("identity %d %d %d %d %d\n", legacy != legacy2,
              legacy2 == legacy_last, legacy_last != flags, flags == current,
              named_flags == flags);
  const auto direct = reinterpret_cast<void*>(&cuGraphInstantiate);
  if (legacy == direct || legacy2 == direct || current == direct ||
      legacy == named_flags || legacy2 == named_flags || current == named_flags) return 3;
  auto older = reinterpret_cast<Legacy>(legacy);
  auto newer = reinterpret_cast<Legacy>(legacy2);
  probe_legacy(older, "old-empty", graph, true, 8);
  probe_legacy(newer, "new-empty", graph, true, 8);
  probe_legacy(reinterpret_cast<Legacy>(current), "current-empty", graph, true, 8);
  probe_legacy(older, "old-zero-log", graph, true, 0);
  probe_legacy(newer, "new-zero-log", graph, true, 0);
  probe_legacy(older, "old-null-graph", nullptr, true, 8);
  probe_legacy(newer, "new-null-graph", nullptr, true, 8);
  probe_legacy(older, "old-null-exec", graph, false, 8);
  probe_legacy(newer, "new-null-exec", graph, false, 8);
  probe_legacy(newer, "omitted-diagnostics", graph, true, 0, false);
  probe_legacy(newer, "sized-null-log", graph, true, 8, false);
  if (named_flags) {
    for (auto flag : {0ULL, 1ULL << 63}) {
      CUgraphExec exec{};
      const auto status = reinterpret_cast<Flags>(named_flags)(&exec, graph, flag);
      std::printf("flags %llu %d %d\n", flag, status, exec != nullptr);
      if (exec && cuGraphExecDestroy(exec)) return 4;
    }
  }
  CUgraphExec direct_exec{};
  const auto direct_status = cuGraphInstantiateWithFlags(&direct_exec, graph, 0);
  std::printf("direct-flags %d %d\n", direct_status, direct_exec != nullptr);
  if (direct_exec && cuGraphExecDestroy(direct_exec)) return 4;
  if (cuGraphDestroy(graph) || cuCtxSetCurrent(nullptr) || cuDevicePrimaryCtxRelease(dev)) return 5;
}
