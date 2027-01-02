// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "setup CUDA status %d\n", status);
    std::exit(1);
  }
}

static CUcontext current() {
  CUcontext ctx = nullptr;
  check(cuCtxGetCurrent(&ctx));
  return ctx;
}

static void clear_current() {
  for (int i = 0; i < 4; ++i) {
    if (!current()) return;
    CUcontext ctx = nullptr;
    check(cuCtxPopCurrent(&ctx));
  }
  std::abort();
}

static void CUDA_CB old_fn(void*) {}
static void CUDA_CB new_fn(void*) {}
static int old_data, new_data;

static void set(const char* label, CUgraphNode node, const CUDA_HOST_NODE_PARAMS* params,
                CUgraphNode live, CUcontext expected_context, CUcontext owner) {
  const auto status = cuGraphHostNodeSetParams(node, params);
  const bool same = current() == expected_context;
  check(cuCtxSetCurrent(owner));
  CUDA_HOST_NODE_PARAMS actual{};
  check(cuGraphHostNodeGetParams(live, &actual));
  std::printf("%s %d %d %d %d %d %d\n", label, status, same,
              actual.fn == old_fn, actual.userData == &old_data,
              actual.fn == new_fn, actual.userData == &new_data);
  clear_current();
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph graph;
  CUgraphNode host, wrong;
  CUDA_HOST_NODE_PARAMS original{old_fn, &old_data}, replacement{new_fn, &new_data};
  CUDA_HOST_NODE_PARAMS bad{nullptr, &new_data};
  check(cuGraphCreate(&graph, 0));
  check(cuGraphAddHostNode(&host, graph, nullptr, 0, &original));
  check(cuGraphAddEmptyNode(&wrong, graph, nullptr, 0));
  check(cuCtxCreate(&other, nullptr, 0, device));
  set("other-context", host, &replacement, host, other, owner);
  set("wrong-kind", wrong, &original, host, nullptr, owner);
  set("null-function", host, &bad, host, nullptr, owner);
  set("null-params", host, nullptr, host, nullptr, owner);
  set("null-node", nullptr, &original, host, nullptr, owner);
  set("no-context", host, &original, host, nullptr, owner);
  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(graph));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
