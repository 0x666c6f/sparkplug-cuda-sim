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

using Add = CUresult (CUDAAPI *)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, CUevent);
using Get = CUresult (CUDAAPI *)(CUgraphNode, CUevent*);

static CUgraphNode add(const char* label, Add create, CUgraph graph, const CUgraphNode* deps,
                       size_t count, CUevent event, CUgraphNode sentinel, CUcontext expected,
                       bool pass_output = true) {
  CUgraphNode output = sentinel;
  const auto status = create(pass_output ? &output : nullptr, graph, deps, count, event);
  std::printf("%s %d %d %d %d\n", label, status, output == sentinel, output == nullptr, current() == expected);
  return status == CUDA_SUCCESS && output != sentinel ? output : nullptr;
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph graph, different;
  CUgraphNode prior, sentinel;
  CUevent event;
  check(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING));
  check(cuGraphCreate(&graph, 0));
  check(cuGraphCreate(&different, 0));
  check(cuGraphAddEmptyNode(&prior, graph, nullptr, 0));
  check(cuGraphAddEmptyNode(&sentinel, different, nullptr, 0));
  check(cuCtxCreate(&other, nullptr, 0, device));
  clear_current();

  const Add creates[] = {cuGraphAddEventRecordNode, cuGraphAddEventWaitNode};
  const Get getters[] = {cuGraphEventRecordNodeGetEvent, cuGraphEventWaitNodeGetEvent};
  for (int i = 0; i < 2; ++i) {
    check(cuCtxSetCurrent(other));
    (void)add("other-context", creates[i], graph, &prior, 1, event, sentinel, other);
    clear_current();
    (void)add("wrong-dependency", creates[i], graph, &sentinel, 1, event, sentinel, nullptr);
    clear_current();
    (void)add("null-graph", creates[i], nullptr, nullptr, 0, event, sentinel, nullptr);
    clear_current();
    (void)add("null-event", creates[i], graph, nullptr, 0, nullptr, sentinel, nullptr);
    clear_current();
    (void)add("null-output", creates[i], graph, nullptr, 0, event, sentinel, nullptr, false);
    clear_current();
    auto last = add("after-errors", creates[i], graph, &prior, 1, event, sentinel, nullptr);
    clear_current();
    if (!last) return 2;
    check(cuCtxSetCurrent(owner));
    CUevent got = nullptr;
    size_t count = 0, deps = 0;
    check(getters[i](last, &got));
    check(cuGraphGetNodes(graph, nullptr, &count));
    check(cuGraphNodeGetDependencies(last, nullptr, nullptr, &deps));
    std::printf("graph %zu %zu %d\n", count, deps, got == event);
    clear_current();
  }
  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(different));
  check(cuGraphDestroy(graph));
  check(cuEventDestroy(event));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
