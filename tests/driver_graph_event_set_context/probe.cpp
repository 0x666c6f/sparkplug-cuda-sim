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

using Setter = CUresult (CUDAAPI *)(CUgraphNode, CUevent);
using Getter = CUresult (CUDAAPI *)(CUgraphNode, CUevent*);

static void set(const char* label, Setter setter, Getter get, CUgraphNode node, CUevent event,
                CUgraphNode live, CUgraphNode peer, Getter peer_get, CUevent original, CUevent replacement,
                CUcontext expected, CUcontext owner) {
  const auto status = setter(node, event);
  const bool same = current() == expected;
  check(cuCtxSetCurrent(owner));
  CUevent observed = nullptr, unchanged = nullptr;
  check(get(live, &observed));
  check(peer_get(peer, &unchanged));
  std::printf("%s %d %d %d %d %d\n", label, status, same,
              observed == original, observed == replacement, unchanged == original);
  clear_current();
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph graph;
  CUgraphNode record, wait;
  CUevent original, replacement;
  check(cuEventCreate(&original, CU_EVENT_DISABLE_TIMING));
  check(cuGraphCreate(&graph, 0));
  check(cuGraphAddEventRecordNode(&record, graph, nullptr, 0, original));
  check(cuGraphAddEventWaitNode(&wait, graph, &record, 1, original));
  check(cuCtxCreate(&other, nullptr, 0, device));
  check(cuEventCreate(&replacement, CU_EVENT_DISABLE_TIMING));
  clear_current();

  const Setter setters[] = {cuGraphEventRecordNodeSetEvent, cuGraphEventWaitNodeSetEvent};
  const Getter getters[] = {cuGraphEventRecordNodeGetEvent, cuGraphEventWaitNodeGetEvent};
  const CUgraphNode nodes[] = {record, wait};
  for (int i = 0; i < 2; ++i) {
    check(cuCtxSetCurrent(other));
    set("other-context", setters[i], getters[i], nodes[i], replacement, nodes[i], nodes[1-i], getters[1-i],
        original, replacement, other, owner);
    set("wrong-kind", setters[i], getters[i], nodes[1-i], replacement, nodes[i], nodes[1-i], getters[1-i],
        original, replacement, nullptr, owner);
    set("null-event", setters[i], getters[i], nodes[i], nullptr, nodes[i], nodes[1-i], getters[1-i],
        original, replacement, nullptr, owner);
    set("null-node", setters[i], getters[i], nullptr, replacement, nodes[i], nodes[1-i], getters[1-i],
        original, replacement, nullptr, owner);
    set("no-context", setters[i], getters[i], nodes[i], original, nodes[i], nodes[1-i], getters[1-i],
        original, replacement, nullptr, owner);
  }

  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(graph));
  check(cuEventDestroy(original));
  check(cuCtxSetCurrent(other));
  check(cuEventDestroy(replacement));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
