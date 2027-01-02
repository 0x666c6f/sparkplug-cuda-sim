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

static void clone_case(const char* label, CUgraph source, CUgraph sentinel, CUgraphNode node,
                       CUcontext owner, CUcontext expected, bool pass_output = true) {
  CUgraph output = sentinel;
  const auto status = cuGraphClone(pass_output ? &output : nullptr, source);
  const bool kept = current() == expected;
  int mapped = 0;
  if (status == CUDA_SUCCESS && output && output != source && output != sentinel) {
    check(cuCtxSetCurrent(owner));
    CUgraphNode mapped_node = nullptr;
    check(cuGraphNodeFindInClone(&mapped_node, node, output));
    CUgraphNodeType kind;
    check(cuGraphNodeGetType(mapped_node, &kind));
    mapped = mapped_node != node && kind == CU_GRAPH_NODE_TYPE_EMPTY;
    check(cuGraphDestroy(output));
  }
  std::printf("%s %d %d %d %d %d\n", label, status, output == sentinel, output == nullptr, kept, mapped);
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph graph, sentinel;
  CUgraphNode empty;
  check(cuGraphCreate(&graph, 0));
  check(cuGraphCreate(&sentinel, 0));
  check(cuGraphAddEmptyNode(&empty, graph, nullptr, 0));
  check(cuCtxCreate(&other, nullptr, 0, device));
  clone_case("other-context", graph, sentinel, empty, owner, other);
  clear_current();
  clone_case("no-context", graph, sentinel, empty, owner, nullptr);
  clear_current();
  clone_case("null-graph", nullptr, sentinel, empty, owner, nullptr);
  clear_current();
  clone_case("null-output", graph, sentinel, empty, owner, nullptr, false);
  clear_current();
  clone_case("after-errors", graph, sentinel, empty, owner, nullptr);
  clear_current();
  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(sentinel));
  check(cuGraphDestroy(graph));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
