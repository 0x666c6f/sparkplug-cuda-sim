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

static void type(const char* label, CUgraphNode node, CUcontext expected) {
  CUgraphNodeType value = CU_GRAPH_NODE_TYPE_MEMSET;
  const auto status = cuGraphNodeGetType(node, &value);
  std::printf("%s %d %d %d %d\n", label, status, value == CU_GRAPH_NODE_TYPE_EMPTY,
              value == CU_GRAPH_NODE_TYPE_MEMSET, current() == expected);
}

static void find(const char* label, CUgraphNode node, CUgraph graph, CUgraphNode expected_node,
                 CUgraphNode sentinel, CUcontext expected_context) {
  CUgraphNode value = sentinel;
  const auto status = cuGraphNodeFindInClone(&value, node, graph);
  std::printf("%s %d %d %d %d %d\n", label, status, value == expected_node,
              value == sentinel, value == nullptr, current() == expected_context);
}

int main() {
  check(cuInit(0));
  CUdevice device;
  check(cuDeviceGet(&device, 0));
  CUcontext owner, other;
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph original, clone, unrelated;
  CUgraphNode node, clone_node, unrelated_node;
  check(cuGraphCreate(&original, 0));
  check(cuGraphCreate(&unrelated, 0));
  check(cuGraphAddEmptyNode(&node, original, nullptr, 0));
  check(cuGraphAddEmptyNode(&unrelated_node, unrelated, nullptr, 0));
  check(cuGraphClone(&clone, original));
  check(cuGraphNodeFindInClone(&clone_node, node, clone));
  std::printf("clone-distinct %d\n", clone_node != node);
  check(cuCtxCreate(&other, nullptr, 0, device));
  type("type-other-context", clone_node, other);
  find("find-other-context", node, clone, clone_node, unrelated_node, other);
  clear_current();

  type("type-no-context", clone_node, nullptr);
  clear_current();
  find("find-no-context", node, clone, clone_node, unrelated_node, nullptr);
  clear_current();
  find("wrong-source", unrelated_node, clone, clone_node, node, nullptr);
  clear_current();
  find("wrong-graph", node, unrelated, clone_node, unrelated_node, nullptr);
  clear_current();
  find("null-source", nullptr, clone, clone_node, node, nullptr);
  find("null-graph", node, nullptr, clone_node, unrelated_node, nullptr);
  type("null-node", nullptr, nullptr);
  const auto type_null = cuGraphNodeGetType(node, nullptr);
  const auto find_null = cuGraphNodeFindInClone(nullptr, node, clone);
  std::printf("null-outputs %d %d %d\n", type_null, find_null, current() == nullptr);

  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(unrelated));
  check(cuGraphDestroy(clone));
  check(cuGraphDestroy(original));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
