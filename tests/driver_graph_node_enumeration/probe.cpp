// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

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

using Query = CUresult (CUDAAPI *)(CUgraph, CUgraphNode*, size_t*);

static void run(const char* label, Query query, CUgraph graph, const CUgraphNode (&known)[4],
                size_t capacity, bool read_nodes, bool pass_count, CUcontext expected) {
  CUgraphNode output[5] = {known[3], known[3], known[3], known[3], known[3]};
  size_t count = capacity;
  const auto status = query(graph, read_nodes ? output : nullptr, pass_count ? &count : nullptr);
  char code[6] = {};
  for (int i = 0; i < 5; ++i) {
    code[i] = output[i] ? '?' : '0';
    for (int j = 0; j < 4; ++j) {
      if (output[i] == known[j]) code[i] = "ABCS"[j];
    }
  }
  std::printf("%s %d %zu %s %d\n", label, status, count, code, current() == expected);
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph graph, separate, empty;
  CUgraphNode known[4];
  check(cuGraphCreate(&graph, 0));
  check(cuGraphCreate(&separate, 0));
  check(cuGraphCreate(&empty, 0));
  check(cuGraphAddEmptyNode(&known[0], graph, nullptr, 0));
  check(cuGraphAddEmptyNode(&known[1], graph, known, 1));
  check(cuGraphAddEmptyNode(&known[2], graph, nullptr, 0));
  check(cuGraphAddEmptyNode(&known[3], separate, nullptr, 0));
  check(cuCtxCreate(&other, nullptr, 0, device));
  run("other-context", cuGraphGetRootNodes, graph, known, 5, true, true, other);
  clear_current();

  for (Query query : {&cuGraphGetNodes, &cuGraphGetRootNodes}) {
    run("count", query, graph, known, 99, false, true, nullptr);
    clear_current();
    run("oversized", query, graph, known, 5, true, true, nullptr);
    clear_current();
    run("short", query, graph, known, 1, true, true, nullptr);
    clear_current();
    run("zero", query, graph, known, 0, true, true, nullptr);
    clear_current();
    run("empty", query, empty, known, 5, true, true, nullptr);
    clear_current();
    run("null-graph", query, nullptr, known, 5, true, true, nullptr);
    clear_current();
    run("null-count", query, graph, known, 5, true, false, nullptr);
    clear_current();
  }

  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(empty));
  check(cuGraphDestroy(separate));
  check(cuGraphDestroy(graph));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
