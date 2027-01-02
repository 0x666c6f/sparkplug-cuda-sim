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

static void query(const char* label, CUgraphNode node, CUgraph sentinel, CUgraph known,
                  CUcontext expected, bool pass_output = true) {
  CUgraph output = sentinel;
  const auto status = cuGraphChildGraphNodeGetGraph(node, pass_output ? &output : nullptr);
  std::printf("%s %d %d %d %d %d\n", label, status, output == known,
              output == sentinel, output == nullptr, current() == expected);
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph parent, source, sentinel;
  CUgraphNode child, wrong, inner;
  check(cuGraphCreate(&parent, 0));
  check(cuGraphCreate(&source, 0));
  check(cuGraphCreate(&sentinel, 0));
  check(cuGraphAddEmptyNode(&inner, source, nullptr, 0));
  check(cuGraphAddEmptyNode(&wrong, parent, nullptr, 0));
  check(cuGraphAddChildGraphNode(&child, parent, nullptr, 0, source));
  CUgraph known = nullptr;
  check(cuGraphChildGraphNodeGetGraph(child, &known));
  std::printf("embedded-copy %d\n", known && known != source);
  check(cuGraphDestroy(source));
  check(cuCtxCreate(&other, nullptr, 0, device));
  query("other-context", child, sentinel, known, other);
  clear_current();
  query("after-source-destroy", child, sentinel, known, nullptr);
  clear_current();
  query("wrong-node-type", wrong, sentinel, known, nullptr);
  clear_current();
  query("null-node", nullptr, sentinel, known, nullptr);
  query("null-output", child, sentinel, known, nullptr, false);
  query("after-errors", child, sentinel, known, nullptr);
  clear_current();

  check(cuCtxSetCurrent(owner));
  size_t count = 0;
  check(cuGraphGetNodes(known, nullptr, &count));
  std::printf("embedded-count %zu\n", count);
  check(cuGraphDestroy(sentinel));
  check(cuGraphDestroy(parent));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
