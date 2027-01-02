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

static CUgraph create(const char* label, CUgraph sentinel, unsigned flags,
                      CUcontext before, bool pass_output = true) {
  CUgraph value = sentinel;
  const auto status = cuGraphCreate(pass_output ? &value : nullptr, flags);
  const bool context_preserved = current() == before;
  std::printf("%s %d %d %d %d\n", label, status, value == sentinel, value == nullptr, context_preserved);
  if (status != CUDA_SUCCESS || value == sentinel) return nullptr;
  return value;
}

static void destroy(const char* label, CUgraph graph, CUcontext before) {
  const auto status = cuGraphDestroy(graph);
  std::printf("%s %d %d\n", label, status, current() == before);
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph sentinel;
  check(cuGraphCreate(&sentinel, 0));
  check(cuCtxCreate(&other, nullptr, 0, device));
  CUgraph foreign = create("create-other", sentinel, 0, other);
  if (!foreign) return 2;
  destroy("destroy-other", foreign, other);
  clear_current();

  CUgraph no_context = create("create-none", sentinel, 0, nullptr);
  if (!no_context) return 2;
  clear_current();
  CUgraph unexpected = create("reserved-flags", sentinel, 1, nullptr);
  if (unexpected) check(cuGraphDestroy(unexpected));
  clear_current();
  (void)create("null-output", sentinel, 0, nullptr, false);
  clear_current();
  destroy("null-graph", nullptr, nullptr);
  clear_current();
  destroy("destroy-none", no_context, nullptr);
  clear_current();
  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(sentinel));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
