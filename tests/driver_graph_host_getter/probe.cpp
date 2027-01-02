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

static void CUDA_CB fn(void*) {}
static void CUDA_CB sentinel_fn(void*) {}
static int payload, sentinel;

static void query(const char* label, CUgraphNode node, CUcontext expected, bool pass_output = true) {
  CUDA_HOST_NODE_PARAMS output{sentinel_fn, &sentinel};
  const auto status = cuGraphHostNodeGetParams(node, pass_output ? &output : nullptr);
  std::printf("%s %d %d %d %d %d %d\n", label, status, output.fn == fn, output.userData == &payload,
              output.fn == sentinel_fn, output.userData == &sentinel, current() == expected);
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph source, clone;
  CUgraphNode original, host, wrong;
  check(cuGraphCreate(&source, 0));
  CUDA_HOST_NODE_PARAMS params{fn, &payload};
  check(cuGraphAddHostNode(&original, source, nullptr, 0, &params));
  check(cuGraphClone(&clone, source));
  check(cuGraphNodeFindInClone(&host, original, clone));
  check(cuGraphAddEmptyNode(&wrong, clone, nullptr, 0));
  check(cuGraphDestroy(source));
  check(cuCtxCreate(&other, nullptr, 0, device));
  query("other-context", host, other);
  clear_current();
  query("source-destroyed", host, nullptr);
  clear_current();
  query("wrong-type", wrong, nullptr);
  clear_current();
  query("null-node", nullptr, nullptr);
  query("null-output", host, nullptr, false);
  query("after-errors", host, nullptr);
  clear_current();
  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(clone));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
