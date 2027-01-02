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

template<class Params>
static void query(const char* label, CUresult (CUDAAPI *get)(CUgraphNode, Params*),
                  CUgraphNode node, CUcontext expected, bool pass_output = true) {
  CUexternalSemaphore sentinel_sem = nullptr;
  Params output{};
  output.extSemArray = &sentinel_sem;
  output.numExtSems = 73;
  const auto status = get(node, pass_output ? &output : nullptr);
  std::printf("%s %d %u %d %d %d %d\n", label, status, output.numExtSems,
              output.extSemArray != nullptr, output.paramsArray != nullptr,
              output.extSemArray == &sentinel_sem, current() == expected);
}

template<class Params>
static void cases(CUresult (CUDAAPI *get)(CUgraphNode, Params*), CUgraphNode node, CUgraphNode opposite) {
  query("no-context", get, node, nullptr);
  clear_current();
  query("wrong-type", get, opposite, nullptr);
  clear_current();
  query("null-node", get, nullptr, nullptr);
  clear_current();
  query("null-output", get, node, nullptr, false);
  clear_current();
  query("after-errors", get, node, nullptr);
  clear_current();
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph graph;
  CUgraphNode sig, wait;
  check(cuGraphCreate(&graph, 0));
  CUDA_EXT_SEM_SIGNAL_NODE_PARAMS sig_params{};
  CUDA_EXT_SEM_WAIT_NODE_PARAMS wait_params{};
  check(cuGraphAddExternalSemaphoresSignalNode(&sig, graph, nullptr, 0, &sig_params));
  check(cuGraphAddExternalSemaphoresWaitNode(&wait, graph, nullptr, 0, &wait_params));
  check(cuCtxCreate(&other, nullptr, 0, device));
  query("signal-other", cuGraphExternalSemaphoresSignalNodeGetParams, sig, other);
  query("wait-other", cuGraphExternalSemaphoresWaitNodeGetParams, wait, other);
  clear_current();
  cases(cuGraphExternalSemaphoresSignalNodeGetParams, sig, wait);
  cases(cuGraphExternalSemaphoresWaitNodeGetParams, wait, sig);
  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(graph));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
