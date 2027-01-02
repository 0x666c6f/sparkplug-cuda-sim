// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <chrono>
#include <climits>
#include <thread>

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

static std::atomic<int> ordinary{0};
static std::atomic<int> boundary{0};

static void CUDA_CB done(void* data) {
  static_cast<std::atomic<int>*>(data)->fetch_add(1);
}

static void result(const char* label, CUresult status, CUcontext expected) {
  std::printf("%s %d %d\n", label, status, current() == expected);
}

static int completed(const std::atomic<int>& counter) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (counter.load() == 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return counter.load();
}

int main() {
  check(cuInit(0));
  CUdevice device;
  CUcontext owner, other;
  check(cuDeviceGet(&device, 0));
  check(cuCtxCreate(&owner, nullptr, 0, device));
  CUgraph graph, limit_graph;
  CUuserObject object, limit_object;
  check(cuGraphCreate(&graph, 0));
  check(cuGraphCreate(&limit_graph, 0));
  check(cuUserObjectCreate(&object, &ordinary, done, 1, CU_USER_OBJECT_NO_DESTRUCTOR_SYNC));
  check(cuUserObjectCreate(&limit_object, &boundary, done, 1, CU_USER_OBJECT_NO_DESTRUCTOR_SYNC));
  check(cuGraphRetainUserObject(limit_graph, limit_object, 1, CU_GRAPH_USER_OBJECT_MOVE));
  check(cuCtxCreate(&other, nullptr, 0, device));
  result("retain-other", cuGraphRetainUserObject(graph, object, 1, 0), other);
  clear_current();
  result("move-no-context", cuGraphRetainUserObject(graph, object, 1, CU_GRAPH_USER_OBJECT_MOVE), nullptr);
  clear_current();
  result("retain-zero", cuGraphRetainUserObject(graph, object, 0, 0), nullptr);
  result("retain-flags", cuGraphRetainUserObject(graph, object, 1, 2), nullptr);
  result("release-zero", cuGraphReleaseUserObject(graph, object, 0), nullptr);
  result("partial-release", cuGraphReleaseUserObject(graph, object, 1), nullptr);
  clear_current();
  std::printf("before-final %d\n", ordinary.load());
  result("final-release", cuGraphReleaseUserObject(graph, object, 1), nullptr);
  clear_current();
  std::printf("ordinary-destroyed %d\n", completed(ordinary));

  const CUresult oversize = cuGraphReleaseUserObject(limit_graph, limit_object, static_cast<unsigned>(INT_MAX) + 1);
  result("oversized-release", oversize, nullptr);
  clear_current();
  if (oversize == CUDA_ERROR_INVALID_VALUE) {
    std::printf("boundary-before-valid %d\n", boundary.load());
    result("boundary-valid-release", cuGraphReleaseUserObject(limit_graph, limit_object, 1), nullptr);
    clear_current();
    std::printf("boundary-destroyed %d\n", completed(boundary));
  }
  check(cuCtxSetCurrent(owner));
  check(cuGraphDestroy(limit_graph));
  check(cuGraphDestroy(graph));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
