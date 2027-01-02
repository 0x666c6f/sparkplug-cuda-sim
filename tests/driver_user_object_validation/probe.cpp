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

static std::atomic<int> destroyed{0};
static std::atomic<int> destroyed_boundary{0};
static std::atomic<int> destroyed_sentinel{0};

static void CUDA_CB done(void* data) {
  static_cast<std::atomic<int>*>(data)->fetch_add(1);
}

static void result(const char* label, CUresult status, CUcontext expected) {
  std::printf("%s %d %d\n", label, status, current() == expected);
}

static CUuserObject create(const char* label, CUuserObject sentinel, std::atomic<int>* counter,
                           CUhostFn callback, unsigned count, unsigned flags) {
  CUuserObject out = sentinel;
  const auto status = cuUserObjectCreate(&out, counter, callback, count, flags);
  std::printf("%s %d %d %d %d\n", label, status, current() == nullptr, out == sentinel, out == nullptr);
  return status == CUDA_SUCCESS && out != sentinel ? out : nullptr;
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
  constexpr unsigned flag = CU_USER_OBJECT_NO_DESTRUCTOR_SYNC;
  constexpr unsigned oversize = static_cast<unsigned>(INT_MAX) + 1;
  CUuserObject sentinel = nullptr;
  check(cuUserObjectCreate(&sentinel, &destroyed_sentinel, done, 1, flag));
  check(cuCtxCreate(&other, nullptr, 0, device));
  clear_current();

  (void)create("no-destructor", sentinel, &destroyed, nullptr, 1, flag);
  (void)create("zero-initial", sentinel, &destroyed, done, 0, flag);
  (void)create("missing-flags", sentinel, &destroyed, done, 1, 0);
  auto object = create("create-no-context", sentinel, &destroyed, done, 1, flag);
  if (!object) return 2;
  clear_current();
  check(cuCtxSetCurrent(other));
  result("retain-other", cuUserObjectRetain(object, 1), other);
  clear_current();
  result("retain-no-context", cuUserObjectRetain(object, 1), nullptr);
  clear_current();
  result("retain-zero", cuUserObjectRetain(object, 0), nullptr);
  result("retain-oversize", cuUserObjectRetain(object, oversize), nullptr);
  result("release-zero", cuUserObjectRelease(object, 0), nullptr);
  result("release-oversize", cuUserObjectRelease(object, oversize), nullptr);
  result("partial-release", cuUserObjectRelease(object, 2), nullptr);
  clear_current();
  std::printf("before-final %d\n", destroyed.load());
  result("release-final", cuUserObjectRelease(object, 1), nullptr);
  clear_current();
  std::printf("ordinary-destroyed %d\n", completed(destroyed));

  auto boundary = create("wide-initial", sentinel, &destroyed_boundary, done, oversize, flag);
  if (!boundary) return 2;
  clear_current();
  result("release-int-max", cuUserObjectRelease(boundary, INT_MAX), nullptr);
  clear_current();
  std::printf("boundary-before-final %d\n", destroyed_boundary.load());
  result("boundary-final", cuUserObjectRelease(boundary, 1), nullptr);
  clear_current();
  std::printf("boundary-destroyed %d\n", completed(destroyed_boundary));

  check(cuCtxSetCurrent(owner));
  check(cuUserObjectRelease(sentinel, 1));
  check(cuCtxDestroy(other));
  check(cuCtxDestroy(owner));
}
