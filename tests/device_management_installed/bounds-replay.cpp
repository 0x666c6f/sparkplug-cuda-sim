// SPDX-License-Identifier: Apache-2.0
// The edges of cudaDeviceSetLimit on a GB10: the largest stack size and persisting L2 size it takes, and how the printf FIFO, the heap and the
// stack round sizes near SIZE_MAX. bounds-replay.cpp: bounds.cu (GPU gate 2410) on the installed emulator; --wrong asks each size one higher.
#include <cuda_runtime.h>
#include <last_error.h>
#include <cstring>
#include <initializer_list>
#include <cstdint>
#include <cstdio>

static int wrong = 0;
static bool takes(cudaLimit l, size_t v) {
  const bool ok = cudaDeviceSetLimit(l, v + size_t(wrong)) == cudaSuccess;
  cudaGetLastError();
  return ok;
}
static size_t largest(cudaLimit l, size_t lo, size_t hi) {  // lo is taken, hi is not
  while (hi - lo > 1) { const size_t mid = lo + (hi - lo) / 2; (takes(l, mid) ? lo : hi) = mid; }
  return lo;
}
static void show(const char* what, cudaLimit l, size_t v) {
  const int e = cudaDeviceSetLimit(l, v + size_t(wrong)); const int last = cudaGetLastError();
  size_t got = 777; const int g = cudaDeviceGetLimit(&got, l); cudaGetLastError();
  printf("%s %zu: error %d last %d, get error %d value %zu\n", what, v, e, last, g, got);
}

int main(int argc, char** argv) {
  wrong = argc > 1 && !std::strcmp(argv[1], "--wrong");
  cudaFree(nullptr);
  const size_t stack = largest(cudaLimitStackSize, 65536, size_t(1) << 20);
  printf("largest stack %zu\n", stack);
  for (size_t v : {stack - 1, stack, stack + 1}) show("stack", cudaLimitStackSize, v);
  const size_t l2 = largest(cudaLimitPersistingL2CacheSize, 1, size_t(1) << 31);
  printf("largest persisting L2 %zu\n", l2);
  for (size_t v : {l2 - 1, l2, l2 + 1}) show("persisting L2", cudaLimitPersistingL2CacheSize, v);
  for (cudaLimit l : {cudaLimitPrintfFifoSize, cudaLimitMallocHeapSize, cudaLimitStackSize}) {
    for (size_t v : {SIZE_MAX, SIZE_MAX - 1, SIZE_MAX - 15, SIZE_MAX - 16, SIZE_MAX - 255, SIZE_MAX - 256, SIZE_MAX / 2, SIZE_MAX / 2 + 1, size_t(1) << 40}) {
      char what[32]; snprintf(what, sizeof what, "limit %d", int(l)); show(what, l, v);
    }
  }
}
