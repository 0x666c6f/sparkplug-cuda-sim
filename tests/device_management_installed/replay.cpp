// SPDX-License-Identifier: Apache-2.0
// Runtime device management on a GB10: odd ordinals and null outputs, every cudaLimit through cudaDeviceSetLimit/cudaDeviceGetLimit,
// the runtime cache configuration, what cudaDeviceReset puts back, and null outputs of cudaDeviceGetStreamPriorityRange.
// replay.cpp: program.cu (GPU gate 2405) on the installed emulator. --wrong: ordinals, limit values and cache settings one higher, a stack limit
// before the first read, no reset, no error before the reset, and the priority outputs swapped. Each part must then differ.
#include <cuda_runtime.h>
#include <last_error.h>  // cudaGetLastError, which the installed C API does not export yet
#include <cstring>
#include <initializer_list>
#include <climits>
#include <cstdint>
#include <cstdio>

#define LAST(what, call) do { const int e_ = int(call); const int l_ = int(cudaGetLastError()); printf("%s: error %d, last %d\n", what, e_, l_); } while (0)

static void limits(const char* when) {
  for (int l = 0; l <= 12; ++l) {
    size_t v = 777; const int e = cudaDeviceGetLimit(&v, cudaLimit(l)); cudaGetLastError();
    printf("%s limit %d: error %d value %zu\n", when, l, e, e ? 0 : v);
  }
  cudaFuncCache c = cudaFuncCache(9); const int e = cudaDeviceGetCacheConfig(&c); printf("%s cache: error %d value %d\n", when, e, int(c));
}

static int wrong = 0;
int main(int argc, char** argv) {
  wrong = argc > 1 && !std::strcmp(argv[1], "--wrong");
  if (wrong) cudaDeviceSetLimit(cudaLimitStackSize, 4096);
  int d = -5;
  for (int ordinal : {-1, 1, 2, INT_MAX, INT_MIN, 0}) {
    char what[64]; snprintf(what, sizeof what, "set device %d", ordinal);
    LAST(what, cudaSetDevice(ordinal + wrong));
    d = -5; const int e = cudaGetDevice(&d); printf("then get device: error %d device %d\n", e, d);
  }
  LAST("get device null", cudaGetDevice(nullptr));
  limits("initial");
  const size_t values[] = {0, 1, 17, 1000, 4096, 65536, size_t(1) << 20, size_t(1) << 31, SIZE_MAX};
  for (int l = 0; l <= 12; ++l) for (size_t v : values) {
    const int e = cudaDeviceSetLimit(cudaLimit(l), v + size_t(wrong)); const int last = cudaGetLastError();
    size_t got = 777; const int g = cudaDeviceGetLimit(&got, cudaLimit(l)); cudaGetLastError();
    printf("set limit %d %zu: error %d last %d, get error %d value %zu\n", l, v, e, last, g, g ? 0 : got);
  }
  LAST("get limit null", cudaDeviceGetLimit(nullptr, cudaLimitStackSize));
  for (int c : {0, 1, 2, 3, 4, -1}) {
    char what[64]; snprintf(what, sizeof what, "set cache %d", c);
    LAST(what, cudaDeviceSetCacheConfig(cudaFuncCache(c + wrong)));
    cudaFuncCache got = cudaFuncCache(9); const int e = cudaDeviceGetCacheConfig(&got); printf("then cache: error %d value %d\n", e, int(got));
  }
  LAST("get cache null", cudaDeviceGetCacheConfig(nullptr));
  // settings, then a reset
  cudaDeviceSetLimit(cudaLimitStackSize, 4096); cudaDeviceSetLimit(cudaLimitPrintfFifoSize, size_t(1) << 21);
  cudaDeviceSetLimit(cudaLimitMallocHeapSize, size_t(1) << 24); cudaDeviceSetCacheConfig(cudaFuncCachePreferL1);
  if (!wrong) cudaSetDevice(1);  // an error before the reset
  LAST("reset", wrong ? cudaSuccess : cudaDeviceReset());
  d = -5;
  {  // the call first, then its output
    const int e = int(cudaGetDevice(&d));
    printf("after reset get device: error %d device %d\n", e, d);
  }
  limits("after reset");
  int lo = 7, hi = 7;
  LAST("priority range null least", wrong ? cudaDeviceGetStreamPriorityRange(&hi, nullptr) : cudaDeviceGetStreamPriorityRange(nullptr, &hi));
  printf("priority greatest %d\n", hi);
  LAST("priority range null greatest", cudaDeviceGetStreamPriorityRange(&lo, nullptr));
  printf("priority least %d\n", lo);
  LAST("priority range both null", cudaDeviceGetStreamPriorityRange(nullptr, nullptr));
  int n = -5; LAST("device count", cudaGetDeviceCount(&n)); printf("count %d\n", n);
}
