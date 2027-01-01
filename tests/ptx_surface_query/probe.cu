// SPDX-License-Identifier: Apache-2.0
// suq.width, suq.height and suq.depth, and suld.b/sust.b with the cache operators .ca, .cg
// and .wt, as inline PTX. nvcc compiles this file unchanged for a GB10; check.py runs it through
// tools/inline_ptx.py against the emulator. Each run prints one line per surface.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "api.h"
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

__global__ void query(cudaSurfaceObject_t s, unsigned* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  unsigned w = 0xDEADBEEFu, h = 0xDEADBEEFu, d = 0xDEADBEEFu;
  asm volatile("suq.width.b32 %0, [%1];" : "=r"(w) : "l"(s));
  asm volatile("suq.height.b32 %0, [%1];" : "=r"(h) : "l"(s));
  asm volatile("suq.depth.b32 %0, [%1];" : "=r"(d) : "l"(s));
  out[0] = w, out[1] = h, out[2] = d;
}

#ifndef PTX_SURFACE_QUERIES_ONLY  // set by check.py while the translator has no cache operators; the GB10 program has the kernel
// Two stores with sust.b.2d.cg and .wt, then four loads with suld.b.2d.ca and .cg of the same and of other texels.
__global__ void cached(cudaSurfaceObject_t s, unsigned* out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  asm volatile("sust.b.2d.cg.b32.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(4), "r"(1), "r"(0xC6000001u) : "memory");
  asm volatile("sust.b.2d.wt.b32.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(8), "r"(2), "r"(0x7E000002u) : "memory");
  unsigned v[4];
  asm volatile("suld.b.2d.ca.b32.trap %0, [%1, {%2, %3}];" : "=r"(v[0]) : "l"(s), "r"(4), "r"(1) : "memory");
  asm volatile("suld.b.2d.cg.b32.trap %0, [%1, {%2, %3}];" : "=r"(v[1]) : "l"(s), "r"(8), "r"(2) : "memory");
  asm volatile("suld.b.2d.ca.b32.trap %0, [%1, {%2, %3}];" : "=r"(v[2]) : "l"(s), "r"(0), "r"(0) : "memory");
  asm volatile("suld.b.2d.cg.b32.trap %0, [%1, {%2, %3}];" : "=r"(v[3]) : "l"(s), "r"(12), "r"(1) : "memory");
  for (int i = 0; i < 4; ++i) out[i] = v[i];
}
#endif

struct Shape { const char* name; int kind, element, w, h, d; };
// Depth is the number of layers, or of layer-faces for cubemaps, for the layered kinds.
static const Shape kShapes[] = {
    {"1d", cudaSurfaceType1D, 4, 5, 1, 1},           {"1d16", cudaSurfaceType1D, 16, 5, 1, 1},
    {"2d", cudaSurfaceType2D, 4, 5, 3, 1},           {"2d16", cudaSurfaceType2D, 16, 5, 3, 1},
    {"3d", cudaSurfaceType3D, 4, 5, 3, 4},           {"a1d", cudaSurfaceType1DLayered, 4, 5, 1, 3},
    {"a2d", cudaSurfaceType2DLayered, 4, 5, 3, 4},   {"cube", cudaSurfaceTypeCubemap, 4, 4, 4, 6},
    {"acube", cudaSurfaceTypeCubemapLayered, 4, 4, 4, 12},
};
static const int kCacheW = 4, kCacheH = 3;
static uint32_t seed(int i) { return 0x5C000000u | uint32_t(i); }

#ifdef __CUDACC__
static void check(cudaError_t e, int line) {
  if (e != cudaSuccess) { printf("cuda_err=%d line=%d\n", int(e), line); exit(1); }
}
#define CHECK(x) check((x), __LINE__)

static cudaArray_t make(const Shape& s) {
  unsigned flags = cudaArraySurfaceLoadStore;
  if (s.kind == cudaSurfaceType1DLayered || s.kind == cudaSurfaceType2DLayered || s.kind == cudaSurfaceTypeCubemapLayered) flags |= cudaArrayLayered;
  if (s.kind == cudaSurfaceTypeCubemap || s.kind == cudaSurfaceTypeCubemapLayered) flags |= cudaArrayCubemap;
  cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, s.element == 16 ? 32 : 0, s.element == 16 ? 32 : 0, s.element == 16 ? 32 : 0, cudaChannelFormatKindUnsigned);
  const bool one = s.kind == cudaSurfaceType1D || s.kind == cudaSurfaceType1DLayered;
  const bool flat = s.kind == cudaSurfaceType1D || s.kind == cudaSurfaceType2D;
  cudaArray_t a = nullptr;
  CHECK(cudaMalloc3DArray(&a, &desc, make_cudaExtent(s.w, one ? 0 : s.h, flat ? 0 : s.d), flags));
  return a;
}

static cudaSurfaceObject_t object(cudaArray_t a) {
  cudaResourceDesc r{};
  r.resType = cudaResourceTypeArray;
  r.res.array.array = a;
  cudaSurfaceObject_t s = 0;
  CHECK(cudaCreateSurfaceObject(&s, &r));
  return s;
}

int main() {
  unsigned* out = nullptr;
  CHECK(cudaMalloc(&out, 4 * sizeof(unsigned)));
  CHECK(cudaMemset(out, 0xEE, 4 * sizeof(unsigned)));
  unsigned host[4];
  for (const Shape& s : kShapes) {
    cudaArray_t a = make(s);
    cudaSurfaceObject_t o = object(a);
    query<<<1, 32>>>(o, out);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(host, out, sizeof host, cudaMemcpyDeviceToHost));
    printf("shape=%s width=%u height=%u depth=%u\n", s.name, host[0], host[1], host[2]);
    CHECK(cudaDestroySurfaceObject(o));
    CHECK(cudaFreeArray(a));
  }
  Shape c{"cache", cudaSurfaceType2D, 4, kCacheW, kCacheH, 1};
  cudaArray_t a = make(c);
  uint32_t words[kCacheW * kCacheH];
  for (int i = 0; i < kCacheW * kCacheH; ++i) words[i] = seed(i);
  CHECK(cudaMemcpy2DToArray(a, 0, 0, words, kCacheW * 4, kCacheW * 4, kCacheH, cudaMemcpyHostToDevice));
  cudaSurfaceObject_t o = object(a);
  cached<<<1, 32>>>(o, out);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(host, out, sizeof host, cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy2DFromArray(words, kCacheW * 4, a, 0, 0, kCacheW * 4, kCacheH, cudaMemcpyDeviceToHost));
  printf("cache loads=%08x,%08x,%08x,%08x array=", host[0], host[1], host[2], host[3]);
  for (int i = 0; i < kCacheW * kCacheH; ++i) printf("%s%08x", i ? "," : "", words[i]);
  printf("\n");
  return 0;
}
#else
int main() {
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  unsigned out[4];
  for (const Shape& s : kShapes) {
    static unsigned char storage[16 * 5 * 3 * 12];
    emu::Surface binding(s.kind, storage, sizeof storage, s.element, s.w, s.h, s.d);
    for (unsigned& v : out) v = 0xDEADBEEFu;
    emu::run_grid(1, 32, 0, [&] { query(binding.object(), out); });
    printf("shape=%s width=%u height=%u depth=%u\n", s.name, out[0], out[1], out[2]);
  }
#ifndef PTX_SURFACE_QUERIES_ONLY
  uint32_t words[kCacheW * kCacheH];
  for (int i = 0; i < kCacheW * kCacheH; ++i) words[i] = seed(i);
  emu::Surface binding(cudaSurfaceType2D, words, sizeof words, 4, kCacheW, kCacheH, 1);
  for (unsigned& v : out) v = 0xDEADBEEFu;
  emu::run_grid(1, 32, 0, [&] { cached(binding.object(), out); });
  printf("cache loads=%08x,%08x,%08x,%08x array=", out[0], out[1], out[2], out[3]);
  for (int i = 0; i < kCacheW * kCacheH; ++i) printf("%s%08x", i ? "," : "", words[i]);
  printf("\n");
#endif
  return 0;
}
#endif
