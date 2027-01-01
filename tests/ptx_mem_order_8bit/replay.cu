// SPDX-License-Identifier: Apache-2.0
// The 432 cases of forms.py: each 8-bit memory-ordered load and store with a data register of 16, 32 and 64 bits, one block of 32 lanes for each,
// and two loops that wait for a byte that the other warp sets. One source for nvcc and for the emulator. replay cases OUT, replay spin OUT.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef CUDA_EMU_NVCC
#include "launch_ex.h"
#include "ptx_traps.h"
#endif
#include "kinds.inc"
constexpr unsigned kLanes = 32, kSlots = kCases * kLanes;

/* Lane t of case n loads byte t of the 32 of its case, or stores a register whose low byte is that byte into byte t of 64 that hold a guard. */
__global__ void cases(const unsigned char* src, unsigned char* dst, uint64_t* out) {
  __shared__ unsigned char s_src[kLanes], s_dst[2 * kLanes];
  const unsigned n = blockIdx.x, t = threadIdx.x;
  s_src[t] = src[n * kLanes + t];
  s_dst[t] = s_dst[kLanes + t] = 0xA5;
  __syncthreads();
  const unsigned char* const gsrc = src + n * kLanes + t;
  unsigned char* const gdst = dst + n * 2 * kLanes + t;
  const unsigned ssrc = unsigned(__cvta_generic_to_shared(&s_src[t])), sdst = unsigned(__cvta_generic_to_shared(&s_dst[t]));
  const uint64_t wide = 0xC3D2E1F00F1E2D00ull ^ (uint64_t(n) << 40) ^ (uint64_t(t) << 16) ^ s_src[t];   // the byte, below bits that must not be stored
  unsigned char* const o = reinterpret_cast<unsigned char*>(out + n * kLanes + t);
  switch (n) {
#include "cases.inc"
  }
  __syncthreads();
  if (kKind[n] == 1) { o[0] = gdst[0]; o[1] = gdst[kLanes]; }   // the byte the store wrote, and a guard byte behind the 32
  if (kKind[n] == 2) { o[0] = s_dst[t]; o[1] = s_dst[kLanes + t]; }
}

/* Lane 0 of warp 0 waits, with no __nanosleep, for a flag byte that lane 0 of warp 1 sets with a release store after a relaxed payload byte; then it
 * reads the payload. Once in global memory at gpu scope with u8 and s8, once in shared memory at cta scope with b8 and s8 in 16-bit registers. */
__global__ void spin(unsigned char* g, uint64_t* out) {
  __shared__ unsigned char s[2];
  const unsigned t = threadIdx.x;
  if (t == 0) s[0] = s[1] = 0;
  __syncthreads();
  const unsigned a = unsigned(__cvta_generic_to_shared(s));
  if (t == 32) {
    asm volatile("st.relaxed.gpu.global.u8 [%0], %1;" :: "l"(g + 1), "r"(0x1F0u) : "memory");
    asm volatile("st.release.gpu.global.u8 [%0], %1;" :: "l"(g), "r"(0x381u) : "memory");
    asm volatile("st.relaxed.cta.shared.b8 [%0], %1;" :: "r"(a + 1), "h"((unsigned short)0x7E9C) : "memory");
    asm volatile("st.release.cta.shared.b8 [%0], %1;" :: "r"(a), "h"((unsigned short)0x5582) : "memory");
  }
  if (t == 0) {
    uint32_t flag; uint64_t payload; unsigned short sflag, spay;
    do asm volatile("ld.acquire.gpu.global.u8 %0, [%1];" : "=r"(flag) : "l"(g) : "memory"); while (flag != 0x81u);
    asm volatile("ld.relaxed.gpu.global.s8 %0, [%1];" : "=l"(payload) : "l"(g + 1) : "memory");
    do asm volatile("ld.acquire.cta.shared.s8 %0, [%1];" : "=h"(sflag) : "r"(a) : "memory"); while (sflag != 0xFF82u);
    asm volatile("ld.relaxed.cta.shared.b8 %0, [%1];" : "=h"(spay) : "r"(a + 1) : "memory");
    out[0] = flag; out[1] = payload; out[2] = sflag; out[3] = spay;
  }
}

/* Byte t of case n: its own bits, and in some lanes the bytes at the edges of the sign: 0x80, 0xFF, 0x7F, 0x00 and 0x01. */
static unsigned char byte(unsigned n, unsigned t) {
  static const unsigned char edge[8] = {0, 0x80, 0xFF, 0x7F, 0x00, 0x01, 0, 0};
  if (t % 8 >= 1 && t % 8 <= 5) return edge[t % 8];
  uint64_t x = (n * 32ull + t + 1) * 0x9E3779B97F4A7C15ull; x ^= x >> 29;
  return (unsigned char)(x >> 56);
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const bool cases_mode = !strcmp(argv[1], "cases");
  static unsigned char host[kSlots];
  static uint64_t got[kSlots];
  for (unsigned n = 0; n < kCases; ++n) for (unsigned t = 0; t < kLanes; ++t) host[n * kLanes + t] = byte(n, t);
  unsigned char *src, *dst; uint64_t* out;
  const size_t words = cases_mode ? kSlots : 4;
  if (cudaMalloc(&src, sizeof host) || cudaMalloc(&dst, 2 * sizeof host) || cudaMalloc(&out, words * 8) || cudaMemcpy(src, host, sizeof host, cudaMemcpyHostToDevice) ||
      cudaMemset(dst, 0xA5, 2 * sizeof host) || cudaMemset(out, 0xA5, words * 8)) return 3;
#ifdef CUDA_EMU_NVCC
  alignas(128) static unsigned char region[65536];
  emu::shared_region(region, sizeof region);
#endif
  if (cases_mode) {
#ifdef CUDA_EMU_NVCC
    emu::run_grid(dim3(kCases), dim3(kLanes), 0, [&] { cases(src, dst, out); });
#else
    cases<<<kCases, kLanes>>>(src, dst, out);
#endif
  } else {
    if (cudaMemset(dst, 0, 2)) return 3;
#ifdef CUDA_EMU_NVCC
    emu::run_grid(dim3(1), dim3(64), 0, [&] { spin(dst, out); });
#else
    spin<<<1, 64>>>(dst, out);
#endif
  }
  if (cudaDeviceSynchronize() || cudaMemcpy(got, out, words * 8, cudaMemcpyDeviceToHost)) return 5;
  FILE* file = fopen(argv[2], "wb");
  return file && fwrite(got, 8, words, file) == words && !fclose(file) ? 0 : 6;
}
