// SPDX-License-Identifier: Apache-2.0
// The 1,284 spellings of forms.py, one block of 32 lanes for each, every lane on a word of its own, and a release/acquire handoff between two
// warps through them. One source for nvcc and for the emulator. replay forms OUT, replay handoff OUT.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef CUDA_EMU_NVCC
#include "ptx_traps.h"
#endif
#include "kinds.inc"
constexpr unsigned kLanes = 32, kSlots = kForms * kLanes;

/* Lane t of form n: the old value it gets (the guard behind it for a red), and the word after the operation. */
__global__ void forms(const uint64_t* init, const uint64_t* bv, const uint64_t* cv, uint64_t* g, uint64_t* out) {
  __shared__ uint64_t s[kLanes];
  const unsigned n = blockIdx.x, t = threadIdx.x, i = n * kLanes + t;
  s[t] = init[i];
  __syncthreads();
  const uint64_t b = bv[i], c = cv[i];
  uint64_t* const gw = g + i;
  const unsigned sw = unsigned(__cvta_generic_to_shared(&s[t]));
  unsigned char* const o = reinterpret_cast<unsigned char*>(out + 2 * i);
  switch (n) {
#include "cases.inc"
  }
  __syncthreads();
  out[2 * i + 1] = kKind[n] == 1 ? g[i] : s[t];
  (void)c;
}

/* Lane 0 of warp 1 gives a payload and then a flag; lane 0 of warp 0 waits for the flag, with no __nanosleep, and then takes the payload. Once in
 * global memory, once in shared memory, each step by a spelling of the table. */
__global__ void handoff(uint64_t* g, uint64_t* out) {
  __shared__ uint64_t s[2];
  const unsigned t = threadIdx.x;
  if (t == 0) s[0] = s[1] = 0;
  __syncthreads();
  const unsigned a = unsigned(__cvta_generic_to_shared(s));
  if (t == 32) {
    uint64_t old;
    asm volatile("atom.relaxed.global.exch.b64 %0, [%1], %2;" : "=l"(old) : "l"(g + 1), "l"(0x8000000000000001ull) : "memory");
    asm volatile("red.release.cluster.global.add.u32 [%0], %1;" :: "l"(g), "r"(1u) : "memory");
    asm volatile("atom.cta.shared.xor.b64 %0, [%1], %2;" : "=l"(old) : "r"(a + 8), "l"(0x7FF0000000000001ull) : "memory");
    asm volatile("red.release.shared::cta.or.b32 [%0], %1;" :: "r"(a), "r"(0x80000000u) : "memory");
  }
  if (t == 0) {
    uint32_t flag, sflag; uint64_t payload, spay;
    do asm volatile("atom.acquire.global.or.b32 %0, [%1], %2;" : "=r"(flag) : "l"(g), "r"(0u) : "memory"); while (flag != 1u);
    asm volatile("atom.cluster.global.add.u64 %0, [%1], %2;" : "=l"(payload) : "l"(g + 1), "l"(0ull) : "memory");
    do asm volatile("atom.acquire.cluster.shared.max.u32 %0, [%1], %2;" : "=r"(sflag) : "r"(a), "r"(0u) : "memory"); while (sflag != 0x80000000u);
    asm volatile("atom.gpu.shared::cta.and.b64 %0, [%1], %2;" : "=l"(spay) : "r"(a + 8), "l"(~0ull) : "memory");
    out[0] = flag; out[1] = payload; out[2] = sflag; out[3] = spay;
  }
}

static uint64_t value(unsigned n, unsigned t, unsigned k) {
  uint64_t x = ((n * 32ull + t) * 3 + k + 1) * 0x9E3779B97F4A7C15ull; x ^= x >> 29;
  switch ((t + k) % 8) {
    case 1: return 0; case 2: return ~0ull; case 3: return 1ull << 63; case 4: return 0x7FFFFFFFull; case 5: return 0x80000000ull; case 6: return 1;
  }
  return x;
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const bool forms_mode = !strcmp(argv[1], "forms");
  static uint64_t init[kSlots], bv[kSlots], cv[kSlots], got[2 * kSlots];
  for (unsigned n = 0; n < kForms; ++n)
    for (unsigned t = 0; t < kLanes; ++t) {
      const unsigned i = n * kLanes + t;
      const uint64_t m = value(n, t, 0);
      bv[i] = t % 4 == 3 ? m : value(n, t, 1);   // some lanes at the bound, and cas lanes that compare equal
      cv[i] = value(n, t, 2);
      init[i] = kWide[n] ? m : (0xA5A5A5A5ull << 32 | (m & 0xFFFFFFFFull));
    }
  uint64_t *d_init, *d_b, *d_c, *g, *out;
  const size_t words = forms_mode ? 2 * kSlots : 4;
  if (cudaMalloc(&d_init, sizeof init) || cudaMalloc(&d_b, sizeof bv) || cudaMalloc(&d_c, sizeof cv) || cudaMalloc(&g, sizeof init) || cudaMalloc(&out, words * 8) ||
      cudaMemcpy(d_init, init, sizeof init, cudaMemcpyHostToDevice) || cudaMemcpy(d_b, bv, sizeof bv, cudaMemcpyHostToDevice) ||
      cudaMemcpy(d_c, cv, sizeof cv, cudaMemcpyHostToDevice) || cudaMemcpy(g, init, sizeof init, cudaMemcpyHostToDevice) || cudaMemset(out, 0xA5, words * 8)) return 3;
#ifdef CUDA_EMU_NVCC
  alignas(128) static unsigned char region[65536];
  emu::shared_region(region, sizeof region);
#endif
  if (forms_mode) {
#ifdef CUDA_EMU_NVCC
    emu::run_grid(dim3(kForms), dim3(kLanes), 0, [&] { forms(d_init, d_b, d_c, g, out); });
#else
    forms<<<kForms, kLanes>>>(d_init, d_b, d_c, g, out);
#endif
  } else {
    if (cudaMemset(g, 0, 16)) return 3;
#ifdef CUDA_EMU_NVCC
    emu::run_grid(dim3(1), dim3(64), 0, [&] { handoff(g, out); });
#else
    handoff<<<1, 64>>>(g, out);
#endif
  }
  if (cudaDeviceSynchronize() || cudaMemcpy(got, out, words * 8, cudaMemcpyDeviceToHost)) return 5;
  FILE* file = fopen(argv[2], "wb");
  return file && fwrite(got, 8, words, file) == words && !fclose(file) ? 0 : 6;
}
