// SPDX-License-Identifier: Apache-2.0
// cp.async beside other data, up to the last byte and over it, in a __shared__ variable with a size of its own and in the memory of the launch. One file for nvcc and for the emulator.
// main IN_LAUNCH MODE: all bytes of the block's object behind the copies.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef CUDA_EMU_NVCC
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif
extern "C" void (*signal(int, void (*)(int)) noexcept)(int);  // tools/inline_ptx.py does not take signal.h
#include <unistd.h>
alignas(128) static thread_local unsigned char room[8192];
// When it stops: the last 8 bytes of the object, which a copy that goes over the end must not have touched.
static const uint32_t* last;
static void at_abort(int) {
  if (last) (void)!write(1, last, 8);
}
#endif

enum { THREADS = 64, LANE = 37, OTHER = 22 };
enum { EACH_IN_ITS_ROW, INTO_THE_NEIGHBOR, INTO_ONE_ROW, OVER_THE_END, ROW_OVER_THE_END, STORED_OVER_THE_END };  // a device ran only the first
enum { WORDS = 4 * (THREADS + 2) + 2 };  // one uint4, the rows, another uint4, and 8 bytes, so that the launch ends in the middle of a uint4
extern __shared__ __align__(16) unsigned char of_the_launch[];
#ifdef CUDA_EMU_NVCC
#define of_the_launch room
#endif

template <bool Launch>
__global__ void kernel(int mode, const uint4* from, uint32_t* out) {
  __shared__ __align__(16) unsigned char fixed[WORDS * 4];
  unsigned char* const all = Launch ? of_the_launch : fixed;
  uint32_t* const words = (uint32_t*)all;
  const int t = threadIdx.x;
  for (int i = t; i < WORDS; i += THREADS) words[i] = 0xC0DE0000u + i;
  __syncthreads();
  unsigned char* const row = all + 16 + 16 * t;
  const unsigned char* const source = (const unsigned char*)&from[t];
  // Of 16 bytes: all, the first or last 8, one word, or two parts with zeros. What is left stays.
  if (t % 5 == 0) __nv_memcpy_async_shared_global_16(row, source, 16);
  if (t % 5 == 1) __nv_memcpy_async_shared_global_8(row + 8 * (t % 2), source, 8);
  if (t % 5 == 2) __nv_memcpy_async_shared_global_4(row + 4 * (t % 4), source + 4, 4);
  if (t % 5 == 3) __nv_memcpy_async_shared_global_8(row, source, 3), __nv_memcpy_async_shared_global_4(row + 12, source + 8, 1);
  if (t == 9 && mode < OVER_THE_END) __nv_memcpy_async_shared_global_8(all + 16 * (THREADS + 2), source, 8);  // the last bytes
  if (mode == INTO_THE_NEIGHBOR && t == LANE) __nv_memcpy_async_shared_global_16(all + 16 + 16 * THREADS, source, 16);  // one row too far
  if (mode == INTO_THE_NEIGHBOR && t == OTHER) out[0] = ((volatile uint32_t*)all)[4 + 4 * THREADS + 2];
  if (mode == INTO_ONE_ROW && t == LANE) __nv_memcpy_async_shared_global_4(all + 16 + 16 * 20 + 12, source, 4);  // lane 20 copies all of that row
  unsigned char* const end = all + 16 * (THREADS + 2);  // 8 bytes are left there
#ifdef CUDA_EMU_NVCC
  if (t == LANE) last = (const uint32_t*)end;
#endif
  if (mode == OVER_THE_END && t == LANE) __nv_memcpy_async_shared_global_16(end, source, 16);
  asm volatile("cp.async.commit_group;" : : : "memory");
  asm volatile("cp.async.wait_group 0;" : : : "memory");
  __syncthreads();
  if (mode == ROW_OVER_THE_END || mode == STORED_OVER_THE_END) {
    uint32_t a, b, c, d;
    unsigned char* const place = t == LANE ? end : row;
    if (mode == ROW_OVER_THE_END) asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"((uint32_t)__cvta_generic_to_shared(place)) : "memory");
    else asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};" : : "r"((uint32_t)__cvta_generic_to_shared(place)), "r"(t), "r"(t), "r"(t), "r"(t) : "memory");
    __syncthreads();
  }
  for (int i = t; i < WORDS; i += THREADS) out[i] = words[i];
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int in_launch = atoi(argv[1]), mode = atoi(argv[2]);
  static uint4 from[THREADS];
  static uint32_t host[WORDS];
  uint32_t x = 7;
  for (uint32_t i = 0; i < 4 * THREADS; ++i) x = x * 1664525u + 1013904223u, ((uint32_t*)from)[i] = x ^ x >> 15;
#ifdef CUDA_EMU_NVCC
  if (mode >= OVER_THE_END) signal(6, at_abort);
  emu::shared_region(room, sizeof room);
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(from, sizeof from);
  emu::register_global_memory(host, sizeof host);
#endif
  emu::run_grid(1, THREADS, 4 * WORDS, [&] { in_launch ? kernel<true>(mode, from, host) : kernel<false>(mode, from, host); });
#else
  uint4* f;
  uint32_t* o;
  if (cudaMalloc(&f, sizeof from) != cudaSuccess || cudaMalloc(&o, sizeof host) != cudaSuccess || cudaMemcpy(f, from, sizeof from, cudaMemcpyHostToDevice) != cudaSuccess) return 3;
  if (in_launch) kernel<true><<<1, THREADS, 4 * WORDS>>>(mode, f, o);
  else kernel<false><<<1, THREADS, 4 * WORDS>>>(mode, f, o);
  if (cudaMemcpy(host, o, sizeof host, cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
#endif
  fwrite(host, 4, WORDS, stdout);
  return fflush(stdout) != 0;
}
