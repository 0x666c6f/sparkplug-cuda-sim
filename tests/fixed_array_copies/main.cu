// SPDX-License-Identifier: Apache-2.0
// cp.async, ldmatrix, stmatrix and an mbarrier in __shared__ variables with a size of their own. One file for nvcc and for the emulator.
// main FORM EARLY: the words of 64 threads. With EARLY 1 a lane reads or loads what it has not waited for, and with EARLY 2 form 0 copies into global memory: no device ran either.
// With LAUNCH_MEMORY the same places are in the shared memory of the launch.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_pipeline.h>
#ifdef CUDA_EMULATOR_TRANSLATE_PTX
#include "ptx_traps.h"
#endif
#ifdef CUDA_EMU_NVCC
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif
alignas(128) static thread_local unsigned char room[8192];
#endif

enum { THREADS = 64, PLACES = 1280, FORMS = 7 };
enum { SIXTEEN, PIPELINE, TWO_OF_FOUR, PTX, LDMATRIX, STMATRIX, MBARRIER };

#ifdef LAUNCH_MEMORY
extern __shared__ __align__(16) unsigned char of_the_launch[];
#ifdef CUDA_EMU_NVCC
#define of_the_launch room
#endif
#endif

__global__ void kernel(int form, int early, const uint4* from, uint32_t* out) {
#ifdef LAUNCH_MEMORY
  uint4* const rows = (uint4*)of_the_launch;
  __mbarrier_t* const bar = (__mbarrier_t*)(of_the_launch + 1024);
#else
  __shared__ uint4 rows[THREADS];
  __shared__ __mbarrier_t one;
  __mbarrier_t* const bar = &one;
#endif
  const int t = threadIdx.x;
  uint32_t* const o = out + 4 * t;
  uint4 v = make_uint4(0, 0, 0, 0);
  volatile uint32_t* const mine = (volatile uint32_t*)&rows[t];
  nvcuda::experimental::pipeline pipe;
  if (form == LDMATRIX || form == STMATRIX || form == TWO_OF_FOUR) rows[t] = from[t];
  if (form == MBARRIER && t == 0) __mbarrier_init(bar, THREADS);
  if (!(early && form == LDMATRIX)) __syncthreads();
  if (form == SIXTEEN) __nv_memcpy_async_shared_global_16(early == 2 ? (void*)o : &rows[t], &from[t], 16);
  if (form == PIPELINE || form == MBARRIER) nvcuda::experimental::memcpy_async(rows[t], from[t], pipe);
  if (form == TWO_OF_FOUR) __nv_memcpy_async_shared_global_4((uint32_t*)&rows[t] + 1, &from[t ^ 1].z, 2);
  if (form == PTX) asm volatile("cp.async.cg.shared.global [%0],[%1],16;" : : "r"((uint32_t)__cvta_generic_to_shared(&rows[t])), "l"(&from[t]) : "memory");
  if (form == LDMATRIX) {
    // Lanes 8r to 8r + 7 give the rows of matrix r: those of the other warp.
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"((uint32_t)__cvta_generic_to_shared(&rows[t ^ 32])) : "memory");
  }
  if (form == STMATRIX) {
    const uint4 w = from[t];
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};" : : "r"((uint32_t)__cvta_generic_to_shared(&rows[t])), "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w) : "memory");
  }
  if (form < LDMATRIX || form == MBARRIER) {
    if (early == 1 && t == 37) v.x = mine[1];
    if (form == MBARRIER) {
      __pipeline_arrive_on(bar);
      const uint64_t token = __mbarrier_arrive(bar);
      while (!__mbarrier_test_wait(bar, token)) {}
      v = rows[t ^ 33];  // the end of the phase is behind all copies, so no other barrier is needed
    } else {
      pipe.commit();
      pipe.wait_prior<0>();
    }
  }
  if (!(early && form == STMATRIX) && form != MBARRIER) __syncthreads();
  if (form != LDMATRIX && form != MBARRIER) v = rows[t ^ 33];
  o[0] = v.x, o[1] = v.y, o[2] = v.z, o[3] = v.w;
  __syncthreads();
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int form = atoi(argv[1]), early = atoi(argv[2]);
  static uint4 from[THREADS];
  static uint32_t host[4 * THREADS];
  uint32_t x = 1;
  for (uint32_t i = 0; i < 4 * THREADS; ++i) x = x * 1664525u + 1013904223u, ((uint32_t*)from)[i] = x ^ x >> 15;
#ifdef CUDA_EMU_NVCC
  emu::shared_region(room, sizeof room);
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(from, sizeof from);
  emu::register_global_memory(host, sizeof host);
#endif
  emu::run_grid(1, THREADS, PLACES, [&] { kernel(form, early, from, host); });
#else
  uint4* f;
  uint32_t* o;
  if (cudaMalloc(&f, sizeof from) != cudaSuccess || cudaMalloc(&o, sizeof host) != cudaSuccess || cudaMemcpy(f, from, sizeof from, cudaMemcpyHostToDevice) != cudaSuccess) return 3;
  kernel<<<1, THREADS, PLACES>>>(form, early, f, o);
  if (cudaMemcpy(host, o, sizeof host, cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
#endif
  fwrite(host, 4, 4 * THREADS, stdout);
  return fflush(stdout) != 0;
}
