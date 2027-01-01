// SPDX-License-Identifier: Apache-2.0
// main KIND HOW: the words of three blocks go to stdout.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
enum { THREADS = 64 };
__device__ uint32_t arrays(int which, int how);
__global__ void kernel(int which, int how, uint32_t* out) { out[blockIdx.x * THREADS + threadIdx.x] = arrays(which, how); }
#ifdef CUDA_EMU_NVCC
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif
alignas(128) static thread_local unsigned char room[4096];
#endif
__shared__ uint32_t of_the_other_file[THREADS];

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int which = atoi(argv[1]), how = atoi(argv[2]);
  uint32_t host[3 * THREADS] = {};
#ifdef CUDA_EMU_NVCC
  emu::shared_region(room, sizeof room);
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(host, sizeof host);
#endif
  emu::run_grid(3, THREADS, 0, [&] { kernel(which, how, host); });
#else
  uint32_t* out;
  if (cudaMalloc(&out, sizeof host) != cudaSuccess) return 3;
  kernel<<<3, THREADS>>>(which, how, out);
  if (cudaMemcpy(host, out, sizeof host, cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
#endif
  fwrite(host, 4, 3 * THREADS, stdout);
  return fflush(stdout) != 0;
}
