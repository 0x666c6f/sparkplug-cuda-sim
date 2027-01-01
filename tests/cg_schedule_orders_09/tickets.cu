// SPDX-License-Identifier: Apache-2.0
// The control of the cg_schedule_orders folders: tickets in the order the tiles arrive. In 8 blocks of 64 threads, the
// thread of rank 0 of each tile of 16 takes a ticket with atomicAdd on one global counter and the tile shares it with
// shfl. CUDA promises no order of the blocks or warps, so the tickets may differ from one schedule to another, and
// orders.py has to see that they do.
#ifndef __CUDACC__
#define CUDA_EMU_ATOMICS
#include "cuda_builtins.h"
#else
#include <cuda_runtime.h>
#endif
#include <cooperative_groups.h>
#include <cstdio>

namespace cg = cooperative_groups;
constexpr unsigned blocks = 8, threads = 64, tiles = blocks * threads / 16;

__global__ void tickets(unsigned* counter, unsigned* out) {
  const auto tile = cg::tiled_partition<16>(cg::this_thread_block());
  unsigned ticket = 0;
  if (tile.thread_rank() == 0) ticket = atomicAdd(counter, 1u);
  ticket = tile.shfl(ticket, 0);
  if (tile.thread_rank() == 0) out[(blockIdx.x * threads + threadIdx.x) / 16] = ticket;
}

int main() {
  static unsigned host[1 + tiles];
  unsigned* data = host;
#ifdef __CUDACC__
  cudaMalloc(&data, sizeof host);
  cudaMemset(data, 0, sizeof host);
#endif
#ifdef __CUDACC__
  tickets<<<blocks, threads>>>(data, data + 1);
  if (cudaDeviceSynchronize() != cudaSuccess) return 2;
  cudaMemcpy(host, data, sizeof host, cudaMemcpyDeviceToHost);
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, threads, 0, [&] { tickets(data, data + 1); });
#endif
  std::printf("TICKETS");
  for (unsigned t = 0; t < tiles; ++t) std::printf(" %u", host[1 + t]);
  std::printf("\n");
  return host[0] == tiles ? 0 : 1;
}
