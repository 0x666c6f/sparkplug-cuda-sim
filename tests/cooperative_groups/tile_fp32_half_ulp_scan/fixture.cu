// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/scan.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cg = cooperative_groups;
constexpr unsigned lanes = 32;
constexpr unsigned width = 4;

struct Record {
  std::uint32_t before;
  std::uint32_t after;
  std::uint32_t rank;
  std::uint32_t size;
  std::uint32_t source_rank;
  std::uint32_t input;
  std::uint32_t inclusive;
  std::uint32_t exclusive;
};
static_assert(sizeof(Record) == 32);

__global__ void sweep(Record* records, bool wrong_rank_input) {
  const auto tile = cg::tiled_partition<width>(cg::this_thread_block());
  if (tile.meta_group_rank() != 0) return;

  constexpr std::uint32_t inputs[width]{0x3f800000u, 0x33800000u, 0x33800000u, 0xbf800000u};
  const unsigned rank = tile.thread_rank();
  const unsigned source_rank = wrong_rank_input ? (rank + 1) % width : rank;
  const std::uint32_t bits = inputs[source_rank];
  const float operand = __uint_as_float(bits);
  auto& record = records[threadIdx.x];
  record.rank = rank;
  record.size = tile.size();
  record.source_rank = source_rank;
  record.input = bits;
  record.inclusive = __float_as_uint(cg::inclusive_scan(tile, operand, cg::plus<float>{}));
  record.exclusive = __float_as_uint(cg::exclusive_scan(tile, operand, cg::plus<float>{}));
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(1);
  }
}
#endif

int main(int argc, char** argv) {
  const bool wrong_rank_input = argc == 2 && std::strcmp(argv[1], "wrong-rank-input") == 0;
  if (argc != 1 && !wrong_rank_input) return 2;

  Record records[lanes];
  for (unsigned lane = 0; lane < lanes; ++lane)
    records[lane] = {0x53170000u + lane, 0xbcda0000u + lane, 0xffffffffu, 0xffffffffu,
                     0xf0000000u + lane, 0xd4a00000u + lane, 0xd4b00000u + lane, 0xd4c00000u + lane};

#ifdef __CUDACC__
  Record* device = nullptr;
  check(cudaMalloc(&device, sizeof records));
  check(cudaMemcpy(device, records, sizeof records, cudaMemcpyHostToDevice));
  sweep<<<1, lanes>>>(device, wrong_rank_input);
  check(cudaGetLastError());
  check(cudaMemcpy(records, device, sizeof records, cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  alignas(128) static unsigned char shared[8192];
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(1, lanes, 0, [&] { sweep(records, wrong_rank_input); });
#endif
  return std::fwrite(records, sizeof records, 1, stdout) == 1 && std::fflush(stdout) == 0 ? 0 : 1;
}
