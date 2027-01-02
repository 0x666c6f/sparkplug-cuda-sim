// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#ifdef __CUDACC__
#include <cuda/pipeline>
#include <cuda_runtime.h>
#endif

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cg = cooperative_groups;
constexpr unsigned tile_size = 32;
constexpr unsigned window = 64;
constexpr unsigned source_offset = 20;
constexpr unsigned destination_offset = 12;
constexpr unsigned alignment = 4;
static_assert(source_offset % alignment == 0 && destination_offset % alignment == 0);

#ifdef __CUDACC__
template <std::size_t N>
using aligned_count = cuda::aligned_size_t<N>;
#else
template <std::size_t N>
struct aligned_count {
  std::size_t value;
  __device__ constexpr operator std::size_t() const { return value; }
};
#endif

__global__ void probe(const unsigned char* source, unsigned char* output, unsigned count) {
  alignas(16) __shared__ unsigned char destination[window];
  const auto block = cg::this_thread_block();
  const auto tile = cg::tiled_partition<tile_size>(block);
  const unsigned lane = threadIdx.x;
  destination[lane] = static_cast<unsigned char>(0xc0u + lane);
  block.sync();
  if (tile.meta_group_rank() == 0) {
    cg::memcpy_async(tile, static_cast<void*>(destination + destination_offset),
                     static_cast<const void*>(source + source_offset),
                     aligned_count<alignment>{count});
    cg::wait(tile);
  }
  block.sync();
  output[lane] = destination[lane];
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}
#endif

int main(int argc, char** argv) {
  unsigned count = 20;
  if (argc == 2 && std::strcmp(argv[1], "short-12") == 0)
    count = 12;
  else if (argc == 2 && std::strcmp(argv[1], "short-16") == 0)
    count = 16;
  else if (argc == 2 && std::strcmp(argv[1], "overcopy-24") == 0)
    count = 24;
  else if (argc != 1)
    return 2;

  alignas(16) static unsigned char source[window], output[window];
  for (unsigned index = 0; index < window; ++index)
    source[index] = static_cast<unsigned char>(0x40u + index);
#ifdef __CUDACC__
  unsigned char *device_source, *device_output;
  check(cudaMalloc(&device_source, sizeof source));
  check(cudaMalloc(&device_output, sizeof output));
  check(cudaMemcpy(device_source, source, sizeof source, cudaMemcpyHostToDevice));
  probe<<<1, 2 * tile_size>>>(device_source, device_output, count);
  check(cudaGetLastError());
  check(cudaMemcpy(output, device_output, sizeof output, cudaMemcpyDeviceToHost));
  check(cudaFree(device_output));
  check(cudaFree(device_source));
#else
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(1, 2 * tile_size, 0, [&] { probe(source, output, count); });
#endif
  return std::fwrite(output, 1, sizeof output, stdout) == sizeof output && !std::fflush(stdout) ? 0 : 1;
}
