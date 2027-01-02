// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

#include <cstddef>
#include <cstdio>
#include <cstring>

namespace cg = cooperative_groups;
constexpr unsigned tile_size = 32;
constexpr unsigned window = 64;

// The byte-count overload accepts a templated size carrying its alignment.
template <std::size_t Alignment>
struct aligned {
  std::size_t value;
  __device__ constexpr operator std::size_t() const { return value; }
};

__global__ void probe(const unsigned char* source, unsigned char* output,
                      unsigned offset, unsigned count) {
  alignas(16) __shared__ unsigned char destination[window];
  const auto block = cg::this_thread_block();
  const auto tile = cg::tiled_partition<tile_size>(block);
  const unsigned lane = threadIdx.x;
  destination[lane] = static_cast<unsigned char>(0xc0u + lane);
  block.sync();
  if (tile.meta_group_rank() == 0) {
    cg::memcpy_async(tile, static_cast<void*>(destination + offset),
                     static_cast<const void*>(source + 16), aligned<8>{count});
    cg::wait(tile);
  }
  block.sync();
  output[lane] = destination[lane];
}

int main(int argc, char** argv) {
  unsigned offset = 16, count = 8;
  if (argc == 2 && std::strcmp(argv[1], "rounded-length") == 0)
    count = 16;
  else if (argc == 2 && std::strcmp(argv[1], "shifted-destination") == 0)
    offset = 24;
  else if (argc != 1)
    return 2;

  alignas(16) static unsigned char source[window], output[window];
  for (unsigned index = 0; index < window; ++index)
    source[index] = static_cast<unsigned char>(0x40u + index);
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  emu::run_grid(1, 2 * tile_size, 0, [&] { probe(source, output, offset, count); });
  return std::fwrite(output, 1, sizeof output, stdout) == sizeof output && !std::fflush(stdout) ? 0 : 1;
}
