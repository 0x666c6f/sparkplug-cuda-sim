// SPDX-License-Identifier: Apache-2.0
// reduce_store_async(group, T* dst, value, op), CUDA 13.5's overload for a plain pointer, into global and __shared__ memory.
// Warp 0 of each 64-thread block runs 15 cases on one group: tiles of 1..32 threads in blocks 0..5, a coalesced group of six masks
// in blocks 6..11. Each lane passes a pointer to its own word, so only the word of the thread of rank 0 may change. Warp 1 fills
// the __shared__ words with sentinels and copies them out after the block barrier; with "early" it copies them before the barrier.
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cg = cooperative_groups;
using Word = std::uint32_t;
constexpr unsigned blocks = 12;
constexpr unsigned threads = 64;
constexpr unsigned cases = 15;
constexpr unsigned words = cases * 32;  // one word per case and lane

__host__ __device__ Word mix(unsigned block, unsigned test, unsigned lane) {
  Word h = lane * 0x9e3779b1u + test * 0x85ebca77u + block * 0xc2b2ae3du + 0x27d4eb2fu;
  h ^= h >> 15;
  h *= 0x2c1b3c6du;
  h ^= h >> 12;
  h *= 0x297a2d39u;
  h ^= h >> 15;
  return h;
}

__host__ __device__ Word sentinel(unsigned block, unsigned space, unsigned slot) {
  return 0xa5000000u | block << 16 | space << 15 | slot;
}

// Cases 0..5 are int, 6..11 unsigned, with plus, less, greater, bit_and, bit_or and bit_xor; 12..14 are float with plus, less, greater.
__host__ __device__ Word input(unsigned block, unsigned test, unsigned lane) {
  const Word h = mix(block, test, lane);
  if (test % 6 == 3 && test < 12) return h | h << 1 | h >> 3 | 0x10000001u;
  if (test < 12) return h;
  if (h % 17 == 0) return h & 0x80000000u;  // a signed zero
  return (h & 0x80000000u) | (112u + (h >> 1) % 32) << 23 | (h >> 9 & 0x7fffffu);
}

template <class T>
__device__ T as(Word w) {
  T t;
  std::memcpy(&t, &w, sizeof t);
  return t;
}

template <class T, template <class> class Op, class G>
__device__ void store(const G& group, Word* base, unsigned block, unsigned test, unsigned lane) {
  T* destination = reinterpret_cast<T*>(base + test * 32 + lane);
  cg::reduce_store_async(group, destination, as<T>(input(block, test, lane)), Op<T>{});
}

template <class G>
__device__ void run(const G& group, Word* base, unsigned block, unsigned lane) {
  store<int, cg::plus>(group, base, block, 0, lane);
  store<int, cg::less>(group, base, block, 1, lane);
  store<int, cg::greater>(group, base, block, 2, lane);
  store<int, cg::bit_and>(group, base, block, 3, lane);
  store<int, cg::bit_or>(group, base, block, 4, lane);
  store<int, cg::bit_xor>(group, base, block, 5, lane);
  store<unsigned, cg::plus>(group, base, block, 6, lane);
  store<unsigned, cg::less>(group, base, block, 7, lane);
  store<unsigned, cg::greater>(group, base, block, 8, lane);
  store<unsigned, cg::bit_and>(group, base, block, 9, lane);
  store<unsigned, cg::bit_or>(group, base, block, 10, lane);
  store<unsigned, cg::bit_xor>(group, base, block, 11, lane);
  store<float, cg::plus>(group, base, block, 12, lane);
  store<float, cg::less>(group, base, block, 13, lane);
  store<float, cg::greater>(group, base, block, 14, lane);
}

template <unsigned N>
__device__ void tiles(Word* global, Word* shared, unsigned block, unsigned lane) {
  const auto tile = cg::tiled_partition<N>(cg::this_thread_block());
  run(tile, global, block, lane);
  run(tile, shared, block, lane);
  tile.sync();
}

__global__ void kernel(Word* out, bool early) {
  constexpr Word masks[] = {0xffffffffu, 0x81040102u, 0x40000820u, 0x00020000u, 0xaaaaaaaau, 0x7ffffffeu};
  __shared__ Word shared[words];
  const unsigned block = blockIdx.x;
  const unsigned thread = threadIdx.x;
  const unsigned lane = thread % 32;
  Word* global = out + block * 2 * words;
  if (thread >= 32)
    for (unsigned slot = lane; slot < words; slot += 32) shared[slot] = sentinel(block, 1, slot);
  __syncthreads();
  if (thread >= 32 && early)
    for (unsigned slot = lane; slot < words; slot += 32) global[words + slot] = shared[slot];
  if (early) __syncthreads();
  if (thread < 32) {
    switch (block) {
      case 0: tiles<1>(global, shared, block, lane); break;
      case 1: tiles<2>(global, shared, block, lane); break;
      case 2: tiles<4>(global, shared, block, lane); break;
      case 3: tiles<8>(global, shared, block, lane); break;
      case 4: tiles<16>(global, shared, block, lane); break;
      case 5: tiles<32>(global, shared, block, lane); break;
      default:
        if (masks[block - 6] >> lane & 1) {
          const auto group = cg::coalesced_threads();
          run(group, global, block, lane);
          run(group, shared, block, lane);
          group.sync();
        }
    }
  }
  if (!early) __syncthreads();
  if (thread >= 32 && !early)
    for (unsigned slot = lane; slot < words; slot += 32) global[words + slot] = shared[slot];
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
  const bool early = argc == 2 && !std::strcmp(argv[1], "early");
  if (argc > 2 || (argc == 2 && !early)) return 2;
  static Word observed[blocks * 2 * words];
  for (unsigned block = 0; block < blocks; ++block)
    for (unsigned slot = 0; slot < 2 * words; ++slot) observed[block * 2 * words + slot] = sentinel(block, 0, slot);
#ifdef __CUDACC__
  Word* out;
  check(cudaMalloc(&out, sizeof observed));
  check(cudaMemcpy(out, observed, sizeof observed, cudaMemcpyHostToDevice));
  kernel<<<blocks, threads>>>(out, early);
  check(cudaGetLastError());
  check(cudaMemcpy(observed, out, sizeof observed, cudaMemcpyDeviceToHost));
  check(cudaFree(out));
#else
  alignas(128) static unsigned char region[16384];
  emu::shared_region(region, sizeof region);
  emu::run_grid(blocks, threads, 0, [&] { kernel(observed, early); });
#endif
  return std::fwrite(observed, 1, sizeof observed, stdout) == sizeof observed && !std::fflush(stdout) ? 0 : 1;
}
