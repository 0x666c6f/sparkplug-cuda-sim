// SPDX-License-Identifier: Apache-2.0
// GB10 boundary probe (not a fixture): DSMEM payload exchange in a portable z-only 1x1x4 cluster (rank = z),
// on grids 3x1x8 (6 clusters) and 2x2x8 (8 clusters). Every block fills its 64 shared words with guards and its 8
// source words, then through distributed shared memory
//   - stores 8 words tagged with its block number into rank (r + 2) % 4, the block two z-planes away,
//   - loads the 8 source words of rank (r + 1) % 4,
// and records its rank, coordinates, what the pointer functions say of both peer addresses, the loaded words and
// its own 64 words afterwards (so the guards around the stored slot are seen). The wrong-peer control stores to
// rank (r + 3) % 4 and loads from (r + 3) % 4.
// The same file builds for both sides: nvcc compiles it for a GB10, the host compiler for the emulator.
//   --capture      print each block's record
//   --wrong-peer   the control (exits 1 after reporting how many words differ from the intended peers)
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#define KERNEL
#else
#include <cuda_runtime.h>
#define KERNEL __global__
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned kX = 1, kY = 1, kZ = 4, kRanks = kX * kY * kZ;
struct Grid { unsigned x, y, z; };
constexpr Grid kGrids[] = {{3, 1, 8}, {2, 2, 8}};
__host__ __device__ inline unsigned blocks_of(Grid g) { return g.x * g.y * g.z; }
constexpr unsigned kWords = 64, kSlot = 8, kStoreOff = 8, kSrcOff = 16;
constexpr unsigned kRecord = 16 + kSlot + kWords;  // identity words, loaded words, own words

#ifdef __CUDACC__
extern __shared__ __align__(16) uint32_t smem[];
#else
alignas(128) thread_local uint32_t smem[2048];
void region() { emu::shared_region(smem, sizeof smem); }
#endif

__host__ __device__ uint32_t guard_word(unsigned block, unsigned w) { return 0xA5000000u | (block << 12) | w; }
__host__ __device__ uint32_t src_word(unsigned block, unsigned i) { return 0x5C000000u | (block << 12) | (0x0100u * (i + 1)) | i; }
__host__ __device__ uint32_t store_word(unsigned block, unsigned i) { return 0xE2000000u | (block << 12) | (0x0300u * (i + 1)) | i; }
__host__ __device__ unsigned block_number(unsigned x, unsigned y, unsigned z, unsigned gx, unsigned gy) { return x + gx * (y + gy * z); }

KERNEL void zpartner_kernel(uint32_t* out, bool wrong) {
  const unsigned block = block_number(blockIdx.x, blockIdx.y, blockIdx.z, gridDim.x, gridDim.y), rank = __clusterRelativeBlockRank();
  const dim3 rel = __clusterRelativeBlockIdx();
  if (threadIdx.x == 0) {
    for (unsigned w = 0; w < kWords; ++w) smem[w] = (w >= kSrcOff && w < kSrcOff + kSlot) ? src_word(block, w - kSrcOff) : guard_word(block, w);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  const unsigned to = (rank + (wrong ? 3u : 2u)) % kRanks, from = (rank + (wrong ? 3u : 1u)) % kRanks;
  uint32_t* const o = out + block * kRecord;
  if (threadIdx.x == 0) {
    uint32_t* const there = static_cast<uint32_t*>(__cluster_map_shared_rank(smem + kStoreOff, to));
    const uint32_t* const src = static_cast<const uint32_t*>(__cluster_map_shared_rank(smem + kSrcOff, from));
    o[0] = rank, o[1] = rel.x, o[2] = rel.y, o[3] = rel.z, o[4] = __clusterSizeInBlocks();
    o[5] = to, o[6] = __cluster_query_shared_rank(there), o[7] = __isClusterShared(there), o[8] = __isCtaShared(there);
    o[9] = __cluster_map_shared_rank(there, rank) == smem + kStoreOff;
    o[10] = from, o[11] = __cluster_query_shared_rank(src), o[12] = __isClusterShared(src);
    o[13] = __cluster_map_shared_rank(src, rank) == smem + kSrcOff;
    o[14] = __clusterIdx().x, o[15] = __clusterIdx().y | (__clusterIdx().z << 16);
    for (unsigned i = 0; i < kSlot; ++i) there[i] = store_word(block, i);
    for (unsigned i = 0; i < kSlot; ++i) o[16 + i] = src[i];
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0)
    for (unsigned w = 0; w < kWords; ++w) o[16 + kSlot + w] = smem[w];
  __cluster_barrier_arrive();  // no block leaves while another may still read its memory
  __cluster_barrier_wait();
}

// What CUDA's x-major rank order (here rank = z % 4) and the routing say each record must hold.
std::vector<uint32_t> expected(Grid g, bool wrong) {
  std::vector<uint32_t> out(blocks_of(g) * kRecord, 0);
  for (unsigned z = 0; z < g.z; ++z)
    for (unsigned y = 0; y < g.y; ++y)
      for (unsigned x = 0; x < g.x; ++x) {
        const unsigned block = block_number(x, y, z, g.x, g.y), rx = x % kX, ry = y % kY, rz = z % kZ;
        const unsigned rank = rx + kX * (ry + kY * rz);
        const unsigned to = (rank + (wrong ? 3u : 2u)) % kRanks, from = (rank + (wrong ? 3u : 1u)) % kRanks;
        auto peer_block = [&](unsigned r) { return block_number(x, y, z - rz + r, g.x, g.y); };
        uint32_t* const o = out.data() + block * kRecord;
        o[0] = rank, o[1] = rx, o[2] = ry, o[3] = rz, o[4] = kRanks;
        o[5] = to, o[6] = to, o[7] = 1, o[8] = to == rank, o[9] = 1;
        o[10] = from, o[11] = from, o[12] = 1, o[13] = 1;
        o[14] = x / kX, o[15] = (y / kY) | ((z / kZ) << 16);
        for (unsigned i = 0; i < kSlot; ++i) o[16 + i] = src_word(peer_block(from), i);
        const unsigned sender = (rank + kRanks - (wrong ? 3u : 2u)) % kRanks;
        for (unsigned w = 0; w < kWords; ++w)
          o[16 + kSlot + w] = (w >= kSrcOff && w < kSrcOff + kSlot) ? src_word(block, w - kSrcOff)
                              : (w >= kStoreOff && w < kStoreOff + kSlot) ? store_word(peer_block(sender), w - kStoreOff)
                                                                           : guard_word(block, w);
      }
  return out;
}

#ifdef __CUDACC__
void require(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "ERROR %s: %s (%d)\n", what, cudaGetErrorString(status), int(status));
    std::exit(2);
  }
}
#endif

std::vector<uint32_t> run(Grid g, bool wrong) {
  std::vector<uint32_t> out(blocks_of(g) * kRecord, 0);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = kX;
  attr.val.clusterDim.y = kY;
  attr.val.clusterDim.z = kZ;
  const cudaLaunchConfig_t cfg{dim3(g.x, g.y, g.z), dim3(32), kWords * 4, nullptr, &attr, 1};
#ifdef __CUDACC__
  uint32_t* d = nullptr;
  require(cudaMalloc(&d, out.size() * 4), "allocate");
  require(cudaMemset(d, 0, out.size() * 4), "clear");
  require(cudaLaunchKernelEx(&cfg, zpartner_kernel, d, wrong), "launch");
  require(cudaDeviceSynchronize(), "synchronize");
  require(cudaMemcpy(out.data(), d, out.size() * 4, cudaMemcpyDeviceToHost), "read");
  cudaFree(d);
#else
  emu::blocks_together(kRanks, region);
  if (cudaLaunchKernelEx(&cfg, zpartner_kernel, out.data(), wrong) != cudaSuccess) {
    std::fputs("ERROR cluster launch failed\n", stderr);
    std::exit(2);
  }
#endif
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  bool capture = false, wrong = false;
  for (int i = 1; i < argc; ++i) {
    if (!capture && std::strcmp(argv[i], "--capture") == 0) capture = true;
    else if (!wrong && std::strcmp(argv[i], "--wrong-peer") == 0) wrong = true;
    else return 2;
  }
#ifdef __CUDACC__
  cudaDeviceProp device{};
  require(cudaGetDeviceProperties(&device, 0), "identify device");
  if (device.major != 12 || device.minor != 1 || !std::strstr(device.name, "GB10")) {
    std::fprintf(stderr, "ERROR expected NVIDIA GB10\n");
    return 2;
  }
  std::fprintf(stderr, "DEVICE %s cc=%d.%d\n", device.name, device.major, device.minor);
#endif
  unsigned differ = 0, total = 0;
  for (const Grid& g : kGrids) {
    const std::vector<uint32_t> out = run(g, wrong), want = expected(g, wrong), right = expected(g, false);
    for (unsigned b = 0; b < blocks_of(g); ++b) {
      const uint32_t* r = out.data() + b * kRecord;
      if (capture) {
        std::printf("BLOCK %s %ux%ux%u %u", wrong ? "wrong-peer" : "zroute", g.x, g.y, g.z, b);
        for (unsigned i = 0; i < kRecord; ++i) std::printf(" %08x", r[i]);
        std::putchar('\n');
      }
      for (unsigned i = 0; i < kRecord; ++i) {
        if (r[i] != want[b * kRecord + i]) {
          std::fprintf(stderr, "ERROR grid %ux%ux%u block %u word %u is %08x, not %08x\n", g.x, g.y, g.z, b, i, r[i], want[b * kRecord + i]);
          return 2;
        }
        differ += r[i] != right[b * kRecord + i];
      }
      total += kRecord;
    }
  }
  if (wrong) {
    std::fprintf(stderr, "FAIL: %u of %u words differ from the intended peers\n", differ, total);
    return differ ? 1 : 2;
  }
  std::printf("dsmem_1x1x4_zroute: 56 blocks in 14 portable 1x1x4 clusters (3x1x8, 2x2x8), stores to rank r+2 and "
              "loads from rank r+1 of 8 words with guards, %u words\n", total);
  return 0;
}
