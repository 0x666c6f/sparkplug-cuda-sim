// SPDX-License-Identifier: Apache-2.0
// GB10 probe: cp.async.bulk multicast::cluster with ctaMask 1 in explicit 1x1x1 clusters.
// Only the defined single-block case is measured; empty-mask delivery is not run.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

extern __shared__ uint32_t smem[];

namespace {
constexpr uint32_t kBlocks = 4u;        // 4 clusters of one block each
constexpr uint32_t kSmemBytes = 256u;
constexpr uint32_t kSmemWords = 64u;
constexpr uint32_t kFirst = 4u;         // words 0..3: mbarrier + alignment
constexpr uint32_t kDump = kSmemWords - kFirst;
constexpr uint32_t kPayload = 8u;       // 32 bytes
constexpr uint32_t kSlot = 16u;         // destination word offset
constexpr uint32_t kWrongSlot = 24u;    // wrong-target control offset
constexpr uint32_t kEncodeWords = 3u * 2u + 3u;

__host__ __device__ uint32_t guard_word(uint32_t b, uint32_t w) { return 0xC5000000u | (b << 16) | w; }
__host__ __device__ uint32_t payload_word(uint32_t b, uint32_t i) { return 0x5A000000u | (b << 16) | (0x1100u * (i + 1u)) | i; }

__device__ __forceinline__ uint32_t sh(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__global__ void k_encode(uint32_t* out) {
  if (threadIdx.x != 0u) return;
  uint8_t* base = reinterpret_cast<uint8_t*>(smem);
  uint32_t* o = out + blockIdx.x * kEncodeWords;
  const uint32_t offs[3] = {0u, 32u, kSmemBytes - 1u};
  for (int i = 0; i < 3; ++i) {
    const uint2 m = __cluster_map_shared_multicast(base + offs[i], 1u);
    o[2 * i] = m.x;
    o[2 * i + 1] = m.y;
  }
  o[6] = __clusterSizeInBlocks();
  o[7] = __clusterRelativeBlockRank();
  o[8] = sh(smem);
}

__global__ void k_deliver(uint32_t* out, const uint32_t* payload) {
  const uint32_t b = blockIdx.x;
  if (threadIdx.x == 0u) {
    for (uint32_t w = kFirst; w < kSmemWords; ++w) smem[w] = guard_word(b, w);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sh(smem)) : "memory");
    asm volatile("{ .reg .b64 t; mbarrier.arrive.expect_tx.shared::cta.b64 t, [%0], %1; }" ::"r"(sh(smem)),
                 "r"(kPayload * 4u) : "memory");
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 5u) {
    const uint2 a = __cluster_map_shared_multicast(smem + kSlot, 1u);
    const uint2 m = __cluster_map_shared_multicast(smem, 1u);
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
        "[%0], [%1], 32, [%2], %3;" ::"r"(a.x), "l"(payload + b * kPayload), "r"(m.x),
        "h"(static_cast<uint16_t>(a.y)) : "memory");
  }
  if (threadIdx.x == 0u) {
    uint32_t done = 0u;
    while (!done)
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0; selp.b32 %0, 1, 0, p; }"
                   : "=r"(done) : "r"(sh(smem)) : "memory");
  }
  __syncthreads();
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0u)
    for (uint32_t i = 0; i < kDump; ++i) out[b * kDump + i] = smem[kFirst + i];
}

uint32_t diffs(const std::vector<uint32_t>& got, uint32_t slot) {
  uint32_t n = 0;
  for (uint32_t b = 0; b < kBlocks; ++b)
    for (uint32_t i = 0; i < kDump; ++i) {
      const uint32_t w = kFirst + i;
      const uint32_t want = (w >= slot && w < slot + kPayload) ? payload_word(b, w - slot) : guard_word(b, w);
      n += got[b * kDump + i] != want;
    }
  return n;
}

void print(const char* name, int rep, cudaError_t e1, cudaError_t e2, const std::vector<uint32_t>& v) {
  std::printf("case %s rep=%d launch=%d sync=%d count=%zu", name, rep, int(e1), int(e2), v.size());
  for (uint32_t w : v) std::printf(" %08x", w);
  std::printf("\n");
}
}  // namespace

int main() {
  uint32_t *d_out = nullptr, *d_pay = nullptr;
  cudaMalloc(&d_out, kBlocks * kDump * 4u);
  cudaMalloc(&d_pay, kBlocks * kPayload * 4u);
  std::vector<uint32_t> pay(kBlocks * kPayload);
  for (uint32_t b = 0; b < kBlocks; ++b)
    for (uint32_t i = 0; i < kPayload; ++i) pay[b * kPayload + i] = payload_word(b, i);
  cudaMemcpy(d_pay, pay.data(), pay.size() * 4u, cudaMemcpyHostToDevice);

  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {1u, 1u, 1u};
  cudaLaunchConfig_t cfg = {dim3(kBlocks), dim3(32u), kSmemBytes, nullptr, &attr, 1u};
  int bad = 0;
  for (int rep = 0; rep < 2; ++rep) {
    {
      std::vector<uint32_t> h(kBlocks * kEncodeWords, 0u);
      cudaMemset(d_out, 0, h.size() * 4u);
      const cudaError_t e1 = cudaLaunchKernelEx(&cfg, k_encode, d_out);
      const cudaError_t e2 = cudaDeviceSynchronize();
      if (!e1 && !e2) cudaMemcpy(h.data(), d_out, h.size() * 4u, cudaMemcpyDeviceToHost);
      print("encode_1x1x1_mask1", rep, e1, e2, h);
      bad |= e1 || e2;
    }
    {
      std::vector<uint32_t> h(kBlocks * kDump, 0u);
      cudaMemset(d_out, 0, h.size() * 4u);
      const cudaError_t e1 = cudaLaunchKernelEx(&cfg, k_deliver, d_out, (const uint32_t*)d_pay);
      const cudaError_t e2 = cudaDeviceSynchronize();
      if (!e1 && !e2) cudaMemcpy(h.data(), d_out, h.size() * 4u, cudaMemcpyDeviceToHost);
      print("deliver_1x1x1_mask1", rep, e1, e2, h);
      const uint32_t right = diffs(h, kSlot), wrong = diffs(h, kWrongSlot);
      std::printf("check rep=%d expected_slot_diffs=%u wrong_target_diffs=%u\n", rep, right, wrong);
      bad |= e1 || e2 || right != 0u || wrong == 0u;
    }
  }
  std::printf("result %s\n", bad ? "FAIL" : "PASS");
  return bad;
}
