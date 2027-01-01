// SPDX-License-Identifier: Apache-2.0
// __hadd and the x2 _rn and _sat sums, differences and products of __half and __nv_bfloat16 over every ordered pair of 16-bit words: the same
// source for nvcc and for the emulator.
//   allpairs TYPE ROWS OUT   TYPE: half or bf16; ROWS: a text file of first words a (one per line, or "all"); OUT: for each of the 13 results of
//                            TYPE (listed below, in order) and each a, the SHA-256 of the 65,536 results for b = 0 .. 65535 as little-endian words.
// Each row is hashed as it is computed (on the GB10 by the thread that computes it); no matrix of all results is kept. The x2 forms get (a, b)
// in their low lane and (P(a), Q(b)) in their high lane, two odd affine permutations modulo 65,536, so each lane sees every ordered pair once.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

constexpr int kResults = 13, kRow = 65536;
__host__ __device__ constexpr uint32_t P(uint32_t a) { return (a * 40503u + 17u) & 65535u; }
__host__ __device__ constexpr uint32_t Q(uint32_t b) { return (b * 109u + 12345u) & 65535u; }

__host__ __device__ inline __half of(uint32_t w, __half) { return __ushort_as_half((unsigned short)w); }
__host__ __device__ inline __nv_bfloat16 of(uint32_t w, __nv_bfloat16) { return __ushort_as_bfloat16((unsigned short)w); }
__host__ __device__ inline uint16_t word(__half x) { return __half_as_ushort(x); }
__host__ __device__ inline uint16_t word(__nv_bfloat16 x) { return __bfloat16_as_ushort(x); }
__host__ __device__ inline __half2 pack(__half l, __half h) { return __halves2half2(l, h); }
__host__ __device__ inline __nv_bfloat162 pack(__nv_bfloat16 l, __nv_bfloat16 h) { return __halves2bfloat162(l, h); }
__host__ __device__ inline void lanes(__half2 v, uint16_t* o) { o[0] = word(__low2half(v)); o[1] = word(__high2half(v)); }
__host__ __device__ inline void lanes(__nv_bfloat162 v, uint16_t* o) { o[0] = word(__low2bfloat16(v)); o[1] = word(__high2bfloat16(v)); }
#ifdef FAULT_SAT  // the _sat forms without their clamp to [0, 1]
#define ADD2_SAT(x, y) __hadd2_rn(x, y)
#define SUB2_SAT(x, y) __hsub2_rn(x, y)
#define MUL2_SAT(x, y) __hmul2_rn(x, y)
#else
#define ADD2_SAT(x, y) __hadd2_sat(x, y)
#define SUB2_SAT(x, y) __hsub2_sat(x, y)
#define MUL2_SAT(x, y) __hmul2_sat(x, y)
#endif
#ifdef FAULT_RZ  // __hmul2_rn rounded toward zero in each lane: the product of two 16-bit floats is exact in FP32, so this is the product, truncated
__host__ __device__ inline __half2 mul2_rz(__half2 x, __half2 y) {
  return __halves2half2(__float2half_rz(__low2float(x) * __low2float(y)), __float2half_rz(__high2float(x) * __high2float(y)));
}
__host__ __device__ inline __nv_bfloat162 mul2_rz(__nv_bfloat162 x, __nv_bfloat162 y) {
  return __halves2bfloat162(__float2bfloat16_rz(__low2float(x) * __low2float(y)), __float2bfloat16_rz(__high2float(x) * __high2float(y)));
}
#define MUL2_RN(x, y) mul2_rz(x, y)
#else
#define MUL2_RN(x, y) __hmul2_rn(x, y)
#endif

// The results, in order (13): __hadd, then the low and high lanes of __hadd2_rn, __hsub2_rn, __hmul2_rn, __hadd2_sat, __hsub2_sat, __hmul2_sat.
template <class T> __host__ __device__ inline void answers(uint32_t a, uint32_t b, uint16_t* o) {
  const T x = of(a, T()), y = of(b, T());
  o[0] = word(__hadd(x, y));
#ifdef FAULT_LANES  // the two lanes exchanged on the way in
  const auto x2 = pack(of(P(a), T()), x), y2 = pack(of(Q(b), T()), y);
#else
  const auto x2 = pack(x, of(P(a), T())), y2 = pack(y, of(Q(b), T()));
#endif
  lanes(__hadd2_rn(x2, y2), o + 1); lanes(__hsub2_rn(x2, y2), o + 3); lanes(MUL2_RN(x2, y2), o + 5);
  lanes(ADD2_SAT(x2, y2), o + 7); lanes(SUB2_SAT(x2, y2), o + 9); lanes(MUL2_SAT(x2, y2), o + 11);
#ifdef FAULT_FLIP  // one result bit changed in each of the 13 results: the pair (0x3C00, 0x4000), whose row is in the CTest subset
  if (a == 0x3C00 && b == 0x4000)
    for (int r = 0; r < kResults; ++r) o[r] ^= 1;
#endif
}

// SHA-256 as a stream of 16-bit words, in a kernel and on the host: the SHA-256 of the little-endian bytes of the words.
struct Sha {
  uint32_t h[8];
  unsigned char buf[64];
  uint32_t used;
  uint64_t bytes;
  __host__ __device__ void start() {
    const uint32_t s[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    for (int i = 0; i < 8; ++i) h[i] = s[i];
    used = 0; bytes = 0;
  }
  __host__ __device__ static uint32_t rot(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }
  __host__ __device__ void block() {
    const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = uint32_t(buf[4 * i]) << 24 | uint32_t(buf[4 * i + 1]) << 16 | uint32_t(buf[4 * i + 2]) << 8 | buf[4 * i + 3];
    for (int i = 16; i < 64; ++i)
      w[i] = w[i - 16] + (rot(w[i - 15], 7) ^ rot(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] + (rot(w[i - 2], 17) ^ rot(w[i - 2], 19) ^ (w[i - 2] >> 10));
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = hh + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      const uint32_t t2 = (rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  __host__ __device__ void put(uint16_t v) {
    buf[used++] = (unsigned char)v; buf[used++] = (unsigned char)(v >> 8); bytes += 2;
    if (used == 64) { block(); used = 0; }
  }
  __host__ __device__ void finish(unsigned char* digest) {
    const uint64_t bits = bytes * 8;
    buf[used++] = 0x80;
    if (used > 56) { while (used < 64) buf[used++] = 0; block(); used = 0; }
    while (used < 56) buf[used++] = 0;
    for (int j = 7; j >= 0; --j) buf[used++] = (unsigned char)(bits >> (8 * j));
    block();
    for (int j = 0; j < 8; ++j)
      for (int q = 0; q < 4; ++q) digest[4 * j + q] = (unsigned char)(h[j] >> (24 - 8 * q));
  }
};

#ifdef __CUDACC__
// One thread per row: it computes the row's results for b = 0 .. 65535 and hashes each result's words as they come, so no result is stored.
template <class T> __global__ void rows_kernel(const uint32_t* list, int n, unsigned char* digests) {
  const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n) return;
  Sha sha[kResults];
  for (int r = 0; r < kResults; ++r) sha[r].start();
  uint16_t o[kResults];
  for (uint32_t b = 0; b < uint32_t(kRow); ++b) {
    answers<T>(list[row], b, o);
    for (int r = 0; r < kResults; ++r) sha[r].put(o[r]);
  }
  for (int r = 0; r < kResults; ++r) sha[r].finish(&digests[(size_t(r) * n + row) * 32]);
}
#endif

#ifndef __CUDACC__
// The digests of all rows of the list into digests[r][row], each row hashed as it is computed, as in the kernel.
template <class T> static void rows(const std::vector<uint32_t>& list, std::vector<unsigned char>& digests, unsigned threads) {
  const int n = int(list.size());
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      std::vector<Sha> sha(kResults);
      uint16_t o[kResults];
      for (int row = int(t); row < n; row += int(threads)) {
        for (auto& s : sha) s.start();
        for (uint32_t b = 0; b < uint32_t(kRow); ++b) {
          answers<T>(list[row], b, o);
          for (int r = 0; r < kResults; ++r) sha[r].put(o[r]);
        }
        for (int r = 0; r < kResults; ++r) sha[r].finish(&digests[(size_t(r) * n + row) * 32]);
      }
    });
  for (auto& th : pool) th.join();
}
#endif

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const std::string type = argv[1];
  if (type != "half" && type != "bf16") return 2;
  std::vector<uint32_t> list;
  FILE* in = std::fopen(argv[2], "r");
  if (!in) return 2;
  char line[64];
  while (std::fgets(line, sizeof line, in)) {
    if (std::string(line).rfind("all", 0) == 0) {
      for (uint32_t a = 0; a < kRow; ++a) list.push_back(a);
    } else if (line[0] != '#' && line[0] != '\n') {
      list.push_back(uint32_t(std::strtoul(line, nullptr, 0)));
    }
  }
  std::fclose(in);
  const int n = int(list.size());
  std::vector<unsigned char> digests(size_t(kResults) * n * 32);
  const unsigned threads = std::thread::hardware_concurrency() ? std::thread::hardware_concurrency() : 4;
#ifdef __CUDACC__
  (void)threads;
  uint32_t* dlist; unsigned char* ddig;
  if (cudaMalloc(&dlist, n * 4) || cudaMalloc(&ddig, digests.size()) || cudaMemcpy(dlist, list.data(), n * 4, cudaMemcpyHostToDevice)) return 3;
  const unsigned grid = unsigned((n + 63) / 64);
  if (type == "half") rows_kernel<__half><<<grid, 64>>>(dlist, n, ddig);
  else rows_kernel<__nv_bfloat16><<<grid, 64>>>(dlist, n, ddig);
  if (cudaMemcpy(digests.data(), ddig, digests.size(), cudaMemcpyDeviceToHost) || cudaGetLastError() != cudaSuccess) return 3;
#else
  if (type == "half") rows<__half>(list, digests, threads);
  else rows<__nv_bfloat16>(list, digests, threads);
#endif
  FILE* out = std::fopen(argv[3], "wb");
  return !out || std::fwrite(digests.data(), 1, digests.size(), out) != digests.size() || std::fclose(out);
}
