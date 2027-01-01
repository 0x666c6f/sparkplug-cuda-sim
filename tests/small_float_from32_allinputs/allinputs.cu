// SPDX-License-Identifier: Apache-2.0
// The conversions of every 32-bit FP32 word to CUDA's FP8, FP6, FP4, E8M0 and UE5M3 in each of their modes: the same source for nvcc and for
// the emulator.
//   allinputs ROWS OUT   ROWS: a text file of first words a, the high 16 bits of the source (one per line, or "all"); OUT: for each of the 64
//                        results (listed below, in order) and each a, the SHA-256 of the 65,536 results for the low 16 bits b, each result
//                        stored as a little-endian 16-bit word.
// Each row is hashed as it is computed (on the GB10 by the thread that computes it); no matrix of all results is kept. The float2 forms get
// (w, R(w)), with R an odd affine permutation of the 32-bit words; their result is the whole storage word of both lanes.
#include <cuda_fp4.h>
#include <cuda_fp6.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

constexpr int kResults = 64, kRow = 65536;
__host__ __device__ constexpr uint32_t R(uint32_t w) { return w * 2654435761u + 2135587861u; }
__host__ __device__ inline float as_float(uint32_t w) { float f; memcpy(&f, &w, 4); return f; }

#ifdef FAULT_SAT  // every conversion with SATFINITE (FP8, E8M0 and UE5M3) asked for NOSAT
#define SATFINITE __NV_NOSAT
#else
#define SATFINITE __NV_SATFINITE
#endif
#ifdef FAULT_ROUND  // toward zero and toward +infinity exchanged in the FP6, FP4, E8M0 and UE5M3 conversions
#define RZ cudaRoundPosInf
#define RU cudaRoundZero
#else
#define RZ cudaRoundZero
#define RU cudaRoundPosInf
#endif

// The results, in order: for x = w, and for the float2 (x, y) = (w, R(w)) the same forms as x2:
//   fp8: E4M3 NOSAT, E4M3 SATFINITE, E5M2 NOSAT, E5M2 SATFINITE (4)
//   fp6: E2M3 and E3M2, each with cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf (8)
//   fp4: E2M1 with the four roundings (4)
//   e8m0 and ue5m3: NOSAT and SATFINITE, each with the four roundings (8 + 8)
// 32 scalar results, then the same 32 from the float2 forms (__nv_cvt_float2_to_fp8x2 and the others).
__host__ __device__ inline void answers(uint32_t a, uint32_t b, uint16_t* o) {
  const uint32_t w = a << 16 | b;
  const float x = as_float(w), y = as_float(R(w));
#ifdef FAULT_LANES  // the two lanes of the float2 forms exchanged
  const float2 v = make_float2(y, x);
#else
  const float2 v = make_float2(x, y);
#endif
  const cudaRoundMode modes[4] = {cudaRoundNearest, RZ, RU, cudaRoundMinInf};
  const __nv_saturation_t sats[2] = {__NV_NOSAT, SATFINITE};
  int r = 0;
  for (int s = 0; s < 2; ++s) o[r++] = __nv_cvt_float_to_fp8(x, sats[s], __NV_E4M3);
  for (int s = 0; s < 2; ++s) o[r++] = __nv_cvt_float_to_fp8(x, sats[s], __NV_E5M2);
  for (int m = 0; m < 4; ++m) o[r++] = __nv_cvt_float_to_fp6(x, __NV_E2M3, modes[m]);
  for (int m = 0; m < 4; ++m) o[r++] = __nv_cvt_float_to_fp6(x, __NV_E3M2, modes[m]);
  for (int m = 0; m < 4; ++m) o[r++] = __nv_cvt_float_to_fp4(x, __NV_E2M1, modes[m]);
  for (int s = 0; s < 2; ++s) for (int m = 0; m < 4; ++m) o[r++] = __nv_cvt_float_to_e8m0(x, sats[s], modes[m]);
  for (int s = 0; s < 2; ++s) for (int m = 0; m < 4; ++m) o[r++] = __nv_cvt_float_to_ue5m3(x, sats[s], modes[m]);
  for (int s = 0; s < 2; ++s) o[r++] = __nv_cvt_float2_to_fp8x2(v, sats[s], __NV_E4M3);
  for (int s = 0; s < 2; ++s) o[r++] = __nv_cvt_float2_to_fp8x2(v, sats[s], __NV_E5M2);
  for (int m = 0; m < 4; ++m) o[r++] = __nv_cvt_float2_to_fp6x2(v, __NV_E2M3, modes[m]);
  for (int m = 0; m < 4; ++m) o[r++] = __nv_cvt_float2_to_fp6x2(v, __NV_E3M2, modes[m]);
  for (int m = 0; m < 4; ++m) o[r++] = __nv_cvt_float2_to_fp4x2(v, __NV_E2M1, modes[m]);
  for (int s = 0; s < 2; ++s) for (int m = 0; m < 4; ++m) o[r++] = __nv_cvt_float2_to_e8m0x2(v, sats[s], modes[m]);
  for (int s = 0; s < 2; ++s) for (int m = 0; m < 4; ++m) o[r++] = __nv_cvt_float2_to_ue5m3x2(v, sats[s], modes[m]);
#ifdef FAULT_FLIP  // one result bit changed in each of the 64 results: the word 0x3F804000, whose row is in the CTest subset
  if (a == 0x3F80 && b == 0x4000)
    for (int k = 0; k < kResults; ++k) o[k] ^= 1;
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
__global__ void rows_kernel(const uint32_t* list, int n, unsigned char* digests) {
  const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= n) return;
  Sha sha[kResults];
  for (int r = 0; r < kResults; ++r) sha[r].start();
  uint16_t o[kResults];
  for (uint32_t b = 0; b < uint32_t(kRow); ++b) {
    answers(list[row], b, o);
    for (int r = 0; r < kResults; ++r) sha[r].put(o[r]);
  }
  for (int r = 0; r < kResults; ++r) sha[r].finish(&digests[(size_t(r) * n + row) * 32]);
}
#else
// The digests of all rows of the list into digests[r][row], each row hashed as it is computed, as in the kernel.
static void rows(const std::vector<uint32_t>& list, std::vector<unsigned char>& digests, unsigned threads) {
  const int n = int(list.size());
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      std::vector<Sha> sha(kResults);
      uint16_t o[kResults];
      for (int row = int(t); row < n; row += int(threads)) {
        for (auto& s : sha) s.start();
        for (uint32_t b = 0; b < uint32_t(kRow); ++b) {
          answers(list[row], b, o);
          for (int r = 0; r < kResults; ++r) sha[r].put(o[r]);
        }
        for (int r = 0; r < kResults; ++r) sha[r].finish(&digests[(size_t(r) * n + row) * 32]);
      }
    });
  for (auto& th : pool) th.join();
}
#endif

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  std::vector<uint32_t> list;
  FILE* in = std::fopen(argv[1], "r");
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
#ifdef __CUDACC__
  uint32_t* dlist; unsigned char* ddig;
  if (cudaMalloc(&dlist, n * 4) || cudaMalloc(&ddig, digests.size()) || cudaMemcpy(dlist, list.data(), n * 4, cudaMemcpyHostToDevice)) return 3;
  rows_kernel<<<unsigned((n + 63) / 64), 64>>>(dlist, n, ddig);
  if (cudaMemcpy(digests.data(), ddig, digests.size(), cudaMemcpyDeviceToHost) || cudaGetLastError() != cudaSuccess) return 3;
#else
  rows(list, digests, std::thread::hardware_concurrency() ? std::thread::hardware_concurrency() : 4);
#endif
  FILE* out = std::fopen(argv[2], "wb");
  return !out || std::fwrite(digests.data(), 1, digests.size(), out) != digests.size() || std::fclose(out);
}
