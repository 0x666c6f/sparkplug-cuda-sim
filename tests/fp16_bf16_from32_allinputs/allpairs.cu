// SPDX-License-Identifier: Apache-2.0
// The conversions of every 32-bit FP32 and integer word to __half and __nv_bfloat16: the same source for nvcc and for the emulator.
//   allpairs TYPE ROWS OUT   TYPE: half or bf16; ROWS: a text file of first words a, the high 16 bits of the source (one per line, or "all");
//                            OUT: for each of the 19 results of TYPE (listed below, in order) and each a, the SHA-256 of the 65,536 results
//                            for the low 16 bits b = 0 .. 65535, as little-endian words.
// Each row is hashed as it is computed (on the GB10 by the thread that computes it); no matrix of all results is kept.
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

constexpr int kResults = 19, kRow = 65536;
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
#ifdef FAULT_RZ  // __float2half_rn rounded toward zero
#define F_RN(T, x) cvt_rz(x, T())
#else
#define F_RN(T, x) cvt_rn(x, T())
#endif
#ifdef FAULT_DIRECTION  // the upward and downward roundings exchanged, from float and from the integers
#define RU rd
#define RD ru
#else
#define RU ru
#define RD rd
#endif

// Some of these are device functions in CUDA (the BF16 ones from integers in rz, ru and rd): in nvcc's build the wrappers and answers() are too.
#ifdef __CUDACC__
#define API __device__
#else
#define API
#endif
// The conversions of each type by their CUDA names; T() picks the type.
#define CVT(m) \
  API inline __half cvt_##m(float x, __half) { return __float2half_##m(x); } \
  API inline __nv_bfloat16 cvt_##m(float x, __nv_bfloat16) { return __float2bfloat16_##m(x); } \
  API inline __half icvt_##m(int x, __half) { return __int2half_##m(x); } \
  API inline __nv_bfloat16 icvt_##m(int x, __nv_bfloat16) { return __int2bfloat16_##m(x); } \
  API inline __half ucvt_##m(unsigned x, __half) { return __uint2half_##m(x); } \
  API inline __nv_bfloat16 ucvt_##m(unsigned x, __nv_bfloat16) { return __uint2bfloat16_##m(x); }
CVT(rn) CVT(rz) CVT(ru) CVT(rd)
#undef CVT
#define CAT(a, b) a##b
#define XCAT(a, b) CAT(a, b)
API inline __half cvt_plain(float x, __half) { return __float2half(x); }
API inline __nv_bfloat16 cvt_plain(float x, __nv_bfloat16) { return __float2bfloat16(x); }
API inline __half2 both(float x, __half) { return __float2half2_rn(x); }
API inline __nv_bfloat162 both(float x, __nv_bfloat16) { return __float2bfloat162_rn(x); }
API inline __half2 two(float x, float y, __half) { return __floats2half2_rn(x, y); }
API inline __nv_bfloat162 two(float x, float y, __nv_bfloat16) { return __floats2bfloat162_rn(x, y); }
API inline __half2 pair(float2 v, __half) { return __float22half2_rn(v); }
API inline __nv_bfloat162 pair(float2 v, __nv_bfloat16) { return __float22bfloat162_rn(v); }
API inline float as_float(uint32_t w) { float f; memcpy(&f, &w, 4); return f; }
__host__ __device__ constexpr uint32_t R(uint32_t w) { return w * 2654435761u + 2135587861u; }  // an odd affine permutation of the 32-bit words

// The results, in order (19), for the 32-bit source word w = a << 16 | b: from float w, __float2half, _rn, _rz, _ru, _rd; both lanes of
// __float2half2_rn(w); both lanes of __floats2half2_rn(w, R(w)) and of __float22half2_rn({w, R(w)}); from int w, __int2half_rn, _rz, _ru, _rd;
// from unsigned w, __uint2half_rn, _rz, _ru, _rd. The same names of __nv_bfloat16 for that type.
template <class T> API inline void answers(uint32_t a, uint32_t b, uint16_t* o) {
  const uint32_t w = a << 16 | b;
  const float x = as_float(w), y = as_float(R(w));
  o[0] = word(cvt_plain(x, T())); o[1] = word(F_RN(T, x)); o[2] = word(cvt_rz(x, T())); o[3] = word(XCAT(cvt_, RU)(x, T())); o[4] = word(XCAT(cvt_, RD)(x, T()));
#ifdef FAULT_LANES  // the lanes of the x2 forms exchanged
  lanes(both(x, T()), o + 5); lanes(two(y, x, T()), o + 7); lanes(pair(make_float2(y, x), T()), o + 9);
#else
  lanes(both(x, T()), o + 5); lanes(two(x, y, T()), o + 7); lanes(pair(make_float2(x, y), T()), o + 9);
#endif
  o[11] = word(icvt_rn(int(w), T())); o[12] = word(icvt_rz(int(w), T())); o[13] = word(XCAT(icvt_, RU)(int(w), T())); o[14] = word(XCAT(icvt_, RD)(int(w), T()));
  o[15] = word(ucvt_rn(w, T())); o[16] = word(ucvt_rz(w, T())); o[17] = word(XCAT(ucvt_, RU)(w, T())); o[18] = word(XCAT(ucvt_, RD)(w, T()));
#ifdef FAULT_FLIP  // one result bit changed in each of the 19 results: the word 0x3C004000, whose row is in the CTest subset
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
