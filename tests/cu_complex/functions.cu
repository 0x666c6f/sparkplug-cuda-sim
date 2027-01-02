// SPDX-License-Identifier: Apache-2.0
// cuComplex.h: CUDA source for nvcc and for the emulator, with CUDA_EMU_NO_FMAD for -fmad=false. functions PART SEED LOG2 FILE writes the results of 2^LOG2 sets of operands for each function.
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#define CUDA_EMU_ENABLE_VECTORS
#include "cuda_builtins.h"
#endif
#include <cuComplex.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Random {
  uint64_t s;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15u);
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u;
    z = (z ^ z >> 27) * 0x94D049BB133111EBu;
    return z ^ z >> 31;
  }
  unsigned below(unsigned n) { return unsigned((next() >> 32) * n >> 32); }
};
struct Format { int bits, fraction; };
constexpr int kSpecial = 28;
// Words of numbers: zeros, the ends of the format, infinities and NaNs, small whole numbers.
static uint64_t special(Format f, unsigned i) {
  const uint64_t top = ((1ull << (f.bits - 1 - f.fraction)) - 1) << f.fraction, one = ((1ull << (f.bits - 2 - f.fraction)) - 1) << f.fraction, step = 1ull << f.fraction, half = step >> 1;
  const uint64_t w[] = {0, 1, step - 1, step, top - 1, top, top | half, top | 1, top | half | 0x1234, one, one + 1, one + step, one + step + half, one - step};
  return w[i / 2] | uint64_t(i & 1) << (f.bits - 1);
}
static uint64_t any(Random& r, Format f) {  // one draw a statement: compilers order those of one expression as they like
  const unsigned kind = r.below(16), which = r.below(kSpecial), e = r.below(kind < 9 ? 3 : 40);
  const uint64_t w = r.next(), one = (1ull << (f.bits - 2 - f.fraction)) - 1, sign = 1ull << (f.bits - 1), m = (1ull << f.fraction) - 1;
  if (kind == 0) return special(f, which);
  if (kind == 1) return f.bits == 32 ? w >> 32 : w;
  return (w & (sign | m)) | (one - (kind < 9 ? 1 : 20) + e) << f.fraction;
}
struct Set { uint64_t w[6]; };
static std::vector<Set> sets(uint64_t seed, int count, Format f) {
  Random r{seed};
  std::vector<Set> v(count);
  const int s = kSpecial;
  for (int i = 0; i < count; i++) {
    Set& p = v[i];
    for (uint64_t& w : p.w) w = any(r, f);
    if (i < s * s) p.w[0] = special(f, i % s), p.w[1] = special(f, i / s);
    else if (i < 2 * s * s) p.w[2] = special(f, i % s), p.w[3] = special(f, i / s % s);
    else if (i < 3 * s * s) p.w[0] = special(f, i % s), p.w[2] = special(f, i / s % s);
  }
  return v;
}
template <class T> struct Numbers;
template <> struct Numbers<float> { typedef cuFloatComplex C; static constexpr Format format = {32, 23}; };
template <> struct Numbers<double> { typedef cuDoubleComplex C; static constexpr Format format = {64, 52}; };
struct Words { uint64_t a, b; };
__device__ float number(uint64_t w, float) { uint32_t u = uint32_t(w); float v; memcpy(&v, &u, 4); return v; }
__device__ double number(uint64_t w, double) { double v; memcpy(&v, &w, 8); return v; }
__device__ uint64_t word(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }
__device__ uint64_t word(double v) {
#ifdef CUDA_EMU_NO_FMAD  // which of several NaNs comes out goes with the order that ptxas gives the operands of a sum
  if (v != v) return 1;
#endif
  uint64_t u;
  memcpy(&u, &v, 8);
  return u;
}
__device__ Words words(cuFloatComplex c) { return {word(c.x), word(c.y)}; }
__device__ Words words(cuDoubleComplex c) { return {word(c.x), word(c.y)}; }
__device__ Words words(float v) { return {word(v), 0}; }
__device__ Words words(double v) { return {word(v), 0}; }

#define SINGLE(X) X(cuCrealf, cuCrealf(a)) X(cuCimagf, cuCimagf(a)) X(make_cuFloatComplex, make_cuFloatComplex(a.y, b.x)) X(make_cuComplex, make_cuComplex(a.y, b.x)) X(cuConjf, cuConjf(a)) X(cuCaddf, cuCaddf(a, b)) \
  X(cuCsubf, cuCsubf(a, b)) X(cuCmulf, cuCmulf(a, b)) X(cuCdivf, cuCdivf(a, b)) X(cuCabsf, cuCabsf(a)) X(cuCfmaf, cuCfmaf(a, b, c)) X(cuComplexFloatToDouble, cuComplexFloatToDouble(a))
#define DOUBLE(X) X(cuCreal, cuCreal(a)) X(cuCimag, cuCimag(a)) X(make_cuDoubleComplex, make_cuDoubleComplex(a.y, b.x)) X(cuConj, cuConj(a)) X(cuCadd, cuCadd(a, b)) X(cuCsub, cuCsub(a, b)) X(cuCmul, cuCmul(a, b)) \
  X(cuCdiv, cuCdiv(a, b)) X(cuCabs, cuCabs(a)) X(cuCfma, cuCfma(a, b, c)) X(cuComplexDoubleToFloat, cuComplexDoubleToFloat(a))
#ifdef CUDA_EMU_NO_FMAD  // one function of others: nvcc fuses operations of two functions as well, which only this rules out
#define CHAINS(X, Y) X(chain_f, cuCaddf(cuCmulf(a, b), cuCdivf(c, cuCsubf(b, cuConjf(a))))) Y(chain_d, cuCadd(cuCmul(a, b), cuCdiv(c, cuCsub(b, cuConj(a)))))
#else
#define CHAINS(X, Y)
#endif
#define X(name, ...) struct F_##name { __device__ Words operator()(cuFloatComplex a, cuFloatComplex b, cuFloatComplex c) const { (void)b, (void)c; return words(__VA_ARGS__); } };
#define Y(name, ...) struct F_##name { __device__ Words operator()(cuDoubleComplex a, cuDoubleComplex b, cuDoubleComplex c) const { return words(__VA_ARGS__); } };
SINGLE(X)
CHAINS(X, Y)
#undef Y
#undef X
#define X(name, ...) struct F_##name { __device__ Words operator()(cuDoubleComplex a, cuDoubleComplex b, cuDoubleComplex c) const { (void)b, (void)c; return words(__VA_ARGS__); } };
DOUBLE(X)
#undef X
template <class F, class T> __global__ void run(const Set* in, Words* out, int count) {
  typedef typename Numbers<T>::C C;
  const int threads = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += threads) {
    const uint64_t* w = in[i].w;
    const C a = {number(w[0], T()), number(w[1], T())}, b = {number(w[2], T()), number(w[3], T())}, c = {number(w[4], T()), number(w[5], T())};
    out[i] = F()(a, b, c);
  }
}

static FILE* out;
static const char* only;
template <class F, class T> void one(const char* name, uint64_t seed, int count) {
  if (strcmp(only, "all") && strcmp(only, name)) return;
  const std::vector<Set> v = sets(seed + sizeof(T), count, Numbers<T>::format);
  std::vector<Words> r(count);
#ifdef __CUDACC__
  Set* a;
  Words* b;
  cudaMalloc(&a, count * sizeof(Set)), cudaMalloc(&b, count * sizeof(Words));
  cudaMemcpy(a, v.data(), count * sizeof(Set), cudaMemcpyHostToDevice);
  run<F, T><<<64, 256>>>(a, b, count);
  if (cudaMemcpy(r.data(), b, count * sizeof(Words), cudaMemcpyDeviceToHost) != cudaSuccess) { printf("%s: %s\n", name, cudaGetErrorString(cudaGetLastError())); exit(1); }
  cudaFree(a), cudaFree(b);
#else
  emu::run_grid(1, 32, 0, [&] { run<F, T>(v.data(), r.data(), count); });
#endif
  char head[64] = {};
  snprintf(head, sizeof head, "%s %d", name, int(count * sizeof(Words)));
  fwrite(head, 1, 64, out);
  fwrite(r.data(), sizeof(Words), r.size(), out);
}
int main(int argc, char** argv) {
  if (argc != 5 || !(out = fopen(argv[4], "wb"))) return 2;
  only = argv[1];
#ifndef __CUDACC__
  alignas(128) static unsigned char region[4096];
  emu::shared_region(region, sizeof region);
#endif
  const uint64_t seed = strtoull(argv[2], nullptr, 0);
  const int count = 1 << atoi(argv[3]);
#define X(name, ...) one<F_##name, float>(#name, seed, count);
  SINGLE(X)
#undef X
#define X(name, ...) one<F_##name, double>(#name, seed, count);
  DOUBLE(X)
#define Y(name, ...) one<F_##name, float>(#name, seed, count);
  CHAINS(Y, X)
#undef Y
#undef X
  return fclose(out) ? 3 : 0;
}
