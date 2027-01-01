// SPDX-License-Identifier: Apache-2.0
// <cuda/numeric> in a kernel: cuda::isclose of float, double and complex<float> with the default and given tolerances, cuda::narrow of values
// that fit, and cuda::narrow_cast. The same source for nvcc and for the emulator.
// numeric IN OUT: IN has 4,096 rows of 6 words (two float words, two double words, a whole number, a tolerance); OUT gets 14 words of 8 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/numeric>
#include <cuda/std/bit>
#include <cuda/std/complex>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
template <class T> __device__ uint64_t u(T v) { if constexpr (cs::is_same_v<T, float>) return cs::bit_cast<uint32_t>(v); else if constexpr (cs::is_same_v<T, double>) return cs::bit_cast<uint64_t>(v); else return uint64_t(v); }
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint64_t* x = in + 6 * r; uint64_t* o = out + 14 * r;
  const float a = cs::bit_cast<float>(uint32_t(x[0])), b = cs::bit_cast<float>(uint32_t(x[1])); const double c = cs::bit_cast<double>(x[2]), d = cs::bit_cast<double>(x[3]);
  const float rel = float(x[5] % 1000) / 1000.0f, fab = float(x[5] >> 32 & 0xFFFF) * 1e-6f; const double dab = double(x[5] >> 48) * 1e-9;
#ifdef FAULT_STRICT  // no tolerance at all: equality
  o[0] = a == b;
#else
  o[0] = cuda::isclose(a, b);
#endif
  o[1] = cuda::isclose(a, b, rel); o[2] = cuda::isclose(a, b, rel, fab);
  o[3] = cuda::isclose(c, d); o[4] = cuda::isclose(c, d, rel); o[5] = cuda::isclose(c, d, rel, dab);
  const cs::complex<float> z(a, b), w(b * 1.0000001f, a); o[6] = cuda::isclose(z, w); o[7] = cuda::isclose(z, w, rel, fab);
  const int64_t v = int64_t(x[4]);
  o[8] = u(cuda::narrow_cast<int8_t>(int32_t(v))); o[9] = u(cuda::narrow_cast<uint16_t>(v)); o[10] = u(cuda::narrow_cast<int32_t>(float(int32_t(v) >> 8) + 0.75f));
  o[11] = c == c ? u(cuda::narrow_cast<float>(c)) : 0;  // a NaN that the host converts is not here (EMU-LCX-HOST-FLOAT-OPERATOR-NAN-01)
  o[12] = u(cuda::narrow<int16_t>(int32_t(int16_t(v)))); o[13] = u(cuda::narrow<float>(int32_t(v) >> 8));
} };
constexpr uint32_t kThreads = 256, kBlocks = 16, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint64_t> h(kRows * 14);
  if (!from || !to || std::fread(h.data(), 8, kRows * 6, from) != kRows * 6 || cudaMalloc(&in, kRows * 48) || cudaMalloc(&out, kRows * 112) || cudaMemcpy(in, h.data(), kRows * 48, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 112)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint64_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 112, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 8, kRows * 14, to) != kRows * 14) return 1;
  return std::fclose(to);
}
