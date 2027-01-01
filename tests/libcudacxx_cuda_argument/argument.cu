// SPDX-License-Identifier: Apache-2.0
// <cuda/argument> in a kernel: cuda::args::bounds (static and at run time), runtime_bounds and its defaults, static_bounds, and the argument
// wrappers immediate, deferred, deferred_sequence and constant with their deduction guides. The same source for nvcc and for the emulator.
// argument IN OUT: IN has 2,048 rows of 4 words (two whole numbers, two floats); OUT gets 10 words of 8 bytes for each row.
#include <cuda/argument>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/bit>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std; namespace ca = cuda::args;
static_assert(ca::bounds<-5, 100>().lower() == -5 && ca::static_bounds<0u, 255u>::upper() == 255u && cs::is_same_v<ca::constant<5>::value_type, int>);
static_assert(cs::is_same_v<ca::constant<5u, long>::value_type, long> && cs::is_same_v<decltype(ca::runtime_bounds(1.5f, 2.5f)), ca::runtime_bounds<float>>);
__device__ uint64_t guides(int v, int* p) {
  uint64_t m = 0; int i = 0;
  for (bool b : {cs::is_same_v<decltype(ca::immediate(v)), ca::immediate<int>>, cs::is_same_v<decltype(ca::immediate(v, ca::bounds<0, 9>())), ca::immediate<int, ca::static_bounds<0, 9>>>,
                 cs::is_same_v<decltype(ca::deferred(p)), ca::deferred<int*>>, cs::is_same_v<decltype(ca::deferred(p, ca::bounds(0, 9))), ca::deferred<int*>>,
                 cs::is_same_v<decltype(ca::deferred(p, ca::bounds<0, 9>(), ca::bounds(1, 8))), ca::deferred<int*, ca::static_bounds<0, 9>>>,
                 cs::is_same_v<decltype(ca::deferred(p, ca::bounds(1, 8), ca::bounds<0, 9>())), ca::deferred<int*, ca::static_bounds<0, 9>>>,
                 cs::is_same_v<decltype(ca::deferred_sequence(p)), ca::deferred_sequence<int*>>, cs::is_same_v<decltype(ca::bounds(v, v)), ca::runtime_bounds<int>>,
                 cs::is_same_v<decltype(ca::bounds<0u, 9u>()), ca::static_bounds<0u, 9u>>, cs::is_empty_v<ca::no_bounds>})
    m |= uint64_t(b) << i++;
  return m;
}
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; const uint64_t* x = in + 4 * r; uint64_t* o = out + 10 * r;
  const int64_t a = int64_t(x[0]), b = int64_t(x[1]); const int64_t lo = a < b ? a : b, hi = a < b ? b : a;
  const auto rb = ca::runtime_bounds(lo, hi); o[0] = uint64_t(rb.lower()); o[1] = uint64_t(rb.upper());
#ifdef FAULT_ORDER  // the bounds as they come, not ordered
  const auto rb32 = ca::bounds(int32_t(a), int32_t(b));
#else
  const auto rb32 = ca::bounds(int32_t(lo >> 32), int32_t(hi >> 32));
#endif
  o[2] = uint64_t(uint32_t(rb32.lower())) | uint64_t(uint32_t(rb32.upper())) << 32;
  const ca::runtime_bounds<int16_t> d16; const ca::runtime_bounds<float> df; const ca::runtime_bounds<uint8_t> du8;
  o[3] = uint64_t(uint16_t(d16.lower())) | uint64_t(uint16_t(d16.upper())) << 16 | uint64_t(du8.lower()) << 32 | uint64_t(du8.upper()) << 40;
  o[4] = uint64_t(cs::bit_cast<uint32_t>(df.lower())) | uint64_t(cs::bit_cast<uint32_t>(df.upper())) << 32;
  const float f = cs::bit_cast<float>(uint32_t(x[2])), g = cs::bit_cast<float>(uint32_t(x[3]));
  const auto fb = ca::bounds(f < g ? f : g, f < g ? g : f); o[5] = uint64_t(cs::bit_cast<uint32_t>(fb.lower())) | uint64_t(cs::bit_cast<uint32_t>(fb.upper())) << 32;
  o[6] = uint64_t(ca::bounds<-5, 100>().lower()) ^ uint64_t(ca::static_bounds<0u, 255u>::upper()) << 32;
  int arr[4] = {int(lo), 1, 2, 3}; const auto imm = ca::immediate(int(x[0] % 10), ca::bounds<0, 9>()); const auto def = ca::deferred(arr + 1, ca::bounds(int(-3), int(3)));
  (void)imm; (void)def;
  o[7] = guides(int(x[0]), arr); o[8] = sizeof(ca::runtime_bounds<int64_t>) | sizeof(ca::static_bounds<0, 1>) << 8 | sizeof(ca::runtime_bounds<int8_t>) << 16;
  o[9] = uint64_t(cs::is_trivially_copyable_v<ca::runtime_bounds<double>>) | uint64_t(cs::is_default_constructible_v<ca::runtime_bounds<int>>) << 1;
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint64_t> h(kRows * 10);
  if (!from || !to || std::fread(h.data(), 8, kRows * 4, from) != kRows * 4 || cudaMalloc(&in, kRows * 32) || cudaMalloc(&out, kRows * 80) || cudaMemcpy(in, h.data(), kRows * 32, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 80)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint64_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 80, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 8, kRows * 10, to) != kRows * 10) return 1;
  return std::fclose(to);
}
