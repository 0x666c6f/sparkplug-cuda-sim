// SPDX-License-Identifier: Apache-2.0
// <cuda/mdspan> in a kernel: cuda::layout_stride_relaxed with negative and zero strides and an offset (a reversed, a broadcast and a transposed
// view), cuda::strides, device_mdspan, restrict_mdspan and shared_memory_mdspan; host_mdspan on the host. The same source for nvcc and for
// the emulator. (DLPack conversions are not here: neither CUDA 13.5 nor the bundled headers have <dlpack/dlpack.h>.)
// mdspan IN OUT: IN has 2,048 rows of 4 words (rows, columns, an index, a kind of view); OUT gets 8 words of 8 bytes for each row.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/mdspan>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace cs = cuda::std;
using Ext = cs::dextents<int, 2>; using Map = cuda::layout_stride_relaxed::mapping<Ext>; using St = Map::strides_type;
static_assert(!Map::is_always_unique() && !Map::is_always_exhaustive() && cs::is_same_v<St, cuda::strides<int, cuda::dynamic_stride, cuda::dynamic_stride>>);
constexpr int kData = 64;
struct Kernel { __device__ void operator()(const int64_t* in, int64_t* out, const int* data) const {
  __shared__ int tile[16][16];
  const uint32_t t = threadIdx.x, r = blockIdx.x * blockDim.x + t; const int64_t* x = in + 4 * r; int64_t* o = out + 8 * r;
  for (uint32_t k = t; k < 256; k += blockDim.x) tile[k / 16][k % 16] = data[k % kData] * 3 + int(k / 16);
  __syncthreads();
  const int R = int(x[0] % 8) + 1, C = int(x[1] % 8) + 1, i = int(x[2] % R), j = int((x[2] >> 8) % C), kind = int(x[3] % 4);
  // the views of an R x C row-major block of data
  const Map m = kind == 0 ? Map(Ext(R, C), St(-C, 1), (R - 1) * C)   // rows reversed
              : kind == 1 ? Map(Ext(R, C), St(1, 0), 0)               // each row is the same column
              : kind == 2 ? Map(Ext(R, C), St(1, R), 0)               // the transpose of a C x R block
                          : Map(Ext(R, C), St(C, 1), 0);              // as layout_right
  const cs::mdspan<const int, Ext, cuda::layout_stride_relaxed> v(data, m);
#ifdef FAULT_FLIP  // the column counted from the other end
  o[0] = v(i, C - 1 - j);
#else
  o[0] = v(i, j);
#endif
  o[1] = m(i, j); o[2] = m.required_span_size(); o[3] = int64_t(m.is_unique()) | int64_t(m.is_exhaustive()) << 1 | int64_t(m.is_strided()) << 2 | int64_t(m.offset()) << 8;
  o[4] = m.stride(0) * 1000 + m.stride(1);
  const cuda::device_mdspan<const int, Ext> d(data, R, C); o[5] = d(i, j);
  const cuda::restrict_mdspan<const int, Ext> rs(data, Ext(R, C)); o[6] = rs(R - 1 - i, C - 1 - j);
  const cuda::shared_memory_mdspan<int, cs::extents<int, 16, 16>> s(&tile[0][0]); o[7] = s(i + 8, j + 8);
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; int64_t *in, *out; int* data; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<int64_t> h(kRows * 8 + 1); std::vector<int> d(kData);
  for (int k = 0; k < kData; ++k) d[k] = k * 37 % 101 - 50;
  if (!from || !to || std::fread(h.data(), 8, kRows * 4, from) != kRows * 4 || cudaMalloc(&in, kRows * 32) || cudaMalloc(&out, kRows * 64) || cudaMalloc(&data, kData * 4)
      || cudaMemcpy(in, h.data(), kRows * 32, cudaMemcpyHostToDevice) || cudaMemcpy(data, d.data(), kData * 4, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 64)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const int64_t*)in, out, (const int*)data); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 64, cudaMemcpyDeviceToHost)) return 1;
  const cuda::host_mdspan<const int, cs::extents<int, 8, 8>> hm(d.data()); int64_t sum = 0;  // the host's view of the same numbers
  for (int a = 0; a < 8; ++a) for (int b = 0; b < 8; ++b) sum = sum * 31 + hm(a, b);
  h[kRows * 8] = sum;
  if (std::fwrite(h.data(), 8, kRows * 8 + 1, to) != kRows * 8 + 1) return 1;
  return std::fclose(to);
}
