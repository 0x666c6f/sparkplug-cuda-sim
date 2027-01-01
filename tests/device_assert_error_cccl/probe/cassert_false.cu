// SPDX-License-Identifier: Apache-2.0
// <cuda/std/cassert> in a kernel: assert holds, and evaluates its condition once, as NDEBUG is not defined.
// The same source for nvcc and for the emulator.
// cassert IN OUT: IN has 2,048 numbers of 8 bytes; OUT gets 3 words of 8 bytes for each.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/cassert>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#ifdef NDEBUG
#error "the test needs assert"
#endif
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out) const {
  const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; uint64_t x = in[r] | 1, steps = 0, evaluated = 0; uint64_t* o = out + 3 * r;
  while (x != 1 && steps < 1000) {  // the steps of Collatz, each held by an assert that counts how often it is evaluated
    const uint64_t next = x & 1 ? 3 * (x >> 1) + 2 : x >> 1;  // (3x + 1) / 2 for odd x, without overflow
    assert((++evaluated, next != 0));
    x = next; ++steps;
  }
  assert(steps == evaluated);
#ifdef FAULT_FALSE  // an assert that does not hold, in one thread
  assert(r != 1000);
#endif
  o[0] = x; o[1] = steps; o[2] = evaluated;
} };
constexpr uint32_t kThreads = 256, kBlocks = 8, kRows = kThreads * kBlocks;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint64_t> h(kRows * 3);
  if (!from || !to || std::fread(h.data(), 8, kRows, from) != kRows || cudaMalloc(&in, kRows * 8) || cudaMalloc(&out, kRows * 24) || cudaMemcpy(in, h.data(), kRows * 8, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 24)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kThreads>(), cuda::grid_dims(kBlocks)), Kernel{}, (const uint64_t*)in, out);
  if (const cudaError_t e = cudaStreamSynchronize(stream.get()); e != cudaSuccess) { std::fprintf(stderr, "the kernel: %s\n", cudaGetErrorName(e)); return 2; }
  if (cudaMemcpy(h.data(), out, kRows * 24, cudaMemcpyDeviceToHost) || std::fwrite(h.data(), 8, kRows * 3, to) != kRows * 3) return 1;
  return std::fclose(to);
}
