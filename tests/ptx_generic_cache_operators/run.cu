// SPDX-License-Identifier: Apache-2.0
// One thread runs every statement of generic.cu; the records go to generic.bin. Global, shared and local memory
// each get the first 4,096 input bytes, XOR 0x00, 0x5a and 0xc3. Usage: run [misaligned]
//   misaligned: one ld.cg.u32 two bytes past a word of shared memory (a GB10 stops with 716) instead of the rows.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define GENERIC_NOINLINE __noinline__
#else
#include "cuda_builtins.h"
#include "ptx_inline.h"
#include "ptx_traps.h"
#define GENERIC_NOINLINE __attribute__((noinline))
#endif

template <class T>
__device__ __forceinline__ void keep(unsigned char* to, T value) {
  memcpy(to, &value, sizeof value);
}

#include GENERIC

constexpr unsigned input_bytes = 8192, space_bytes = 4096;

__global__ void run(const unsigned char* in, unsigned char* out, unsigned char* g, unsigned char* shared_base,
                    int misaligned) {
#ifdef __CUDACC__
  __shared__ __align__(16) unsigned char sh[space_bytes];
  (void)shared_base;
#else
  unsigned char* sh = shared_base;
#endif
  alignas(16) unsigned char lo[space_bytes];
  for (unsigned i = 0; i < space_bytes; ++i) {
    g[i] = in[i];
    sh[i] = in[i] ^ 0x5au;
    lo[i] = in[i] ^ 0xc3u;
  }
  if (misaligned) {
    uint32_t x;
    asm volatile("ld.cg.u32 %0, [%1];" : "=r"(x) : "l"(sh + 2) : "memory");
    keep(out, x);
    return;
  }
  all_parts(in, out, g, sh, lo);
}

int main(int argc, char** argv) {
  const int misaligned = argc > 1 && strcmp(argv[1], "misaligned") == 0;
  // Aligned as cudaMalloc's memory is, so that every access is aligned to its size.
  const size_t out_bytes = size_t(statements) * record;
  auto* in = static_cast<unsigned char*>(aligned_alloc(256, input_bytes));
  auto* out = static_cast<unsigned char*>(aligned_alloc(256, (out_bytes + 255) / 256 * 256));
  auto* g = static_cast<unsigned char*>(aligned_alloc(256, space_bytes));
  if (!in || !out || !g) return 2;
  memset(out, 0xa5, out_bytes);
  uint64_t z = 0x243f6a8885a308d3ull;
  for (unsigned i = 0; i < input_bytes; ++i) {
    z ^= z << 13, z ^= z >> 7, z ^= z << 17;
    in[i] = uint8_t(z >> 24);
  }
#ifdef __CUDACC__
  unsigned char *din, *dout, *dg;
  if (cudaMalloc(&din, input_bytes) || cudaMalloc(&dout, out_bytes) || cudaMalloc(&dg, space_bytes)) return 2;
  cudaMemcpy(din, in, input_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dout, out, out_bytes, cudaMemcpyHostToDevice);
  run<<<1, 1>>>(din, dout, dg, nullptr, misaligned);
  if (const cudaError_t e = cudaDeviceSynchronize()) {
    fprintf(stderr, "%d %s\n", int(e), cudaGetErrorString(e));
    return 4;
  }
  cudaMemcpy(out, dout, out_bytes, cudaMemcpyDeviceToHost);
#else
  alignas(256) static unsigned char storage[2 * space_bytes];  // room for the emulator's guard behind the block's bytes
  emu::shared_region(storage, sizeof storage);
  emu::run_grid(1, 1, space_bytes, [&] { run(in, out, g, storage, misaligned); });
#endif
  FILE* f = fopen("generic.bin", "wb");
  return !f || fwrite(out, 1, out_bytes, f) != out_bytes || fclose(f) ? 3 : 0;
}
