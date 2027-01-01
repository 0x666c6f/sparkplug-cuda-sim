// SPDX-License-Identifier: Apache-2.0
// cuda::device::is_address_from and the address-space builtins for pointers into __constant__ variables, and for others: the same source for nvcc and
// for the emulator. space IN OUT: IN is not read beyond its size check; OUT gets, for each pointer, one byte per space (global, shared, constant, local)
// from is_address_from, then __isGlobal, __isShared, __isConstant, __isLocal.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/memory>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
namespace cd = cuda::device;
__constant__ unsigned table[4] = {1, 2, 3, 4};
__constant__ double one = 1.0;
struct Pair { int a; unsigned char b[3]; };
__constant__ Pair pair = {7, {8, 9, 10}};
constexpr int kPointers = 8, kAnswers = 8;
struct Kernel { __device__ void operator()(unsigned char* out, const unsigned* global) const {
  __shared__ unsigned sh[4];
  unsigned local[2] = {threadIdx.x, 1};
  sh[threadIdx.x % 4] = local[0];
  const void* ptrs[kPointers] = {
#ifdef FAULT_POINTER   // the first pointer into global memory instead of the table
      global,
#else
      table,
#endif
      table + 1, table + 3, &one, &pair.b[2], global + 1, sh + 2, local + 1};
  const cd::address_space spaces[] = {cd::address_space::global, cd::address_space::shared, cd::address_space::constant, cd::address_space::local};
  for (int i = 0; i < kPointers; ++i) {
    unsigned char* o = out + i * kAnswers;
    for (int s = 0; s < 4; ++s) o[s] = cd::is_address_from(ptrs[i], spaces[s]);
#ifdef FAULT_SPACE     // constant asked as global
    o[2] = cd::is_address_from(ptrs[i], cd::address_space::global);
#endif
    o[4] = __isGlobal(ptrs[i]); o[5] = __isShared(ptrs[i]); o[6] = __isConstant(ptrs[i]); o[7] = __isLocal(ptrs[i]);
  }
  out[kPointers * kAnswers] = local[1] + sh[threadIdx.x % 4] * 0 + table[0] * 0;   // keeps local and sh in memory
} };
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  FILE* in = std::fopen(argv[1], "rb"); if (!in) return 3; std::fclose(in);
  cuda::stream s{cuda::devices[0]};
  unsigned char* d; unsigned* g;
  constexpr size_t bytes = kPointers * kAnswers + 1;
  if (cudaMalloc(&d, bytes) || cudaMalloc(&g, 16) || cudaMemset(d, 0xC3, bytes)) return 4;
  cuda::launch(s, cuda::make_config(cuda::block_dims<1>(), cuda::grid_dims(1)), Kernel{}, d, (const unsigned*)g); s.sync();
  unsigned char h[bytes];
  if (cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost) || cudaFree(d) || cudaFree(g)) return 5;
  FILE* out = std::fopen(argv[2], "wb"); if (!out) return 6;
  const bool ok = std::fwrite(h, 1, bytes, out) == bytes; return std::fclose(out) == 0 && ok ? 0 : 7;
}
