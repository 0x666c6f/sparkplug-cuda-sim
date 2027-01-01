// SPDX-License-Identifier: Apache-2.0
// A kernel and its __shared__ array in a shared library.
#include <stdint.h>
extern "C" void library_kernel(const uint4* from, uint32_t* out, int over) {
  __shared__ __align__(16) unsigned char in_library[520];
  const int t = threadIdx.x;
  __nv_memcpy_async_shared_global_8(in_library + 8 * t, from + t, 8);
  if (over && t == 0) __nv_memcpy_async_shared_global_16(in_library + 512, from, 16);
  asm volatile("cp.async.commit_group;" : : : "memory");
  asm volatile("cp.async.wait_group 0;" : : : "memory");
  __syncthreads();
  out[t] = *(const uint32_t*)(in_library + 8 * (t ^ 33) + 4);
}
