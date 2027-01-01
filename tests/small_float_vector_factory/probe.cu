// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp8.h>
#include <cstdio>

#ifdef __CUDACC__
__host__ __device__
#endif
static unsigned convert(unsigned i) {
  const double n = static_cast<double>(i);
  return __nv_fp8x4_e4m3(make_double4_32a(-0.0, n + 0.125, -n - 0.5, 464.0 + n)).__x;
}

#ifdef __CUDACC__
__global__ void capture(unsigned* out) {
  const unsigned i = threadIdx.x;
  out[i] = convert(i);
}
#endif

int main() {
  unsigned words[256];
#ifdef __CUDACC__
  unsigned* device = nullptr;
  if (cudaMalloc(&device, sizeof(words)) != cudaSuccess) return 1;
  capture<<<1, 256>>>(device);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpy(words, device, sizeof(words), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(device) != cudaSuccess) return 2;
#else
  for (unsigned i = 0; i < 256; ++i) words[i] = convert(i);
#endif
  return std::fwrite(words, sizeof(unsigned), 256, stdout) == 256 ? 0 : 3;
}
