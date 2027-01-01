// SPDX-License-Identifier: Apache-2.0
// A failing assert in a kernel on a GB10: the errors of the launch, of the synchronizations and of the last-error calls after it, of
// later work, and what cudaDeviceReset gives back. Each call in its own statement. nvcc -std=c++17 -arch=sm_121a program.cu
#include <cuda_runtime.h>
#include <cassert>
#include <cstdio>

__global__ void fails(int n) { assert(threadIdx.x + blockIdx.x * 1000 != unsigned(n)); }
__global__ void passes(int* out) { out[threadIdx.x] = int(threadIdx.x) + 1; }

static void line(const char* what, int e) {
  const int peek = int(cudaPeekAtLastError());
  printf("%s: error %d, peek %d\n", what, e, peek);
}

int main(int argc, char**) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  int* out = nullptr;
  line("malloc before", int(cudaMallocManaged(&out, 256 * sizeof(int))));
  void* args0[] = {&out};
  line("passing launch with arguments", int(cudaLaunchKernel(passes, dim3(1), dim3(32), args0, 0, nullptr)));
  line("sync before", int(cudaDeviceSynchronize()));
  int n = argc > 1 ? 7 : 3005;  // block 3, thread 5 fails
  void* args[] = {&n};
  line("failing launch", int(cudaLaunchKernel(fails, dim3(4), dim3(32), args, 0, nullptr)));
  line("stream sync", int(cudaStreamSynchronize(nullptr)));
  line("device sync", int(cudaDeviceSynchronize()));
  line("get last error", int(cudaGetLastError()));
  line("get last error again", int(cudaGetLastError()));
  line("passing launch after", int(cudaLaunchKernel(passes, dim3(1), dim3(32), args0, 0, nullptr)));
  line("sync after", int(cudaDeviceSynchronize()));
  int* more = nullptr;
  line("malloc after", int(cudaMalloc(&more, 64)));
  int host[4] = {9, 9, 9, 9};
  line("memcpy after", int(cudaMemcpy(host, out, sizeof host, cudaMemcpyDefault)));
  cudaStream_t s = nullptr;
  line("stream create after", int(cudaStreamCreate(&s)));
  int count = -1;
  line("device count after", int(cudaGetDeviceCount(&count)));
  printf("count %d\n", count);
  line("reset", int(cudaDeviceReset()));
  line("get last error after reset", int(cudaGetLastError()));
  out = nullptr;
  const int m = int(cudaMallocManaged(&out, 256 * sizeof(int)));
  line("malloc after reset", m);
  line("passing launch after reset", int(cudaLaunchKernel(passes, dim3(1), dim3(32), args0, 0, nullptr)));
  void* args1[] = {&out};
  line("passing launch after reset with arguments", int(cudaLaunchKernel(passes, dim3(1), dim3(32), args1, 0, nullptr)));
  line("sync after reset", int(cudaDeviceSynchronize()));
  if (m == 0 && out) printf("out %d %d\n", out[0], out[31]);
  return 0;
}
