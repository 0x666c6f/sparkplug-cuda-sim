// GB10 capture of cuda::std::lerp, the source of gb10.txt: reads rows "a b t" (hex words of T: -DKIND=0 float, 1 double, 2 __half, 3 __nv_bfloat16) and prints "a b t lerp(a, b, t)".
// nvcc -arch=sm_121a -O0 or -O3, -ftz=false or true, of CUDA 13.0 and 13.5: 32 programs, GB10 gate job 3072.
#include <cuda/std/cmath>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstring>
#include <vector>
#if KIND == 0
typedef float T; typedef unsigned int W;
#elif KIND == 1
typedef double T; typedef unsigned long long W;
#elif KIND == 2
typedef __half T; typedef unsigned short W;
#else
typedef __nv_bfloat16 T; typedef unsigned short W;
#endif
__global__ void k(const T* p, T* r, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) r[i] = cuda::std::lerp(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }
int main() {
  std::vector<W> in; unsigned long long v; while (std::scanf("%llx", &v) == 1) in.push_back(W(v));
  const int n = int(in.size() / 3); std::vector<W> out(n); T *dp, *dr; cudaMalloc(&dp, in.size() * sizeof(W)); cudaMalloc(&dr, n * sizeof(W));
  cudaMemcpy(dp, in.data(), in.size() * sizeof(W), cudaMemcpyHostToDevice); k<<<(n + 255) / 256, 256>>>(dp, dr, n);
  if (cudaMemcpy(out.data(), dr, n * sizeof(W), cudaMemcpyDeviceToHost)) return 3;
  const int d = int(2 * sizeof(W));
  for (int i = 0; i < n; ++i) std::printf("%0*llX %0*llX %0*llX %0*llX\n", d, (unsigned long long)in[3 * i], d, (unsigned long long)in[3 * i + 1], d, (unsigned long long)in[3 * i + 2], d, (unsigned long long)out[i]);
}
