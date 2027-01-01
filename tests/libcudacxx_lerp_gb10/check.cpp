// SPDX-License-Identifier: Apache-2.0
// cuda::std::lerp on the emulator, in the layout of gb10.cu: reads rows "a b t" (hex words of T: -DLERP_TYPE=0 float, 1 double, 2 __half, 3 __nv_bfloat16)
// and prints "a b t lerp(a, b, t)". CUDA_EMU_FTZ is nvcc's -ftz=true.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda/std/cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#if LERP_TYPE == 0
typedef float T; typedef unsigned int W;
#elif LERP_TYPE == 1
typedef double T; typedef unsigned long long W;
#elif LERP_TYPE == 2
typedef __half T; typedef unsigned short W;
#else
typedef __nv_bfloat16 T; typedef unsigned short W;
#endif
static T value(W w) { T v; std::memcpy(&v, &w, sizeof v); return v; }
static W word(T v) { W w; std::memcpy(&w, &v, sizeof w); return w; }
#if LERP_TYPE < 2
static_assert(cuda::std::lerp(T(1), T(3), T(0.5)) == T(2), "a constant expression keeps libcu++'s own");
#endif
static_assert(cuda::std::lerp(1.0L, 3.0L, 0.5L) == 2.0L, "long double keeps libcu++'s own");
int main() {
  std::vector<W> in;
  unsigned long long v;
  while (std::scanf("%llx", &v) == 1) in.push_back(W(v));
  const int d = int(2 * sizeof(W));
  for (size_t i = 0; i + 2 < in.size(); i += 3) {
    const W r = word(cuda::std::lerp(value(in[i]), value(in[i + 1]), value(in[i + 2])));
#if LERP_TYPE == 1
    // Operands of other types promote to double and take the same steps.
    if (word(cuda::std::lerp(1, value(in[i + 1]), value(in[i + 2]))) != word(cuda::std::lerp(1.0, value(in[i + 1]), value(in[i + 2])))) return 2;
#endif
    std::printf("%0*llX %0*llX %0*llX %0*llX\n", d, (unsigned long long)in[i], d, (unsigned long long)in[i + 1], d, (unsigned long long)in[i + 2], d, (unsigned long long)r);
  }
}
