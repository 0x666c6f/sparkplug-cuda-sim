// refused.cu: each txq query of a texture object in a kernel of its own, and what its launch gives on a GB10: width, height, depth and
// txq.level.width run; the others do not launch (cudaErrorSymbolNotFound, 500). A line has the query, the launch error, the sync and the value.
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>
#define K(name) __global__ void k_##name(unsigned long long t, unsigned* o) { unsigned v; asm volatile("txq." #name ".b32 %0, [%1];" : "=r"(v) : "l"(t)); *o = v; }
K(width) K(height) K(depth) K(channel_data_type) K(channel_order) K(normalized_coords) K(array_size) K(num_mipmap_levels) K(num_samples)
K(force_unnormalized_coords) K(filter_mode) K(addr_mode_0) K(addr_mode_1) K(addr_mode_2)
__global__ void k_lw(unsigned long long t, unsigned* o) { unsigned v; asm volatile("txq.level.width.b32 %0, [%1], %2;" : "=r"(v) : "l"(t), "r"(1)); *o = v; }
int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  cudaArray_t a; const cudaChannelFormatDesc d = cudaCreateChannelDesc<float>(); cudaMallocArray(&a, &d, 37, 11);
  cudaResourceDesc r; memset(&r, 0, sizeof r); r.resType = cudaResourceTypeArray, r.res.array.array = a;
  cudaTextureDesc t; memset(&t, 0, sizeof t); cudaTextureObject_t o = 0; printf("make %d\n", (int)cudaCreateTextureObject(&o, &r, &t, nullptr));
  unsigned* out; cudaMalloc(&out, 4);
  void (*ks[])(unsigned long long, unsigned*) = {k_width, k_height, k_depth, k_channel_data_type, k_channel_order, k_normalized_coords, k_array_size, k_num_mipmap_levels, k_num_samples, k_force_unnormalized_coords, k_filter_mode, k_addr_mode_0, k_addr_mode_1, k_addr_mode_2, k_lw};
  for (int i = 0; i < 15; i++) {
    cudaMemset(out, 0x5a, 4);
    ks[i]<<<1, 1>>>(o, out);
    const int l = (int)cudaGetLastError(), s = (int)cudaDeviceSynchronize();
    unsigned v = 0; cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost);
    static const char* names[] = {"width", "height", "depth", "channel_data_type", "channel_order", "normalized_coords", "array_size", "num_mipmap_levels", "num_samples", "force_unnormalized_coords", "filter_mode", "addr_mode_0", "addr_mode_1", "addr_mode_2", "level.width"};
    printf("%s launch %d sync %d value %x\n", names[i], l, s, v);
  }
  return 0;
}
