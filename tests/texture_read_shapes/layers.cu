// layers.cu: what a GB10 reads from a layered 2D array of FP32 (4 x 4 x 3, texel value layer * 100 + y * 4 + x, default texture description) with
// tex2D, tex1DLayered and tex3D, which are reads of another number of dimensions. The case of tests/texture/refuse.cpp "layers" is the first line.
#include <cuda_runtime.h>
#include <stdio.h>
__global__ void k(cudaTextureObject_t t, float* o) {
  o[0] = tex2D<float>(t, 1, 1);
  o[1] = tex2D<float>(t, 2.5f, 3.5f);
  o[2] = tex1DLayered<float>(t, 1, 0);
  o[3] = tex1DLayered<float>(t, 2.5f, 1);
  o[4] = tex3D<float>(t, 1, 1, 1);
  o[5] = tex2DLayered<float>(t, 1, 1, 1);  // the control: a read that fits
}
int main() {
  const cudaChannelFormatDesc f = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
  cudaArray_t a = nullptr;
  printf("array %d\n", (int)cudaMalloc3DArray(&a, &f, make_cudaExtent(4, 4, 3), cudaArrayLayered));
  float v[48];
  for (int l = 0; l < 3; l++) for (int i = 0; i < 16; i++) v[l * 16 + i] = float(l * 100 + i);
  cudaMemcpy3DParms p = {};
  p.srcPtr = make_cudaPitchedPtr(v, 16, 4, 4), p.dstArray = a, p.extent = make_cudaExtent(4, 4, 3), p.kind = cudaMemcpyHostToDevice;
  printf("copy %d\n", (int)cudaMemcpy3D(&p));
  cudaResourceDesc r = {};
  r.resType = cudaResourceTypeArray, r.res.array.array = a;
  cudaTextureDesc t = {};
  cudaTextureObject_t o = 0;
  printf("object %d\n", (int)cudaCreateTextureObject(&o, &r, &t, nullptr));
  float* d = nullptr;
  cudaMalloc(&d, 64);
  cudaMemset(d, 0x5a, 64);
  k<<<1, 1>>>(o, d);
  printf("launch %d sync %d\n", (int)cudaGetLastError(), (int)cudaDeviceSynchronize());
  float h[6];
  cudaMemcpy(h, d, 24, cudaMemcpyDeviceToHost);
  const char* names[] = {"tex2D(1,1)", "tex2D(2.5,3.5)", "tex1DLayered(1,0)", "tex1DLayered(2.5,1)", "tex3D(1,1,1)", "tex2DLayered(1,1,1)"};
  for (int i = 0; i < 6; i++) { unsigned b; memcpy(&b, &h[i], 4); printf("%s %08x %g\n", names[i], b, h[i]); }
  return 0;
}
