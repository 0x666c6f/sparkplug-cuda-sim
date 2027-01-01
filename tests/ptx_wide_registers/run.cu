// SPDX-License-Identifier: Apache-2.0
// One thread runs every spelling of wide.cu; the records go to wide.bin. The input is bound as read-only
// (emu::weights), as .nc requires. Its 32-bit words alternate in sign: odd words have the top bit set.
#include WIDE

constexpr unsigned input_bytes = 8192;

__global__ void run(const unsigned char* in, unsigned char* out, unsigned long long policy) {
  all_parts(in, out, policy);
}

int main() {
  // Aligned as cudaMalloc's memory is, so that every access is aligned to its size.
  const size_t out_bytes = size_t(spellings) * record;
  auto* in = static_cast<unsigned char*>(aligned_alloc(256, input_bytes));
  auto* out = static_cast<unsigned char*>(aligned_alloc(256, (out_bytes + 255) / 256 * 256));
  if (!in || !out) return 2;
  memset(out, 0xa5, out_bytes);
  uint64_t z = 0x243f6a8885a308d3ull;
  for (unsigned i = 0; i < input_bytes; ++i) {
    z ^= z << 13, z ^= z >> 7, z ^= z << 17;
    in[i] = uint8_t(z >> 24);
  }
  for (unsigned w = 0; w < input_bytes / 4; ++w) in[4 * w + 3] = (in[4 * w + 3] & 0x7fu) | ((w & 1u) << 7);
  const unsigned long long policy = 0x14f0000000000000ull;  // createpolicy.fractional.L2::evict_last 1.0
#ifdef __CUDACC__
  unsigned char *din, *dout;
  if (cudaMalloc(&din, input_bytes) || cudaMalloc(&dout, out_bytes)) return 2;
  cudaMemcpy(din, in, input_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(dout, out, out_bytes, cudaMemcpyHostToDevice);
  run<<<1, 1>>>(din, dout, policy);
  if (const cudaError_t e = cudaDeviceSynchronize()) {
    fprintf(stderr, "%s\n", cudaGetErrorString(e));
    return 2;
  }
  cudaMemcpy(out, dout, out_bytes, cudaMemcpyDeviceToHost);
#else
  alignas(128) static thread_local uint32_t storage[1024];
  emu::shared_region(storage, sizeof storage);
  emu::weights(in, input_bytes);
  emu::run_grid(1, 1, 0, [&] { run(in, out, policy); });
#endif
  FILE* f = fopen("wide.bin", "wb");
  return !f || fwrite(out, 1, out_bytes, f) != out_bytes || fclose(f) ? 3 : 0;
}
