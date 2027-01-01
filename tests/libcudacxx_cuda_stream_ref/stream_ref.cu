// SPDX-License-Identifier: Apache-2.0
// <cuda/stream_ref>: cuda::stream_ref of streams made with priorities, its get, ==, !=, invalid_stream, priority (clamped to the device's
// range), device, id, query(get_stream), cuda::get_stream, sync, is_done and record_event, around work launched on it. The same source
// for nvcc and for the emulator.
// stream_ref IN OUT: IN has 64 rows of 2 words (a priority, a count); OUT gets 10 words of 8 bytes for each row, then the priority range.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/stream>
#include <cuda/stream_ref>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
struct Holder { cuda::stream_ref s; cuda::stream_ref get_stream() const noexcept { return s; } };
struct Add { __device__ void operator()(int64_t* p, int64_t k) const { atomicAdd(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(k + threadIdx.x)); } };
constexpr int kRows = 64;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<int64_t> x(kRows * 2), h(kRows * 10 + 2);
  if (!from || !to || std::fread(x.data(), 8, kRows * 2, from) != kRows * 2) return 1;
  int least = 0, greatest = 0; if (cudaDeviceGetStreamPriorityRange(&least, &greatest)) return 1;
  h[kRows * 10] = least; h[kRows * 10 + 1] = greatest;
  cudaStream_t other; if (cudaStreamCreate(&other)) return 1; const cuda::stream_ref o{other};
  int64_t* sum; if (cudaMalloc(&sum, 8)) return 1;
  for (int r = 0; r < kRows; ++r) {
    cudaStream_t raw; if (cudaStreamCreateWithPriority(&raw, cudaStreamNonBlocking, int(x[2 * r]))) return 1;
    const cuda::stream_ref s{raw}; const cuda::stream_ref copy = s; int64_t* w = h.data() + 10 * r;
    w[0] = s.priority(); w[1] = s.device().get();
    w[2] = int64_t(s == cuda::stream_ref{raw}) | int64_t(s != o) << 1 | int64_t(s != cuda::invalid_stream) << 2 | int64_t(cuda::stream_ref{cuda::invalid_stream} == cuda::invalid_stream) << 3
         | int64_t(s.get() == raw) << 4 | int64_t(s.query(cuda::get_stream) == s) << 5 | int64_t(cuda::get_stream(Holder{s}) == s) << 6;
#ifdef FAULT_SAME_ID  // a copy with the id of another stream
    w[3] = int64_t(copy.id() == o.id()) | int64_t(s.id() != o.id()) << 1;
#else
    w[3] = int64_t(copy.id() == s.id()) | int64_t(s.id() != o.id()) << 1;
#endif
    if (cudaMemsetAsync(sum, 0, 8, raw)) return 1;
    cuda::launch(s, cuda::make_config(cuda::block_dims<64>(), cuda::grid_dims(4)), Add{}, sum, x[2 * r + 1]);
    const auto done = s.record_event(); s.sync();
    w[4] = int64_t(s.is_done()) | int64_t(done.is_done()) << 1;
    if (cudaMemcpy(w + 5, sum, 8, cudaMemcpyDeviceToHost)) return 1;
    w[6] = cudaStreamQuery(raw); int prio = 99; w[7] = cudaStreamGetPriority(raw, &prio); w[8] = prio;
    unsigned flags = 0; cudaStreamGetFlags(raw, &flags); w[9] = flags;
    if (cudaStreamDestroy(raw)) return 1;
  }
  if (std::fwrite(h.data(), 8, h.size(), to) != h.size()) return 1;
  return std::fclose(to);
}
