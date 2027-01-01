/* cuda_pipeline.h — in place of the toolkit's: the same names and types, and the same bytes. That is also true of what one would not expect (docs/CUDA_SCOPE.md):
 * wait(batch) leaves that batch in flight, and an object larger than one copy gets only the start of its source. pipeline::arrive_on for a barrier of libcu++ is absent. */
#ifndef CUDA_EMU_CUDA_PIPELINE_H
#define CUDA_EMU_CUDA_PIPELINE_H

#include "cuda_awbarrier.h"
#include "cuda_pipeline_primitives.h"

namespace nvcuda {
namespace experimental {

template <size_t N, typename T>
__device__ inline auto segment(T* ptr) -> T (*)[N] {
  return (T(*)[N])ptr;
}

class pipeline {
 public:
  __device__ pipeline() : current_batch(0) {}
  pipeline(const pipeline&) = delete;
  pipeline(pipeline&&) = delete;
  pipeline& operator=(const pipeline&) = delete;
  pipeline& operator=(pipeline&&) = delete;

  __device__ size_t commit() {
    __pipeline_commit();
    return current_batch++;
  }
  __device__ void commit_and_wait() {
    (void)commit();
    wait_prior<0>();
  }
  __device__ void wait(size_t batch) { __pipeline_wait_prior(current_batch > batch ? current_batch - batch : 0); }
  template <unsigned N>
  __device__ void wait_prior() {
    __pipeline_wait_prior(N);
  }
  __device__ void arrive_on(awbarrier& barrier) { __pipeline_arrive_on(&barrier.barrier); }

 private:
  size_t current_batch;
};

namespace __pipeline_internal {
/* `bytes` of which the first `given` come from the source, and the others are 0. By cp.async if it goes from global to shared memory. */
__device__ inline void copy_unit(void* dst, const void* src, uint32_t bytes, uint32_t given) {
  if (emu::in_block(dst) && !emu::in_block(src) && !emu::in_local(src)) return emu::copy_async_filled(dst, src, bytes, given);
  if (((uintptr_t)dst | (uintptr_t)src) & (bytes - 1)) emu::stop("memcpy_async: an address is not aligned to the size of the copy");
  memcpy(dst, src, given);
  memset((char*)dst + given, 0, bytes - given);
}
}  // namespace __pipeline_internal

template <class T>
__device__ inline void memcpy_async(T& dst, const T& src, pipeline&) {
  if (!__is_trivially_copyable(T)) {
    dst = src;
    return;
  }
  const char* const from = reinterpret_cast<const char*>(&src);
  char* const to = reinterpret_cast<char*>(&dst);
  for (size_t at = 0; at < sizeof(T);) {
    const size_t left = sizeof(T) - at;
    size_t unit = 1;
    for (size_t n = 16; n > 1; n /= 2)
      if (alignof(T) >= n && left >= n) {
        unit = n;
        break;
      }
    // The toolkit's copies of 4, 8 and 16 bytes all go from the start of the source to the start of the destination.
    if (unit >= 4) __pipeline_internal::copy_unit(to, from, uint32_t(unit), uint32_t(unit));
    else memcpy(to + at, from + at, unit);
    at += unit;
  }
}
template <class T, size_t DstN, size_t SrcN>
__device__ inline void memcpy_async(T (*dst)[DstN], const T (*src)[SrcN], pipeline&) {
  static_assert(sizeof(*dst) == 4 || sizeof(*dst) == 8 || sizeof(*dst) == 16, "Unsupported copy size.");
  static_assert(sizeof(*src) <= sizeof(*dst), "Source size must be less than or equal to destination size.");
  if (__is_trivially_copyable(T)) {
    __pipeline_internal::copy_unit(*dst, *src, sizeof(*dst), sizeof(*src));
  } else {
    for (size_t i = 0; i < DstN; ++i) (*dst)[i] = i < SrcN ? (*src)[i] : T();
  }
}

}  // namespace experimental
}  // namespace nvcuda

#endif
