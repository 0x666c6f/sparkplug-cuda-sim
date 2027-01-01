// SPDX-License-Identifier: Apache-2.0
// Fixed-size __shared__ arrays where each lane keeps to elements of its own, without any barrier, and the same kernels with one access more, which another lane's write conflicts with.
// Unchanged source for nvcc -rdc=true and g++. A device runs the first kind alone: the second has no right answer.
#include <stdint.h>

enum { THREADS = 64, LANE = 37, OTHER = 22 };  // in two warps
struct Mixed { uint16_t a; uint8_t b, c; uint32_t d; };

__shared__ uint8_t bytes[THREADS];
__shared__ uint16_t halves[2][THREADS];
namespace inner { __shared__ __align__(64) uint64_t wide[THREADS]; }
extern __shared__ uint32_t of_the_other_file[THREADS];

// The one access more: LANE reads or writes the element of OTHER.
template <class A>
__device__ __forceinline__ void once_more(volatile A* element, int how, uint32_t& sum) {
  if (threadIdx.x != LANE) return;
  if (how == 1) sum += (uint32_t)*element;
  if (how == 2) *element = 1;
}
template <class A>
__device__ __forceinline__ uint32_t own(volatile A* array, int at, int other, int how) {
  array[at] = (A)(threadIdx.x * 5 + 3);
  uint32_t sum = (uint32_t)array[at];
  once_more(array + other, how, sum);
  return sum;
}

__device__ uint32_t arrays(int which, int how) {
  __shared__ float3 vectors[THREADS];
  __shared__ Mixed mixed[THREADS];
  const int t = threadIdx.x;
  const auto turned = [](int i) { return (i * 29 + 11) % THREADS; };  // each index once
  uint32_t r = 0;
  if (which == 0) r = own(bytes, t, OTHER, how);
  if (which == 1) r = own(halves[1], t, OTHER, how);
  if (which == 2) r = own(inner::wide, turned(t), turned(OTHER), how);
  if (which == 3) r = own(of_the_other_file, t, OTHER, how);
  if (which == 4) r = own(&vectors[0].x, 3 * t + 1, 3 * OTHER + 1, how);
  if (which == 5) {
    // Two lanes in the same element, each in fields of its own.
    volatile Mixed* const pair = &mixed[t / 2];
    if (t % 2) pair->b = (uint8_t)(t * 5 + 3), r = pair->b;
    else pair->d = t * 5 + 3, r = pair->d;
    if (t == LANE && how == 1) r += mixed[OTHER / 2].d;
    if (t == LANE && how == 2) ((volatile Mixed*)mixed)[OTHER / 2].d = 1;
  }
  return r;
}
