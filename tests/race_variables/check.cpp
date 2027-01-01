// SPDX-License-Identifier: Apache-2.0
// `__shared__` variables with a size of their own under the race check. Synthetic, on the CPU: no claim about a device's order or time.
// Each kernel that must stop has a twin that a barrier puts in order, or that keeps to its own bytes, and which must run to the end with the right values.
#include "shared_races.h"

#include "../atomics_fence/cases.h"

namespace {
#define T threadIdx.x
#define ME blockIdx.x
alignas(128) thread_local uint8_t region[8192];
alignas(128) uint32_t g[4096];
volatile uint32_t sink;
const char kRace[] = "a data race in a __shared__ variable";
void want(bool ok) { if (!ok) emu::stop("another value"); }
void none() {}
void block() { __syncthreads(); }
void warp() { __syncwarp(); }
typedef void (*Step)();

// NVIDIA's sample dxtc adds up its colors like this. A device whose lanes go in step has the right sums, and nothing in the program says that they do.
__shared__ float3 sums[16];
template <Step Between>
void color_sums() {
  if (T < 16) sums[T] = make_float3(T, 1, 2);
  __syncthreads();
  for (uint32_t n = 8; n; n /= 2) {
    if (T < 16) {
      const float3 other = sums[T ^ n];
      Between();
      sums[T].x += other.x, sums[T].y += other.y, sums[T].z += other.z;
    }
    if (T >= 16) Between();
    __syncthreads();
  }
  if (Between == block) want(T >= 16 || (sums[T].x == 120 && sums[T].y == 16 && sums[T].z == 32));
}

template <Step Between>
void neighbor() {
  __shared__ uint32_t words[64];
  words[T] = T + 7;
  Between();
  sink = words[T ^ 1];
  if (Between != none) want(words[T ^ 1] == (T ^ 1) + 7);
}
template <Step Between>
void one_word() {
  __shared__ int word;
  if (T == 40) word = 5;
  Between();
  if (T == 3) sink = word;
}
template <Step Between>
void read_then_write() {
  __shared__ int word;
  if (T == 3) sink = word;
  Between();
  if (T == 40) word = 5;
}
void of_the_file();
__shared__ uint64_t file_words[64];
template <Step Between>
void two_functions() {
  file_words[T] = T;
  Between();
  of_the_file();
}
void __attribute__((noinline)) of_the_file() { sink = uint32_t(file_words[63 - T]); }
struct Pair { short a; char b, c; };
template <int Other>
void parts() {  // bytes of one word
  __shared__ Pair pairs[2];
  if (T == 1) pairs[1].b = 1;
  if (T == 33) (&pairs[1].b)[Other] = 2;
  __syncthreads();
  if (!T) sink = pairs[1].b + pairs[1].c;  // or no store is left
}
template <Step Between>
void last_byte() {  // of a word that is written as a whole
  __shared__ uint32_t words[2];
  if (T == 1) words[1] = 0x05000000u;
  Between();
  if (T == 33) sink = ((const unsigned char*)&words[1])[3];
  if (T == 33 && Between == block) want(sink == 5);
}
template <Step Between>
void by_memcpy() {
  __shared__ uint4 rows[64];
  const uint4 mine = make_uint4(T, T, T, T);
  memcpy(&rows[T], &mine, 16);
  Between();
  uint4 other;
  memcpy(&other, &rows[(T + 32) % 64], 16);
  sink = other.x;
}
template <bool Reset>
void counted() {
  __shared__ int count;
  if (!T) count = 0;
  if (Reset) __syncthreads();
  atomicAdd(&count, 1);
  __syncthreads();
  if (Reset) want(count == 64);
}
void atomic_and_read() {
  __shared__ int count;
  atomicAdd(&count, 1);
  if (T == 9) sink = count;
}
void published(bool fences) {
  __shared__ int data, flag;
  if (!T) data = 5;
  if (!T && fences) __threadfence();
  if (!T) atomicExch(&flag, 1);
  if (T == 40 && *(volatile int*)&flag == 1) {
    if (fences) __threadfence();
    sink = data;
  }
}
// The same variable is another one in each block.
void of_each_block() {
  __shared__ uint32_t mine[64];
  mine[T] = 100 * ME + T;
  __syncthreads();
  want(mine[63 - T] == 100 * ME + 63 - T);
}
void last_block_wrote() {  // block 0 does not write, so its first read has nothing before it, and block 1 does so behind a barrier
  __shared__ int word;
  sink = word;
  __syncthreads();
  if (T == ME) word = 3;
}
template <Step Between>
void beside_the_launch_memory() {
  __shared__ uint32_t words[64];
  uint32_t* const launch = (uint32_t*)region;
  words[T] = launch[T] = T;
  Between();
  sink = words[T ^ 32];
}
void votes() {
  __shared__ int seen[64];
  seen[T] = __syncthreads_or(T == 5) + __syncthreads_and(T < 64) + __syncthreads_count(T < 7);
  __syncthreads();
  want(seen[63 - T] == 1 + 1 + 7);
}
// The variable of another block of the cluster.
#define META __cluster_barrier_arrive(), __cluster_barrier_wait()
template <bool Barrier>
void of_the_other_block() {
  __shared__ uint32_t words[32];
  words[T] = 0;
  META;
  uint32_t* const other = (uint32_t*)__cluster_map_shared_rank(words, __clusterRelativeBlockRank() ^ 1u);
  other[T] = 100 + T;
  if (Barrier) META;
  sink = words[31 - T];
  if (Barrier) want(words[31 - T] == 131 - T);
  META;
}
}  // namespace

int main() {
  emu::shared_region(region, sizeof region);
  for (const char* order : {"legacy", "ascending", "descending", "seeded:7", "interleaved:3"}) {
    setenv("CUDA_EMU_WARP_ORDER", order, 1);
    const auto with = [&](const char* name, const char* error, uint32_t blocks, void (*kernel)()) { one(std::string(name) + ", " + order, error, [=] { emu::run_grid(blocks, 64, 256, kernel); }); };
    with("sums as in dxtc", kRace, 1, color_sums<none>);
    with("sums with a barrier behind the reads", nullptr, 2, color_sums<block>);
    with("the word of the neighbor", kRace, 1, neighbor<none>);
    with("behind __syncwarp", nullptr, 2, neighbor<warp>);
    with("behind __syncthreads", nullptr, 2, neighbor<block>);
    with("one word in two warps", kRace, 1, one_word<none>);
    with("the same behind __syncwarp", kRace, 1, one_word<warp>);
    with("the same behind __syncthreads", nullptr, 2, one_word<block>);
    with("a write behind a read", kRace, 1, read_then_write<none>);
    with("the same with a barrier", nullptr, 2, read_then_write<block>);
    with("a variable of the file", kRace, 1, two_functions<none>);
    with("the same with a barrier", nullptr, 2, two_functions<block>);
    with("one byte twice", kRace, 1, parts<0>);
    with("two bytes of a word", nullptr, 2, parts<1>);
    with("the last byte of a word", kRace, 1, last_byte<none>);
    with("the same with a barrier", nullptr, 2, last_byte<block>);
    with("memcpy", kRace, 1, by_memcpy<none>);
    with("memcpy with a barrier", nullptr, 2, by_memcpy<block>);
    with("a store and atomics", kRace, 1, counted<false>);
    with("a store, a barrier and atomics", nullptr, 2, counted<true>);
    with("an atomic and a plain read", kRace, 1, atomic_and_read);
    with("beside the memory of the launch", kRace, 1, beside_the_launch_memory<none>);
    with("the same with a barrier", nullptr, 2, beside_the_launch_memory<block>);
    with("the same variable in three blocks", nullptr, 3, of_each_block);
    with("a block behind one that wrote", nullptr, 3, last_block_wrote);
    with("votes of the block", nullptr, 2, votes);
    for (const bool barrier : {false, true})
      one(std::string("another block of the cluster, ") + (barrier ? "with a barrier, " : "") + order, barrier ? nullptr : kRace, [=] {
        emu::blocks_together(2, [] { emu::shared_region(region, sizeof region); });
        emu::run_grid(4, 32, 2, 256, barrier ? of_the_other_block<true> : of_the_other_block<false>);
      });
  }
  setenv("CUDA_EMU_WARP_ORDER", "ascending", 1);
  one("a word with fences", nullptr, [] { emu::run_grid(1, 64, 256, [] { published(true); }); });
  one("the same without them", kRace, [] { emu::run_grid(1, 64, 256, [] { published(false); }); });
  return told();
}
