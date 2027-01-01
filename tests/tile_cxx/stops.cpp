// SPDX-License-Identifier: Apache-2.0
// What CUDA leaves open stops with a message. stops NUMBER
#include <cuda_builtins.h>
#include <cuda_tile.h>
#include <cstdio>
#include <cstdlib>
namespace ct = cuda::tiles;
volatile int nothing = 0;
int zero_of(int) { return nothing; }
int main(int, char** argv) {
  alignas(128) static unsigned char region[4096];
  alignas(8) static int data[64];
  emu::shared_region(region, sizeof region);
  emu::run_tiles(1, [&] {
    using T = ct::tile<int, ct::shape<8>>;
    const auto view = ct::partition_view(ct::tensor_span(data, ct::extents(20u)), ct::shape<8>{});
    const T x = view.load(1), zero = ct::zeros<T>();
    switch (atoi(argv[1])) {
      case 0: view.store(view.load_masked(2) + x, 0); view.store_masked(x, 2); break;
      case 1: view.load(2); break;
      case 2: view.store(x, 2); break;
      case 3: view.store(x / zero, 0); break;
      case 4: view.store(x % zero, 0); break;
      case 5: view.store(x << 32, 0); break;
      case 6: view.store(x >> -1, 0); break;
      case 7: ct::partition_view(ct::tensor_span((int*)((char*)data + 2), ct::extents(20u)), ct::shape<8>{}).load(0); break;
      case 8: ct::partition_view(ct::tensor_span((int*)nullptr, ct::extents(20u)), ct::shape<8>{}).load(0); break;
      case 9: ct::extract(x, ct::shape<4>{}, 2); break;
      case 10: view.load(-1); break;
      case 11: (void)ct::assume_bounded<0, 6>(ct::iota<T>()); break;
      case 12: (void)ct::assume_divisible<4>(ct::iota<T>()); break;
      case 13: (void)ct::assume_blocked(ct::iota<T>(), ct::shape<2>{}); break;
      case 14: (void)ct::assume_aligned_strided<8, 4, 0>(&data[0] + ct::iota<T>() * 2); break;
      case 15: for (int i : ct::irange(0, 8, int(zero_of(0)))) (void)i; break;
      case 16: ct::strided_view(ct::tensor_span(data, ct::extents(20u)), ct::shape<8>{}, ct::strides<unsigned, 5>{}).atomic_add(x, ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{}, 3); break;
      case 18: (void)ct::element_bitcast<bool>(ct::element_cast<unsigned char>(ct::iota<T>())); break;
      case 17: ct::atomic_add((int*)((char*)data + 2) + ct::iota<T>(), x, ct::memory_order_relaxed_t{}); break;
    }
  });
  if (atoi(argv[1]) == 0)  // far more than the stack of a kernel
    emu::run_tiles(1, [&] {
      using Big = ct::tile<double, ct::shape<512, 256>>;
      const Big x = ct::element_cast<double>(ct::iota<ct::tile<int, ct::shape<512, 256>>>()), y = ct::full<Big>(2);
      Big z = x + y;
      z = x * y - z;
      auto last = ct::extract(ct::transpose(z), ct::shape<1, 1>{}, 255, 511);
      if (double(last) != 131071. - 2) abort();
    });
  puts("done");
}
