# CUDA Tile C++

`#include <cuda_tile.h>` takes a kernel of CUDA Tile C++ as it is: blocks work on whole tiles, not on threads. It needs `-std=c++20` and `-DCUDA_EMU_ENABLE_HALF_CLASSES`, both for the whole build, and it is outside API 1.

```cpp
#include <cuda_builtins.h>
#include <cuda_tile.h>
namespace ct = cuda::tiles;

__tile_global__ void square(const float* from, float* to) {
  auto x = ct::partition_view(ct::tensor_span(from, ct::extents<unsigned, 64>{}), ct::shape<16>{});
  auto y = ct::partition_view(ct::tensor_span(to, ct::extents<unsigned, 64>{}), ct::shape<16>{});
  auto t = x.load(ct::bid().x);
  y.store(t * t, ct::bid().x);
}

emu::run_tiles(4, [&] { square(from, to); });  // square<<<4>>>(from, to)
```

A program needs a [region of shared memory](CUDA_SCOPE.md) for its launches, as for other kernels.

## What there is

| | |
|---|---|
| Elements | Whole numbers of 8 to 64 bits, `bool`, `float`, `double`, `__half`, `__nv_bfloat16`, and pointers to them. `__nv_fp8_e4m3`, `__nv_fp8_e8m0`, `__nv_fp4_e2m1` and `__nv_tf32`, which have no arithmetic of their own, as with CUDA |
| Types | `tile`, `shape`, `extents`, `strides`, `offsets`, `integral_constant` with `_ic`, the concepts, and the types of results. They are those of CUDA's header |
| Arithmetic | `+ - * / %`, `add`, `sub`, `mul`, `div`, `fma` with the four roundings, and with `round_subnormals_to_zero` for `float`. `ceildiv`, `floordiv`, `mulhi`, `abs`, `max`, `min` with and without `propagate_nan` |
| Functions | `sqrt` with its roundings, `rsqrt`, `exp`, `exp2`, `log`, `log2`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `pow`, `powi`, `atan2`, `ceil`, `floor`, and the forms with `round_approximate`, `round_full` and `round_subnormals_to_zero`. Of `double` only `sqrt`, `ceil` and `floor` |
| Bits, comparisons | `& \| ^ ~ << >>`, all six comparisons, `&& \|\| !`, `isnan`, `isinf`, `select` |
| Conversions | `element_cast`, to a shorter type also toward zero and from `double` in all four roundings, `element_bitcast` |
| Shapes | Broadcasting, `reshape`, `broadcast`, `transpose`, `permute`, `repack`, `cat`, `extract`, `insert`, `iota`, `full`, `zeros`, `ones` |
| Reductions | `sum` and `prod`, with the four roundings and `round_subnormals_to_zero` too, `reduce_max`, `reduce_min`, `max_element`, `min_element`, `reduce_bitand`, `reduce_bitor`, `reduce_bitxor`, `all_of`, `any_of` |
| Scans | `partial_sum` and `partial_prod`, forward and backward, with the same roundings |
| Products of matrices | `matmul` and `mma`, of two or three dimensions, for `float`, `double`, `__half`, `__nv_bfloat16`, `__nv_fp8_e4m3`, `__nv_tf32` and whole numbers of 8 bits. `scaled_mma` for `__nv_fp8_e4m3` and `__nv_fp4_e2m1` with scales |
| Memory | `tensor_span` with `layout_right`, `layout_left`, their padded forms and `layout_strided`, `partition_view` with `load`, `store`, `load_masked` with each padding, `store_masked`, and `load`, `store` and their `_masked` forms with tiles of pointers |
| Views | `strided_view` and `gather_scatter_view` with the same members, and their `atomic_load` and `atomic_store` |
| Atomics | On tiles of pointers `atomic_load`, `atomic_store`, `atomic_add`, `atomic_sub`, `atomic_max`, `atomic_min`, `atomic_and`, `atomic_or`, `atomic_xor`, `atomic_xchg`, `atomic_compare_exchange`, each with `_masked`. `partition_view` and `strided_view` have those that need no result |
| The block | `bid`, `num_blocks`, `irange` |
| Promises | `assume_bounded`, `assume_divisible`, `assume_aligned`, `assume_blocked` and their relatives. The emulator checks each: one that does not hold stops, where CUDA leaves everything open |

## What a GB10 does that a reader may not expect

- **A NaN** comes out as 7fffffff or 7fff, also from `-x` and `abs`. FP64 keeps one of its operands, made quiet. If both operands of a sum or product are NaNs, `tileiras` picks which one, and the emulator's pick can be the other.
- **`max` and `min`** take −0 as less than +0, and a number before a NaN.
- **With `round_subnormals_to_zero`** a result is 0 if it is below the normal numbers after it is rounded to 24 bits as if the exponent went on. So a product just below 2⁻¹²⁶ can become 0 or 2⁻¹²⁶.
- **`mulhi`** takes both operands as numbers without a sign, for types that have one too.
- **A floating point number becomes one of 8 bits** by way of 16 bits: it ends at the limits of 16 bits, and the upper half is lost. 300 is 44 as `int8_t`. The other whole numbers end at their own limits. With `saturate_finite` those of 8 bits do so too: 300 is 127.
- **`repack` counts bits:** a `bool` has one and a `__nv_fp4_e2m1` four, the first element lowest. So 8 of `bool` make one byte, though each takes a byte in memory.
- **A NaN becomes** 0, or the top bit alone if one of the two types has 64 bits. With `saturate_finite` it is always 0.

- **The order of a sum** of floating point numbers is up to `tileiras`, and depends on how the kernel lays the tile out, not only on the sum itself. The emulator has one order for all: [that of a GB10 for a tile of one dimension](../tests/tile_cxx/README.md#the-order-of-a-sum).
  Rounded sums, products and scans of such tiles have the bits of the GB10. With more dimensions the last bits can differ. Sums that are exact, and all other reductions, do not depend on the order.
- **`max_element` and `min_element`** give the first of equal numbers, and pass over a NaN.

- **`mma` takes tensor cores** for a result of 512 elements, or 256 of FP64, and adds up lane by lane below that. The bits differ, and whole numbers past 32 bits stay at the limit with the first way and wrap with the second. [The rules](../tests/tile_cxx/README.md#how-a-product-of-matrices-is-added-up) are measured, and the emulator follows them.
  With FP32 `tileiras` can round some products first, by how the kernel loaded the tiles. Here each step is fused.

- **`__nv_tf32` with K = 4** gives wrong products for a result of 512 elements or more: `tileiras` of CUDA 13.5 takes rows 0 to 7 of A for rows 8 to 15 as well. The emulator gives the same numbers. K = 8 and more are right.
- **A padding of `__nv_tf32`** other than zero is not that number: its bits end up 13 places too low. So −0 in memory is 00040000.

- **Atomic sums of `float`** in global memory take a subnormal number as 0 and give none, as [for threads](CUDA_SCOPE.md). `atomic_compare_exchange` compares the bits: −0 is not +0. A block's atomics run one element after the other, and a tile may name a place twice.

## What is not there

| Missing | What happens |
|---|---|
| Functions such as `exp` and `sin` of `double` | They do not compile |
| `__nv_fp8_e5m2` as an element | It does not compile |
| `__nv_fp8_ue5m3` as an element | It does not compile. `tileiras` refuses it for a GB10 as well |
| Fusing | `tileiras` rounds `x * y + z` once, if nothing else uses the product. Here each operator rounds. Write `fma` where the bits matter |

These stop with a message, where CUDA leaves the result open: a tile that is not wholly in its tensor without `_masked`, a whole number divided by 0, a shift by the width or more, a `bool` made from the bits of another byte than 0 or 1, `extract` and `insert` of a part that is not there, and memory that is null or not aligned.

[The tests](../tests/tile_cxx/README.md) hold each of these to a GB10.
