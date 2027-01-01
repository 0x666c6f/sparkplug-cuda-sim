# CUDA Tile C++

[docs/TILE_CXX.md](../../docs/TILE_CXX.md) has the rules. [tiles.cu](tiles.cu) is one source for `nvcc --enable-tile` and for the emulator.

| Part of `check.py` | What it holds | Bytes |
|---|---|---|
| `real` | FP32, FP64, FP16 and BF16: each operator, four roundings, flushing to zero, `fma`, `max`, `min`, comparisons. 4,096 pairs each, with special numbers against each other, and quotients and products on both sides of the smallest normal number | 2,588,672 |
| `whole` | Eight types of whole numbers with each operator | 2,732,032 |
| `casts` | All 168 pairs of two types, the roundings, and `saturate_finite` | 3,563,520 |
| `shapes` | Shapes, broadcasting, reductions, views over the edges of a tensor in three layouts, tiles of pointers, each padding, `bid` | 28,416 |
| `sums` | `sum`, `prod`, `partial_sum` and `partial_prod` in both directions, `reduce_max`, `reduce_min`, `max_element` and `min_element` of seven types, over 2 to 1,024 numbers of like size, that cancel, and special ones; with four roundings and flushing to zero; and along each dimension of a tile of three, with sums that are exact | 3,961,904 |
| `products` | `matmul` and `mma` of FP32, FP64, FP16 onto FP16 and FP32, BF16, and signed and unsigned 8 bits, in 24 shapes from 1 × 4 × 16 to 64 × 64 × 16 and with up to 8 matrices at once: numbers of like size, that cancel, subnormal and special ones, and whole numbers beside the ends of 32 bits. Some with tiles that were loaded in other ways, and with a transposed result | 22,519,680 |
| `atomics` | Each atomic function on tiles of pointers, with and without a mask, on eight types: what was there and what is there after it. Special numbers against each other. 64 blocks, each with places of its own | 5,636,096 |
| `views` | `strided_view` and `gather_scatter_view` inside a tensor and over its edges, atomics of 64 blocks on one tensor, `irange`, `permute`, `repack`, and each `assume_…` | 414,464 |
| `functions` | The functions of `<math.h>`: every number of 16 bits, 32,768 of FP32 with special ones and dense ranges, and of FP64 the roots, `ceil` and `floor`; approximate and flushing forms | 11,206,656 |
| `small` | `__nv_fp8_e4m3`, `__nv_fp8_e8m0`, `__nv_fp4_e2m1` and `__nv_tf32`: conversions from and to each other type, over all their numbers and with each rounding that CUDA has, paddings, `matmul` and `mma` in nine shapes, and `scaled_mma` for its four pairs of factors and scales | 8,381,568 |
| `layouts` | `repack` of `bool` and `__nv_fp4_e2m1`, which take one bit and four, casts of their bits, and tiles over the edges of tensors with padded lines | 17,984 |
| `types` | [types.cu](types.cu): 509 lines on which types, shapes and layouts go together, with what rounding, and what comes out, against CUDA's own header | |
| `stops` | 18 cases that must stop, with their words | |
| `faults` | 15 changes of the source, one at a time. Each shows in its groups | |
| `refused` | 18 uses that CUDA's header does not take, and three that it does and the emulator does not | |

The first eleven run in three orders of the blocks. One GB10 (CUDA 13.5, `tileiras` for `sm_121`) gave the 3,704 digests of [gb10.txt](gb10.txt) on 29 and 30 December 2026, twice the same. With a CUDA toolkit and a GB10, from this folder:

```sh
nvcc -std=c++20 --enable-tile -arch=sm_121 tiles.cu -o tiles
mkdir out && for part in real whole casts shapes sums products atomics views functions small layouts; do ./tiles $part out/$part; done
python3 -IB check.py digests out     # the lines of gb10.txt
nvcc -std=c++20 --enable-tile -arch=sm_121 types.cu -o types && ./types     # types.txt
```

## The order of a sum

A sum of a, −a and ½, with a large a, is ½ only if the first two meet first. Tiles with such numbers at drawn places tell the order in which a GB10 adds up. For a tile of one dimension, of FP32, FP64, FP16 and BF16, sums and products alike:

1. Rows of 128 numbers, one after the other onto the first
2. In each 32, the upper half onto the lower one, then the same with 16, 8, 4 and 2
3. What is left of the 32s: those that are 64 apart, then those that are 32 apart

A scan joins numbers at distances of 1, 2, 4, 8 and 16 within each 32, and then takes the end of one 32 into the next.

`tileiras` lays a tile of more dimensions out by what the kernel does with it, and the order goes with that. Along its first dimension a tile of 16 × 16 has the steps 8, 4, 2, 1 if it was loaded as it is, and 8, 1, 4, 2 if it was loaded as 256 numbers and then went through `reshape`.

## How a product of matrices is added up

M × N is the size of the result, for all matrices of the tile together, and K the extent that both factors have. `tileiras` takes one of two ways, and they give other bits:

| | On tensor cores | Lane by lane |
|---|---|---|
| FP64 | 256 elements or more, M and N multiples of 8 | Else |
| FP16, BF16 | 512 elements or more, M a multiple of 16, N and K of 8 | Else |
| 8 bits | 512 elements or more, M and K multiples of 16, N of 8 | Else |
| `__nv_fp8_e4m3` | 512 elements or more, M a multiple of 16, N and K of 8 | Else |
| `__nv_tf32` | 512 elements or more, M a multiple of 16, N of 8, K of 4 | Else |
| FP32 | Never | Always |
| C of `mma` | Comes first | Comes last |
| The sum | [Of the instructions](../mma_forms/README.md): 16 products at once for 16 bits, 32 or 16 for 8 bits, 8 for `__nv_tf32`, one fused after the other for FP64 | One after the other along K, fused, in FP32 or FP64. One rounding to FP16 at the end |
| Whole numbers past 32 bits | Stay at the limit after each instruction | Wrap |

Lane by lane, `tileiras` sometimes rounds every second product before it adds it: always for BF16 with fewer than 512 elements, where it shows only beside the end of the range of FP32, and the emulator does so too. For FP32 it goes with how the kernel loaded the tiles. A result of 4 × 128 with K = 16,
and one of 32 × 32 with K = 64, had this from tiles that went through `reshape`, and not from those that were loaded as they are. The emulator fuses all of FP32, and the two are not among the shapes here.

`__nv_tf32` loses the low 13 bits of a word on tensor cores, and keeps them lane by lane.

With `__nv_tf32` and K = 4 on tensor cores, `tileiras` of CUDA 13.5 gives wrong products: rows 8 to 15 of each 16 are computed from rows 0 to 7 of A. Six shapes from 16 × 32 to 128 × 8, loaded in two ways, all had this. The emulator does the same, so that a kernel gives here what it gives on a GB10.

`scaled_mma` takes the block-scaled instructions for 512 elements or more, M a multiple of 16, N of 8 and K of 32 for `__nv_fp8_e4m3` or 64 for `__nv_fp4_e2m1`. Below that, it goes lane by lane: factors and scales are multiplied in FP32, each step is fused, and C comes last. The two ways differ in more than the order:
a scale of `__nv_fp8_e4m3` keeps its sign lane by lane, and a tensor core does not look at it.

## The functions of `<math.h>`

`tileiras` calls what `nvcc` has for threads. On a GB10 16 functions of FP32, FP64, FP16 and BF16, 2²⁰ numbers each, gave the same words as `sinf`, `exp` and so on in a kernel of threads, but for 14 results of FP64 `pow`. So the emulator takes them from [device_math.h](../../emu/device_math.h), whose FP32 functions
were held to a GB10 for all 2³² inputs. FP16 and BF16 go by way of FP32. `round_approximate` is `__expf`, `__tanhf`, `sqrt.approx` and `div.approx`, and `round_full` of a quotient is `div.full`.

Not compared: what an atomic function with a mask gives for an element without it, pairs of two different FP64 NaNs, and whole numbers divided by 0 or −1.
