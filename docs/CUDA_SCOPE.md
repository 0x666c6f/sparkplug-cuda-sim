# Supported CUDA

These are the names of API 1. [tests/api.cpp](../tests/api.cpp) holds each to its type, and does not compile when one is
gone. All other names in the headers are internal: they can change without a new API number.

| Header | Names |
|---|---|
| `cuda_emu.h`, launch | `emu::run_grid`, `emu::shared_region`, `emu::weights`, `emu::stop` |
| `cuda_emu.h`, for PTX wrappers | `emu::copy_async`, `emu::copies_commit`, `emu::copies_wait`, `emu::ldmatrix_x4`, `emu::mma_fp16`. Outside API 1: `emu::ldmatrix_x2` |
| `cuda_emu.h`, device | `__fmul_rn`, `__fadd_rn`, `__fmaf_rn`, `__float2int_rn`, `__uint_as_float`, `__float_as_uint`, `__byte_perm`, `__popc`, `__ldg`, `__cvta_generic_to_shared`, `min`, `max` |
| `fdiv_rn.h`, included by `cuda_emu.h` | `emu::div_rn`, `__fdiv_rn` |
| `fsub_rn.h`, which `cuda_emu.h` does not include | `emu::sub_rn`, `__fsub_rn` |
| `cuda_builtins.h` | `threadIdx`, `blockIdx`, `gridDim`, `blockDim`, `__syncthreads`, `__syncwarp`, `__shfl_xor_sync`, `__shfl_up_sync`, `__ballot_sync` |
| `cuda_fp16.h` | `half`, `__float2half_rn`, `__half2float`, `__ushort_as_half`, `__half_as_ushort` |
| `cuda_runtime.h`, types | `uint2`, `uint3`, `uint4`, `float2`, `float4`, `dim3`, `make_uint2`, `make_float2` |
| `cuda_runtime.h`, qualifiers | `__host__`, `__device__`, `__forceinline__`, `__launch_bounds__`, `__global__`, `__shared__` |
| `cuda_runtime.h`, for launchers | `cudaStream_t`, `cudaEvent_t`, `cudaLaunchAttribute`, `cudaLaunchConfig_t`, `cudaLaunchAttributePriority`, `cudaLaunchAttributeProgrammaticStreamSerialization` |
| `mxf4_emu.h` | `p1::mma_mxf4_fragments`, `p1::emu_rounding` |
| `ptx_traps.h` | `asm`, `asm volatile` |
| `api.h` | `emu::require_build`, `CUDA_EMULATOR_API`, `CUDA_EMULATOR_ABI` |

`gridDim` and `blockDim` are macros. A file that also fills in a `cudaLaunchConfig_t` must do so before it includes
`cuda_builtins.h`.

## What they do

An explicit include of `approx_ftz.h` adds three internal FP32 helpers outside API 1.
`emu::ex2_approx_ftz`, `emu::rcp_approx_ftz` and `emu::rsqrt_approx_ftz` model the
flush-to-zero forms using GB10 integer coefficients. They need no capture
at runtime. The previous algorithms are available under `emu::portable_approx`.
For a separate measured reference, include `gb10_approx_ftz.h` and load the
supplied table into `emu::Gb10ApproxFtz`.
All three operations matched every binary32 input word in one complete capture,
including NaN results. This is specific to the measured device and instructions.
See [replay interfaces and limits](../tests/approx_ftz/README.md).

For the CUDA 13.5 division functions and the sine and cosine of a phase in
cycles, include `gb10_math.h`. The three cycle functions and `__fdividef`
require [measured tables on the calling thread](../tests/cycles/README.md).
The default precision functions `fdivide` and `fdividef` need no tables.

[FP32 division](INTEGRATION_FDIV_RN.md) rounds once to nearest even and preserves subnormals.

| Part | Supported | Limits |
|---|---|---|
| Launch | `emu::run_grid` with a grid, a block size, dynamic shared memory and a body | Blocks of up to 1,024 threads in [any shape](#the-shape-of-a-block). At most 101,376 bytes of shared memory. See [the size of a launch](#the-size-of-a-launch). |
| Blocks | One after the other, in configurable order. Opt-in [clusters](#clusters-and-distributed-shared-memory). | By default blocks never overlap in time, and a kernel whose blocks wait for each other does not end. For that there are [blocks side by side](#blocks-side-by-side). |
| Threads | Fibers on one host thread. The default warp order is drawn anew at block barriers; opt-in fixed, seeded and interleaved orders are available. | A wrong order can be found, but one run does not show that there is no race. See [adversarial scheduling](#adversarial-scheduling-and-byte-comparison) and the [shared/registered-global race check](#opt-in-race-check-for-shared-memory). |
| Barriers | `__syncthreads`, `__syncwarp(mask = 0xffffffffu)` | Checks source site, participant membership and rendezvous generations. Calls from the host or a warp callback stop outside a running lane. A warp mask synchronizes only its named lanes; disjoint groups can progress independently. Refuses missing participants, deadlocked mask/site disagreements, and mixed warp instructions. Arbitrary skipped source-loop iterations at a single site are not inferable if every participant still makes the same number of rendezvous. See [barrier controls](../tests/barrier_guard/README.md). Outside API 1, `emu::last_warp_sync_site()` and `emu::last_warp_sync_site(lane)` read the site of the last `__syncwarp` that a lane of the calling warp passed in its block, or null, and `emu::last_warp_sync_mask()` and `(lane)` its mask, or 0: a key that does not depend on the host compiler's code layout ([warp_sync_site](../tests/warp_sync_site/README.md)). |
| Block count and all-true vote | Opt-in `__syncthreads_count(int)` returns how many threads of the block have a nonzero predicate. Opt-in `__syncthreads_and(int)` returns 1 if all have one and 0 otherwise. | Define `CUDA_EMU_ENABLE_SYNCTHREADS_COUNT` or `CUDA_EMU_ENABLE_SYNCTHREADS_AND` before `cuda_builtins.h`. Outside API 1. All threads must take part: a kernel in which a thread ends before the vote stops. Same site limits as block barriers. They are macros of one argument, as `__syncthreads_or` is: put a predicate with a comma outside round brackets, such as `pick<1, 2>(x)`, in brackets of its own, or it does not compile. See [tests](../tests/block_votes/README.md). |
| Block vote | Opt-in `__syncthreads_or(int)` returns 1 for any nonzero predicate in the block and 0 otherwise. | Define `CUDA_EMU_ENABLE_SYNCTHREADS_OR` before `cuda_builtins.h`. Outside API 1. Same site and participation limits as block barriers. See [tests](../tests/syncthreads_or/README.md). |
| Warp | `__shfl_xor_sync`, `__shfl_up_sync`, `__ballot_sync` | Also over [a part of a warp](#shuffles-of-a-part-of-a-warp). |
| Memory | Shared and global memory, `cp.async` with groups and waits, [also by CUDA's own headers and with barriers in shared memory](#asynchronous-copies-and-barriers-in-shared-memory), `__ldg` from the registered weights | Checks copy alignment, shared bounds and the full registered range for `__ldg`. Ordinary global loads have no general bounds check. |
| Tensor | `ldmatrix` x4 and x2 b16, `mma` m16n8k16 for FP16, the MXFP4 `mma` with its operand layout | The FP16 one adds [as a GB10 does](#the-sum-inside-an-mma). For the opt-in integer ones see [s8 with s8](../tests/mma_s8/README.md) and [u8 with s8 and u4 with s4](../tests/int_mma/README.md). Opt-in: [every matrix product of a GB10 by its PTX name](#every-matrix-product-by-its-ptx-name). |
| Numbers | FP32 multiply, add, subtract, fused multiply-add and round to integer; FP16 conversion | Set the host to round to nearest, ties to even, with gradual underflow. In particular, `__fmul_rn` and `__fadd_rn` use the [host rounding mode](../tests/host_rounding/probe.cpp). Build the caller with `-ffp-contract=off`. |
| Inline PTX | [Opt-in translator, exact forms and GB10 captures](INLINE_PTX.md) for conversions, packed addition, warp MMA, matrix loads, global loads, copy groups and cache hints. | [ptx_traps.h](../emu/ptx_traps.h) still stops by default. Unknown forms stop by name. No cache timing or grid overlap. |

The [atomic functions](#opt-in-atomic-functions) cover integers, `float`, `double`, FP16, BF16, `float2`, `float4` and 128 bits.
For host-side memory allocation and copies, streams, events, contexts, devices, error strings, and Driver API entry points
(outside API 1), see [Runtime and Driver API](RUNTIME_DRIVER_API.md). CUDA arrays and textures are [behind a switch](#opt-in-texture-objects). `<<<>>>` launch lowering and
the Driver API's `CUarray` remain unsupported here (its copy paths fail closed with `CUDA_ERROR_NOT_SUPPORTED`).

## FP32 contraction in W25 expert sums

In a host translation of Sparkplug's `k_expert<X_W25, STAGE, 1>`, the four updates
`total += scale * c` round the FP32 product and then the sum. The supported build
uses `-ffp-contract=off`. A CUDA build can instead issue one FFMA per update,
rounding the exact product plus the previous total once. The emulator cannot
infer that choice from C++ source. Keep contraction off and select the operation
at the affected site. Use `__fmaf_rn(scale, c, total)` for one rounding or
`__fadd_rn(total, __fmul_rn(scale, c))` for two.

For a complete 64-column group, [w25.h](../emu/w25.h) provides both choices
explicitly, outside API 1. Its four FP16 matrix instructions keep their own
[accumulation rule](#the-sum-inside-an-mma). The choice affects only the FP32
scale and add after the fourth instruction. It leaves the order of the four W2
partial sums to the caller. The helper does not cover the activation, rotation,
route weighting or normalization. In particular, host `tanhf` may differ from
CUDA's. A [separate two-stage test](../tests/w25/README.md) follows the
measured activation instructions for two synthetic inputs. Both rounding modes
match the corresponding GB10 outputs and the default build matches fused.
These checks cover the routed rows before normalization, with clamp 2.5 only.

## Optional conversion and arithmetic headers

The [small floating-point tests](../tests/small_float/README.md) cover the raw
conversions in `cuda_fp4.h`, `cuda_fp6.h` and `cuda_fp8.h`, plus paired add,
multiply and fused multiply-add in `fp32_pairs.h`. These follow CUDA 13.5
and are outside API 1. Include the relevant header explicitly.

## Registered vector loads

`__ldg` first checks that every byte belongs to the range passed to `emu::weights`.
It then requires an absolute address divisible by 8 for `uint2` and `float2`, or
16 for `uint4` and `float4`, before copying any vector bytes. Keep the underlying
objects alive and suitably aligned. The host two-component structs still have
four-byte alignment on the supported builds. Use `alignas(8)` or stronger on
their storage. The four-component structs retain 16-byte alignment.
`uint3` still represents indices but cannot be loaded with `__ldg`, even with
an explicit template argument. Scalar loads retain their existing type rules.

See the [CUDA vector alignment table and low-level loads, §5.4.8.3](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)
and [device memory size and alignment](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#device-memory-accesses).
These diagnostics do not model cache behavior or predict the result of a misaligned device access.

## Kernel files without the runtime API

Define `CUDA_EMU_CORE_TYPES_ONLY`, and `cuda_emu.h`, `half.h`, `small_float.h` and `fp32_pairs.h` take only
qualifiers, vector types and `dim3`, from `cuda_core_types.h`. A file that calls the host's runtime API includes
`cuda_runtime.h` itself, before or after them. The types and the compiled code are the same, so files with and
without the switch can be linked. The tests here use it: a new API function then compiles about a quarter of them
again, not nearly all. Without the switch nothing changes. Outside API 1.

## Opt-in vector types

Define `CUDA_EMU_ENABLE_VECTORS` for the whole build, and `cuda_runtime.h` has all 58 vector
types of CUDA 13.5, a `make_` function for each, and a `dim3` that converts from and to `uint3`.
`vector_types.h` and `vector_functions.h` can also be included by their own names, before the
other headers. Sizes, alignments, member places and function results are
[those of a GB10](../tests/vector_types/README.md).

Without the switch nothing changes: `uint2` and `float2` keep an alignment of 4, where CUDA has
8, and a struct that holds one can have another layout than on the device. Do not link files
with and without the switch that share such a struct. As with CUDA, `long4`, `ulong4`,
`longlong4`, `ulonglong4` and `double4` warn that they are deprecated, unless
`__NV_NO_VECTOR_DEPRECATION_DIAG` is defined. The switch gives types and functions alone.
`__ldg` checks the alignment of `uint2`, `float2`, `uint4` and `float4` only. Outside API 1.

## Opt-in texture objects

Define `CUDA_EMU_ENABLE_TEXTURES` for the whole build. `cuda_runtime.h` then has CUDA arrays, texture objects and
[all 23 functions of CUDA 13.5](../tests/texture/README.md) that read them, and turns on the [vector types](#opt-in-vector-types).
Outside API 1.

| Part | There |
|---|---|
| Reads | `tex1Dfetch`; `tex1D`, `tex2D`, `tex3D`, `texCubemap`, `tex1DLayered`, `tex2DLayered`, `texCubemapLayered`, each also with `Lod` and `Grad`; `tex2Dgather`. Also the forms that return through a pointer, and those with `isResident`, which is always true. |
| Arrays | `cudaMallocArray`, `cudaMalloc3DArray`, `cudaMallocMipmappedArray` and their frees, `cudaGetMipmappedArrayLevel`, `cudaArrayGetInfo`, `cudaMemcpy3D`, `cudaCreateChannelDesc`, also `cudaCreateChannelDesc<kind>()` and `cudaCreateChannelDescNV12()`. Texels of 1, 2 or 4 channels: integers of 8, 16 and 32 bits, FP16, FP32; the normalized kinds of 8 and 16 bits; 10, 10, 10 and 2 bits. |
| Objects | `cudaCreateTextureObject` over an array, a mipmapped array, linear or pitched memory; `cudaDestroyTextureObject`; the three calls that give the descriptions back; [resource views](../tests/texture/README.md#resource-views) with the 24 uncompressed formats |
| Modes | Wrap, clamp, mirror and border; point and linear, also between levels; normalized coordinates; element or normalized float; sRGB; level bias and clamps; `seamlessCubemap`, for cubemaps only |

In a `cudaMemcpy3D` with an array on one side, `srcPos.x` or `dstPos.x` of the memory counts texels, as on a GB10. The comment in
`cuda_runtime_api.h` says bytes. Layers of a 1D array in device memory need `cudaMemcpyDeviceToDevice` as `kind` to lie one pitch apart, as a
GB10 has them for every `kind`. See [what was measured](../tests/texture/README.md#copies).

`texCubemapLayeredGrad<short>` reads with `dPdx.y` in place of `dPdy.z`, as a GB10 does with CUDA 13.5: nvcc builds the `tex.grad.acube` instruction of that
type, and of no other type or read, with that register. The emulator does the same. See [texture_texcubemaplayeredgrad_types](../tests/texture_texcubemaplayeredgrad_types/README.md).

Linear and pitched memory and the shapes of reads are as a GB10 has them ([texture_linear_size](../tests/texture_linear_size/README.md), [texture_pitch_size](../tests/texture_pitch_size/README.md),
[texture_read_shapes](../tests/texture_read_shapes/README.md)): linear memory has floor(size / texel) texels, at most 2^30; pitched memory takes a pitch below the width of a row, a height of 0 as one row, and a
width of 0 (or, for texels of one byte, a linear size of 0) reads as far as asked. A read of another number of dimensions reads the resource where a GB10 does (reads of planes and their
layers, cubemaps and their layers, tex1Dfetch of the first layer of layers of a line); where a GB10 gives zeros it still stops (EMU-TEXTURE-READ-SHAPES-ZEROS-01), except linear memory and tex1Dfetch, which give zeros. Not there: a device pointer of linear or pitched memory that is not
512-aligned is not refused yet (a GB10 refuses it; the emulator's own allocations are only 256-aligned, see EMU-RT-DEVICE-ALLOC-512-ALIGN-01), and sparse arrays (`cudaArraySparse`), which a
GB10 has, are refused.

Results are the bits of a GB10, also where that is not what the CUDA guide's formula gives:

- **Weights** have 8 bits. A coordinate that is not normalized is taken as floor(256x - 127.5). A normalized one is first cut to 21 bits,
  or 22 for a side over 8,192.
- **Floats** are blended in groups of four texels, cut four bits below the last bit of the largest. Groups are added in digits of base 16
  and rounded down there, then the result is rounded once with ties away from zero. FP32 subnormals count as zero, FP16 keeps them. Every
  NaN comes out as `7fffffff`, or `7fffe000` from FP16.
- **sRGB** codes become floats of 8 digits, and a filtered result has 11.
- **Normalized integers** are blended as integers and divided once.
- **NaN** coordinates are 0. So are infinite ones with wrap or mirror. Without normalized coordinates, wrap and mirror act as clamp.
- **`normalizedCoords = 0`** is taken for an array with several mipmap levels too, though CUDA says that it must be set there. Coordinates then count in shares of a side all the same,
  also through a view of one level. See [what was measured](../tests/texture_mip_unnormalized/README.md).
- **Sizes** have the limits of a GB10: 131,072 texels for a line, 131,072 x 65,536 for a plane, 131,072 x 65,000 and a pitch of 2,097,120 bytes for pitched
  memory, 16,384 on each side of a volume, or 8,192 x 8,192 x 32,768, and 32,768 with layers, levels, gather or six faces. Layers end at 2,048, those of
  cubemaps at 2,046 faces. More gives `cudaErrorInvalidValue`. See [what was measured](../tests/texture/README.md#long-sides).
- **`tex1D`** reads a plane at height 0. If `addressMode[1]` is border, half of the border color is in every linear read.
- **`tex1Dfetch`** gives 0 out of range. Other functions give 0 on linear memory, and `tex1Dfetch` gives 0 on an array.

- **Cubemaps** divide a direction by its largest part with the GB10's approximate reciprocal. Where three faces meet, the weight of the
  missing texel goes to the other three.
- **Derivatives** give a level by the unit's own arithmetic of ten digits. For volumes and cubemaps they are first added to the coordinate,
  so they lose what that float cannot hold.
- **`maxAnisotropy`** may have any value, and is cut to 16. From 2 on it makes the step between two mipmap levels steeper, unless
  `disableTrilinearOptimization` is set. `tex2DGrad`, `tex2DLayeredGrad` and the derivatives of cubemaps then take up to 16 samples in each
  level, along the longer side of the footprint, and add them all before they round. They need normalized coordinates on cubemaps and through resource views, and texels that are floating point, normalized
  or sRGB, and cubemaps the address mode clamp. From 2 on, a read without a filter also
  has the arithmetic of one, except of a volume or of whole numbers. See [what was measured](../tests/texture/README.md#maxanisotropy).

The kinds of `cudaChannelFormatKind` beyond integers and floats take only the channels that `cudaCreateChannelDesc<kind>()` gives them, as on a
GB10; others are `cudaErrorInvalidChannelDescriptor`. The normalized kinds are read from arrays in normalized-float mode only. 10, 10, 10 and 2 bits
read floats in element mode from any memory, blended in 16 bits, with a border of 16 bits. NV12 and the packed, semi-planar and planar kinds make no
array and no texture. The block-compressed kinds make no texture of memory; an array of them stops with its name, though a GB10 makes and reads it
(EMU-TEXTURE-BLOCK-COMPRESSED-01). `cudaDestroyTextureObject` answers success for any number, and the three calls that give descriptions back answer
for null pointers and objects that are not there as a GB10. A GB10 gives the number of a destroyed object again; the numbers are opaque, and the
emulator counts on. See [what was measured](../tests/texture_kind_unorm/README.md), [the arguments](../tests/texture_object_arguments/README.md)
and [what is given back](../tests/texture_resource_give_back/README.md).

Texture references do not compile: CUDA 12 removed them. These stop with their name: all other derivatives with `maxAnisotropy` over 1,
except those of `tex3DGrad` and `tex1DLayeredGrad`, resource views of compressed blocks or of layers beyond the array, `tex2Dgather` of anything but a 2D array or the first level of a 2D mipmapped one, and a function whose dimensions are not the array's, which CUDA leaves
undefined. Arrays and objects may be made and freed by the host only. The race check does not see texture reads.

## Opt-in FP16 and BF16 classes

Define `CUDA_EMU_ENABLE_HALF_CLASSES` for the whole build, and `half`, `half2`, `__nv_bfloat16` and `__nv_bfloat162`
have all constructors, conversions and assignments that CUDA 13.5 gives them, with
[the answers of a GB10](../tests/half_classes/README.md). `cuda_fp16.h` then has all functions of `half.h` too.

Without the switch both types stay plain structs, and `half{0x3C00}` is the number with that word. With it,
`half{0x3C00}` is the number 15360, as with CUDA: use `__ushort_as_half`. The member `code` stays public, where CUDA has none.
By default nvcc rounds `a * b + c` once, also for these types. The emulator rounds twice, which is nvcc's `-fmad=false`. Outside API 1.

## Packed FP8 capture

[Six raw conversions on one GB10](../tests/fp8_gb10/README.md) match
402,108 packed host results, including the observed NaN bits. The replay
also checks the NaN class of each element. The sample does not establish
a general NaN encoding rule. A separate [GB10 composition capture](../tests/e4m3x2/README.md#gb10-composition)
checks both packed fragments and the output of block-scaled E4M3 MMA
on dense and exceptional tiles, with two deliberately altered paths.

## Opt-in packed E4M3

Include `e4m3x2.h` explicitly. These raw C++ conversions are outside API 1.

- `emu::cvt_rn_satfinite_e4m3x2_f32(uint32_t a, uint32_t b)` takes FP32
  bits in instruction order, a high and b low, and returns a 16-bit pair.
- `emu::cvt_rn_satfinite_e4m3x2_f16x2(uint32_t x)` preserves halfword order.
- `emu::cvt_rn_f16x2_e4m3x2(uint16_t x)` expands to two halfwords.

Narrowing rounds once to nearest, ties to even. Finite overflow and
infinities saturate to signed 448. Signed zeros and subnormals are
supported. Expansion is exact for finite inputs. NaNs stay NaNs, with
host encodings 7f and 7fff. The separate finite-only tensor input helpers
still reject NaNs. See [conversion and warp checks](../tests/e4m3x2/README.md).

No nonsaturating narrowing, alternate rounding, scaling during conversion,
ReLU, exceptions or inline PTX. The block-scaled MMA is unchanged.

## Opt-in packed E5M2

Include `e5m2x2.h` explicitly. These raw C++ conversions are outside API 1.

- `emu::cvt_rn_satfinite_e5m2x2_f32(uint32_t a, uint32_t b)` returns a
  16-bit pair directly. In PTX source order a gives the high byte and b the low byte.
- `emu::cvt_rn_satfinite_e5m2x2_f16x2(uint32_t x)` preserves halfword order.
- `emu::cvt_rn_f16x2_e5m2x2(uint16_t x)` expands to two halfwords in a 32-bit word.

Narrowing rounds once to nearest, ties to even. Both signs of zero survive.
Subnormal results are supported. Finite overflow and infinities clamp to
signed 57344. Expansion is exact for finite inputs and retains infinities.
NaNs remain NaNs. The chosen CPU encodings 7f and 7fff are host conventions,
with no device payload guarantee. See [boundary cases and source basis](../tests/e5m2x2/README.md).

No nonsaturating narrowing, alternate rounding, scaling, ReLU, exceptions,
other source formats or inline PTX. No change to E4M3, MMA or default headers.

## Opt-in UE8M0 scale conversion

Include `ue8m0x2.h` explicitly. These raw C++ functions are outside API 1.
They implement the packed forms used by NVIDIA CUDA 13.0's public FP8 headers.
Choose exactly one of `rz` and `rp`, and either include or omit `satfinite_`.

- `emu::cvt_{rz,rp}_[satfinite_]ue8m0x2_f32(uint32_t a, uint32_t b)`
  returns a 16-bit pair. In instruction order, a produces the high byte and b the low byte.
- `emu::cvt_{rz,rp}_[satfinite_]ue8m0x2_bf16x2(uint32_t x)` preserves halfword order.
- `emu::cvt_rn_bf16x2_ue8m0x2(uint16_t x)` preserves byte order in the 32-bit result.

Discard the sign first. Round the magnitude down (rz) or up (rp) to a power of two.
Codes 00 through fe mean 2^(code − 127). Both zeros and magnitudes below the minimum
give 00. Rounded overflow and either infinity give ff, or fe with finite saturation.
Any NaN gives ff in all four cases. Expansion is exact for finite inputs, including
00 → 0040. For ff we choose the CUDA host quiet NaN 7fff. Device NaN bits are unverified.

No scalar or direct FP32 expansion instruction, nearest narrowing, alternate modifiers,
exceptions, arbitrary rounding enums or device execution. No change to MMA or model math.
See the [source references, witnesses and checks](../tests/ue8m0x2/README.md).

## Opt-in binary64 addition and multiplication

Define `CUDA_EMU_ENABLE_DOUBLE_RN` before including `cuda_builtins.h` for `__dadd_rn` and
`__dmul_rn` outside API 1. Each rounds once to nearest, ties to even, with
gradual underflow, signed zero and infinity. A NaN operand comes out quiet, with its sign and other bits, and of two the second.
Opposite infinities and infinity times zero give fff8000000000000, as on a GB10. See the [limits and checks](../tests/double_rn/README.md).

## Opt-in packed E2M1 conversions

Include `e2m1x2.h` explicitly. Each function takes raw register bits.
The binary16 functions map bits 15:0 to bits 3:0 and bits 31:16 to bits 7:4.

- `emu::cvt_rn_f16x2_e2m1x2(uint8_t)` returns a `uint32_t` containing two exact binary16 values.
- `emu::cvt_rn_satfinite_e2m1x2_f16x2(uint32_t)` returns a `uint8_t`. It rounds to nearest,
  ties to the even E2M1 code, retains the sign of rounded zero and clamps overflow and infinities
  to signed 6. Every NaN becomes positive 6, including a negative signaling NaN.
- `emu::cvt_rn_satfinite_e2m1x2_f32(uint32_t a, uint32_t b)` returns a `uint8_t`.
  It applies those narrowing rules directly to two binary32 bit patterns.
  In PTX source order `a` gives bits 7:4 and `b` gives bits 3:0.
  The pair `0x3e800001, 0xbf3fffff` gives `0x19`. Going through binary16 gives `0x0a`.

Only these non-ReLU forms are modeled, outside API 1. See NVIDIA's
[PTX cvt rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
and the [composition tests](../tests/e2m1x2/README.md).

## Opt-in packed BF16 addition

Include `add_bf16x2.h` for `emu::add_rn_bf16x2(uint32_t a, uint32_t b)`.
This models `add.rn.bf16x2` on raw register bits. It adds corresponding
16-bit halves independently, rounding each exact sum once to BF16 with ties
to even. Subnormal inputs and outputs are preserved. Opposite signed zeros
and exact cancellation give positive zero. Adding two negative zeros gives
negative zero. Overflow gives signed infinity. The emulator chooses 7fff
for a NaN input or a sum of opposite infinities. Device payloads may differ.

This header is outside API 1. No saturation, flush-to-zero variant, exception
flags or other rounding modes are modeled. See the [integer proof and tests](../tests/add_bf16x2/README.md).

## Opt-in binary64 division

Define `CUDA_EMU_ENABLE_DDIV_RN` before including `cuda_builtins.h` for
`double __ddiv_rn(double, double)` outside API 1. This separate switch enables
nearest-even division with gradual underflow, signed zero and infinity.
A NaN operand comes out quiet, with its sign and other bits, and of two the first. Zero over zero and infinity
over infinity give fff8000000000000, as on a GB10. See the [division checks](../tests/ddiv_rn/README.md).

## Packed integer set on GB10

[PTX ISA 9.5 on `set`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#comparison-and-selection-instructions-set)
requires the `sm_107f` family for packed integer `set`. The [assembler
probe](../tests/ptx_pick/unsupported.py) builds all 32 tested spellings
for `sm_107f` with CUDA 13.5.79 and rejects each for `sm_121a`. They
cover the six signed and ten unsigned comparison relations at both
16x2 and 8x4. Inline PTX refuses them by name. Keep them in coverage
counts as unsupported. This restriction does not apply to the measured
[packed integer add, minimum and maximum](PTX_PICK.md).

## Inline warp reductions on GB10

[PTX warp operations](PTX_WARP.md) include integer reductions. For the
[floating-point reduction forms](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-redux-sync),
PTX specifies sm_100a or sm_100f. CUDA 13.5 ptxas rejects all eight
`redux.sync.{min,max}{.abs}{.NaN}.f32` spellings on sm_121a. They are
unsupported, are reported by opcode and remain in the coverage denominator.

## Opt-in 32-bit unsigned atomic add

Define `CUDA_EMU_ATOMIC_ADD_U32` before including `cuda_builtins.h` for
`uint32_t atomicAdd(uint32_t*, uint32_t)`. This name is outside API 1. Leave it off for existing local shims.
A running fiber gets the old word and adds modulo 2³² without yielding. The instruction rejects null or
misaligned words, registered weights and writes into the unused part of the shared region. As with ordinary
global accesses, the caller must supply live, writable storage of sufficient size. Lane order is unspecified.
The host operation models neither device memory ordering nor concurrent blocks.

## Opt-in 32-bit unsigned atomic OR

Define `CUDA_EMU_ATOMIC_OR_U32` before including `cuda_builtins.h` for
`uint32_t atomicOr(uint32_t*, uint32_t)`. This separate opt-in is outside API 1.
A running fiber returns the previous word and stores its bitwise OR with the mask without yielding.
The pointer must refer to an aligned, writable global or launch-shared word. The same access limits
and ordering restrictions as for unsigned add apply. See the [OR tests](../tests/atomic_or/README.md).

## Opt-in 32-bit unsigned atomic AND

Define `CUDA_EMU_ATOMIC_AND_U32` before including `cuda_builtins.h` to enable
`uint32_t atomicAnd(uint32_t*, uint32_t)` outside API 1. A running fiber stores the bitwise AND
of the word and mask, returning the old word. The same access and ordering limits as for
unsigned add apply. See the [AND tests](../tests/atomic_and/README.md).

## Opt-in 32-bit unsigned atomic maximum

Define `CUDA_EMU_ATOMIC_MAX_U32` before including `cuda_builtins.h` for
`uint32_t atomicMax(uint32_t*, uint32_t)` outside API 1. A running fiber returns the old word
and stores the larger unsigned value. The access and ordering limits for unsigned add apply.
See the [maximum tests](../tests/atomic_max/README.md).

## Opt-in atomic XOR, and 64-bit add

Each has a name to define before including `cuda_builtins.h`, and all are outside API 1:

| Define | Function |
|---|---|
| `CUDA_EMU_ATOMIC_XOR_U32` | `uint32_t atomicXor(uint32_t*, uint32_t)` |
| `CUDA_EMU_ATOMIC_XOR_U64` | `unsigned long long atomicXor(unsigned long long*, unsigned long long)` |
| `CUDA_EMU_ATOMIC_ADD_U64` | `unsigned long long atomicAdd(unsigned long long*, unsigned long long)` |

A running fiber gets the old word, and the add is modulo 2⁶⁴. A word of 64 bits must be aligned to 8 bytes. A value of another type does not compile.
The access and ordering limits of the 32-bit add apply, and a call from a callback of the scheduler stops too. See the [tests](../tests/atomics_fence/README.md).

## Opt-in atomic functions

Define `CUDA_EMU_ATOMICS` before including `cuda_builtins.h` for all of these, outside API 1. Each has a form ending in `_block` and one ending in `_system`, except the `atomicCAS` of 16 bits. The switches above then add nothing.

| Function | Types |
|---|---|
| `atomicAdd` | `int`, `unsigned`, `unsigned long long`, `float`, `double` |
| `atomicSub` | `int`, `unsigned` |
| `atomicExch` | `int`, `unsigned`, `unsigned long long`, `float` |
| `atomicMin`, `atomicMax`, `atomicAnd`, `atomicOr`, `atomicXor` | `int`, `unsigned`, `long long`, `unsigned long long` |
| `atomicInc`, `atomicDec` | `unsigned` |
| `atomicCAS` | `int`, `unsigned`, `unsigned long long`, `unsigned short` |
| `atomicAdd` | `float2`, `float4`. With `half.h` or `cuda_bf16.h` also `half`, `half2`, `__nv_bfloat16` and `__nv_bfloat162`, without the two endings |
| `atomicExch`, `atomicCAS` | any type of 16 bytes that is aligned to 16 and copied bit by bit, such as `uint4` |
| `__u128AtomicExch`, `__u128AtomicCAS` | what the line above calls, on `void*`. Of 128 bits there is nothing with `__NV_DISABLE_128_ATOMICS` |

- **Arguments** convert as in CUDA, so `atomicAdd(&word, 1)` compiles for a word of any of the types.
- **Values:** they are held to the answers of a GB10, in global and in shared memory. **The two add differently:** in global memory `atomicAdd` on `float` takes subnormal numbers as zeros and gives none, and on `double` it keeps a NaN as it is, the added one before the one
  that was there. In shared memory subnormal numbers count, and the NaN that was there comes first and is made quiet.
- **Access:** a null or misaligned word, registered weights and the unused part of the shared region stop the launch, and so does a call outside a running lane.
- **Scope:** under the [race check](#fences-in-the-race-check), a function ending in `_block` holds between the lanes of one block alone. If another block has an atomic or `volatile` access to the word, and nothing orders the two, that is a race.
  An `atomicCAS` that finds another value reads the word and writes nothing.

- **Vectors:** each element is added by itself, and the race check sees them as that many accesses. So `float4` in one block and `float` on one of its elements in another are no race. `float2` and `float4` work in global memory alone, and in shared memory they stop:
  nvcc warns there that a device cannot do it. They add as `float` does in global memory. FP16 and BF16 add as `__hadd`, with subnormal numbers, in both memories.
- **The shared memory of another block** of the cluster has the rules of the own one. A GB10 gave the same answers there for 120 functions on 16,384 inputs each. **Not so `half2` and `__nv_bfloat162`:** there a GB10 adds the two words as 32-bit integers, without a warning. Neither CUDA's guide nor that of
  PTX says so. The emulator stops at such a call. One `half` or `__nv_bfloat16` is added as it should be.

See the [tests](../tests/atomics/README.md) [those of the wider and narrower types](../tests/atomics_wide/README.md) and [of 128 bits](../tests/atomics_128/README.md).

### `__nv_atomic` functions

CUDA's newer atomics have an order and a scope as arguments, and nvcc knows them without a header. CUB takes them where it finds `__CUDACC_DEVICE_ATOMIC_BUILTINS__`, though its own headers do not compile here yet for other reasons. `CUDA_EMU_ATOMICS` adds that macro and all of these, and so does `nvcc.h`:

| Function | Types |
|---|---|
| `__nv_atomic_load`, `_store`, `_exchange`, `_compare_exchange` | any type of 1, 2, 4, 8 or 16 bytes that is copied bit by bit |
| the same four with `_n` | whole numbers of 8 to 128 bits, and `bool` |
| `__nv_atomic_fetch_add`, `_sub`, `_min`, `_max` | whole numbers of 8 to 128 bits, `float`, `double` |
| `__nv_atomic_fetch_and`, `_or`, `_xor` | whole numbers of 8 to 128 bits, and enums |
| the same seven without `fetch_`, such as `__nv_atomic_add` | the same, without a result |
| `__nv_atomic_thread_fence` | |

- **Values:** they are held to a GB10. `add` on `float` and `double` is that of `atomicAdd`, with its two ways to add. Of `sub`, `min` and `max` on them nvcc makes a loop with the instructions of the lane, which keep subnormal numbers in both memories.
- **Scopes** hold under the race check: `__NV_THREAD_SCOPE_THREAD` and `_BLOCK` between the lanes of a block, `_CLUSTER` between the blocks of one cluster, `_DEVICE` and `_SYSTEM` between all. Another block's atomic on the word, with nothing that orders the two, is then a race.
- **Orders** are those of [release and acquire](#release-and-acquire-in-the-race-check). `__NV_ATOMIC_CONSUME` is an acquire, and `__NV_ATOMIC_SEQ_CST` a fence in front of an access that acquires, or releases if it is a store. A `compare_exchange` has its two orders together, also where it fails. nvcc 13.5 does all of that.
- **`expected`** is written each time, also where the exchange succeeds, as by nvcc 13.5. So another lane that reads it at that time is a race.
- **What stops:** the calls that stop for the functions above, one in local memory, and an order that the function does not have. nvcc refuses such an order, and one that is no literal, when it compiles. Here a variable is taken.
- **Less than nvcc:** `add`, `sub`, `min`, `max` and the logic on a `bool` or a pointer do not compile here. nvcc takes them, though its guide has no word on it.
- **A loop** that waits for a word by `__nv_atomic_load` does not let other lanes go on, as with a `volatile` load.

See the [tests](../tests/nv_atomics/README.md).

## Loads and stores with a cache hint

Define `CUDA_EMU_ENABLE_CACHE_HINTS` before `cuda_builtins.h` for `__ldca`, `__ldcg`, `__ldcs`, `__ldcv`, `__ldlu`, `__stcg`, `__stcs`, `__stwb` and `__stwt`, outside API 1. They take CUDA's integers, `float`, `double`, FP16, BF16, and vectors of two or four of them up to
16 bytes. For all of the vectors define `CUDA_EMU_ENABLE_VECTORS` too. There is no cache here, so a hint changes nothing. An address outside global memory or not aligned to the size stops, and so does a store to the registered weights. In the race check they are plain accesses.
As in CUDA there is one function for each type and no template, so a class that turns into a pointer, `{p}` and a pointer to a derived type convert, and `__ldcg<int>(p)` does not compile. A pointer to `volatile` memory is refused, by a store also one to `const`, and a template that asks (`decltype`, `std::void_t`) gets that answer. `__ldg` refuses `volatile` memory in the same way, but stays a template.
On a GB10 all nine and `__ldg` gave the bytes of a plain copy for each of CUDA's 34 types, also of NaNs ([test](../tests/cache_hints/kernel.h)). `__ldg` takes the same types. A vector store leaves the bytes on both sides of it alone, also as on a GB10 ([test](../tests/cache_hints/guards/kernel.cu)).

## From an address back to a pointer

With `CUDA_EMU_ENABLE_ADDRESS_SPACES` or `nvcc.h`, the number that `__cvta_generic_to_shared`, `_local` or `_global` gives leads back to the pointer.

- **Distances are those of a device,** and so is the way back, in 32 bits too for shared and local memory. The number itself is the address on the host: not small, and not the same in all blocks. Do not compare it between blocks,
  or ask for the numbers of a device.
- **`emu::device_shared_addresses(true)`** before a launch gives the numbers of a GB10 for shared memory: rank * 2^24 + 1024 + the place, the same in every block. Inline PTX, bulk copies and multicasts take them. A number that is the host's address then stops.
  If the kernel has `__shared__` variables of its own, say how many bytes they take up to the launch memory, `emu::device_shared_addresses(true, 80)`, as only the device's compiler knows it. To take the number of such a variable, the kernel
  also has to name each in the order of the source, `emu::shared_variable(v, sizeof(v), __alignof__(v))`; one that it did not name stops. See the [test](../tests/shared_base/README.md).
- **In a cluster** the number of a place in another block leads back to that block, as on a GB10.
- **Stops:** a number of another block outside the cluster, of another lane's local memory, or of another memory. On a device such a number would mean another place without a word.
- **`__isShared` is also 1 for a `__shared__` array with a size of its own.** To the emulator any `thread_local` of the program is one.
- **A pointer that another lane handed over** is in the same memory for all lanes, as on a GB10: its variables are local, and its `__grid_constant__` parameters are grid constants ([test](../tests/address_lanes/README.md)). To use such a local variable as global memory, or to ask for its number, stops.
  Only the lanes of blocks that run on the same host thread are known: the local variable of a block on another one is still global.

### Constant memory and `__grid_constant__` parameters

To g++ both words mean nothing. [tools/constant_memory.py](../tools/constant_memory.py) tells the emulator which variables and parameters have them, with the source as it is:

```sh
g++ $flags -include nvcc.h -DCUDA_EMU_MARK_CONSTANTS -E -P launches.cpp -o launches.ii
python3 -IB tools/constant_memory.py launches.ii -o marked.ii
g++ $flags -c marked.ii
```

- **As on a GB10:** an address in a `__constant__` variable is in constant memory and in no other. One in a `__grid_constant__` parameter is a grid constant and global, and not local. `__cvta_generic_to_constant` counts from the first variable of the file, in nvcc's order, and
  `__cvta_generic_to_grid_constant` from the first parameter of the kernel.
- **Not as there:** nvcc leaves out a variable that no kernel uses, which changes the numbers behind it. Here it counts. Of several files one comes behind the other, and on a device each has a memory of its own.
- **Without the tool** no address is in either memory, and the four conversions stop.
- **Stops:** a number or an address that is in no marked variable or parameter. A mark in a class, in a function or on a template variable is refused, with its line.

See the [tests](../tests/constant_address/README.md).

### Old names of the block votes

`CUDA_EMU_ENABLE_SYNCTHREADS_NAMES`, beside the three switches of the [block votes](../tests/block_votes/README.md), gives them their old names `syncthreads_count`, `syncthreads_and` and `syncthreads_or`, which take a `bool`. See the [tests](../tests/address_back/README.md).

## Waiting in libcu++

A lane that waits in `cuda::atomic::wait`, `cuda::latch`, `cuda::counting_semaphore` or `cuda::barrier` lets the others run, also in `cuda::std`. There is no switch: it is enough that `emu/include` is in front of the toolkit's `include/cccl`.

- **Tried** at block scope against a GB10, in 15 orders of the warps, where the last thread of a block releases all others ([test](../tests/libcu_wait/README.md)).
- **When nobody comes,** the launch stops with "what they wait for never comes". With [blocks side by side](#blocks-side-by-side) it is their limit of turns that stops it.
- **A wait for another block** needs blocks side by side.
- **Times are not a device's.** A wait with a time limit, `try_acquire_for`, looks at the clock of the host.
- **With the race check** a publisher that releases before it writes is [reported](#release-and-acquire-in-the-race-check). Without it nobody notices, as a lane runs on until it waits.

## Asynchronous copies and barriers in shared memory

`#include <cuda_pipeline.h>` and `<cuda_awbarrier.h>` work without a change to the kernel, outside API 1. They have the toolkit's names, types and answers: `__pipeline_memcpy_async`, `__pipeline_commit`, `__pipeline_wait_prior`, `__pipeline_arrive_on`, the
eleven functions `__mbarrier_…`, and in `nvcuda::experimental` the classes `pipeline` and `awbarrier` with `segment` and `memcpy_async`. Only `pipeline::arrive_on` for a barrier of libcu++ is absent. The buffers and barriers must be in the
[shared memory of the launch](#what-they-do).

| Define before `cuda_builtins.h` | Names |
|---|---|
| `CUDA_EMU_ENABLE_MEMCPY_ASYNC` | `__nv_memcpy_async_shared_global_4`, `_8` and `_16`, and `__nv_associate_access_property`, which changes nothing here |
| `CUDA_EMU_ENABLE_ADDRESS_SPACES` | `__isShared`, `__isLocal`, `__isGlobal`, `__isConstant`, `__isGridConstant`, `__cvta_generic_to_global`, `__cvta_generic_to_local`, `__cvta_generic_to_constant`, `__cvta_generic_to_grid_constant`, and [back to a pointer](#from-an-address-back-to-a-pointer) `__cvta_shared_to_generic`, `__cvta_local_to_generic`, `__cvta_global_to_generic`, `__cvta_constant_to_generic`, `__cvta_grid_constant_to_generic`. Those of constant memory and of parameters need [a step of their own](#constant-memory-and-__grid_constant__-parameters) |
| `CUDA_EMU_ENABLE_CLOCK` | `clock64()`, `clock()` and `__nanosleep`. **This is the time of no device.** It goes up at each look at it and over a sleep. `clock` is a macro, so `std::clock()` does not compile behind it |

- **Copies in groups:** a wait for all but the last 0 to 8 groups brings exactly the older ones. A group without a copy counts, and a copy that was issued behind the last commit is in none yet. The others stay at the pattern 0xA5 until their own wait. On a device they can come before,
  and [on a GB10](../tests/async_groups/depths/README.md) most have. So a wait that leaves one group too many is seen here each time, and there now and then.
- **Copies that a barrier tracks** come when a lane waits at that barrier, one after the other in a drawn order, and never before. So a kernel that reads too early finds the pattern 0xA5 and not, by luck, the right bytes.
- **Waits:** a lane that waits lets the others go on, also those of its warp, and looks again. When all that is left to a block is to wait, and nothing changes any more, the launch stops: `what they wait for never comes`. A loop that looks at a word without
  `__nanosleep` or a wait does not end.
- **What PTX leaves undefined stops:** an arrival before a wait has seen the end of the phase before it, a barrier set up twice without `__mbarrier_inval`, more arrivals than expected, or a plain store over a barrier. A state holds only the parity of its phase, so
  a wait with a state of an older phase than the last one is not found.
- **Under the race check** all that a lane did before it arrives is before what another one does after a wait has seen that phase end. Of a lane that has only its copies arrive, the copies are, and nothing else.

Two things in CUDA 13.5's header are not what one would expect. A GB10 confirmed them, and the emulator does the same:

- **`pipe.wait(batch)` does not wait for that batch.** It lets as many groups go on as were committed from that batch on. `pipe.wait(batch + 1)` waits for it. The race check finds a read that relied on it.
- **`memcpy_async(dst, src, pipe)` copies only the start of a large object:** 16 of 48 bytes, or 4 of 12 if the type is aligned to 4. Each unit goes from the start of the source to the start of the destination.

See the [tests](../tests/async_pipeline/README.md).

## Opt-in memory fences

Define `CUDA_EMU_THREADFENCE` before including `cuda_builtins.h` for `__threadfence_block()`, `__threadfence()` and `__threadfence_system()`, outside API 1.
A fence changes no value here. One lane runs at a time and a store is seen at once, as if each access had a fence, so without the race check **a fence that is missing or in the wrong place is not found**.
It is not a barrier: no lane waits. Another block can go on there if there are [blocks side by side](#blocks-side-by-side). A fence outside a running fiber stops.

The [race check](#fences-in-the-race-check) follows what a fence orders, and there a missing one is found.

## Opt-in binary64 subtraction

Define `CUDA_EMU_ENABLE_DSUB_RN` before including `cuda_builtins.h` for `__dsub_rn` outside API 1.
The difference rounds once to nearest, ties to even. A NaN operand comes out quiet, with its
sign and other bits, and of two the second. Two equal infinities give fff8000000000000, as on a GB10. See the [subtraction checks](../tests/dsub_rn/README.md).

## Alignment

`cuda_runtime.h` has `__align__(n)`, with the text that CUDA has for GNU C++. A caller that defines the same text itself gets no warning. Outside API 1.
See the [test](../tests/align/check.cpp).

## Integer functions

Include [integer.h](../emu/integer.h) for CUDA's integer functions that have one exact answer for every input. They are outside API 1,
and a file that does not include the header keeps its own definitions.

| Group | Names |
|---|---|
| Bits | `__ffs`, `__ffsll`, `__popcll`, `__clzll`, `__brev`, `__brevll`, `__fns`, `__nv_bswap16`, `__nv_bswap32`, `__nv_bswap64` |
| Products | `__mulhi`, `__umulhi`, `__mul64hi`, `__umul64hi`, `__mul24`, `__umul24` |
| Sums | `__sad`, `__usad`, `__hadd`, `__rhadd`, `__uhadd`, `__urhadd`, and `__dp4a`, `__dp2a_lo`, `__dp2a_hi` with packed `int` or `unsigned`. The [vector overloads](../tests/vector_dot/README.md) are available with the opt-in CUDA vector types |
| Shifts | `__funnelshift_l`, `__funnelshift_lc`, `__funnelshift_r`, `__funnelshift_rc` |
| Two parts of 16 bits, four of 8 | `__vadd2` and `__vadd4`, and all others of that form: absolute values, sums, differences, averages, minimum, maximum, `__vcmp…`, `__vset…`, `__vsad…` |
| Two or three operands | `__vimax3_…`, `__vimin3_…`, `__viaddmax_…`, `__viaddmin_…`, `__vibmax_…`, `__vibmin_…`, and the `_relu` forms |

`__fns` stops for a base above 31, which CUDA does not define.
The answers are those of a GB10 for the inputs of the [tests](../tests/integer/README.md).

## Fast FP32 functions

Include [fast_math.h](../emu/fast_math.h) for `__sinf`, `__cosf`, `__tanf`, `__sincosf`, `__expf`, `__exp10f`, `__logf`, `__log2f`, `__log10f`, `__powf` and
`__tanhf` with CUDA's declarations. They are outside API 1. The answers have the bits of a GB10: for every FP32 input of the functions of one number, and
for the 2^32 pairs of `__powf` in the [tests](../tests/fast_math/README.md). They do not depend on the C library.

By default subnormals stay, as nvcc compiles them. Define `CUDA_EMU_FTZ` before the include for the answers under `nvcc -ftz=true`. It changes these
functions alone, not `+` or `__fmul_rn`. A NaN comes out as 0x7fffffff, whatever its payload was.

[approx_unit.h](../emu/approx_unit.h) has the unit behind them on words. It is internal, and of one GB10: another GPU may give other bits.

## Functions of `<math.h>` for FP32

Include [device_math.h](../emu/device_math.h) as the last header for the ones that nvcc gives device code. They are outside API 1. Without the
header these names are the host's C library, which gives other last bits than a GB10.

| Group | Names |
|---|---|
| Trigonometry | `sinf`, `cosf`, `tanf`, `sinpif`, `cospif`, `asinf`, `acosf`, `atanf` |
| Exponentials and logarithms | `expf`, `exp2f`, `exp10f`, `expm1f`, `logf`, `log2f`, `log10f`, `log1pf`, `logbf` |
| Hyperbolic | `sinhf`, `coshf`, `tanhf`, `asinhf`, `acoshf`, `atanhf` |
| Roots | `sqrtf`, `rsqrtf`, `cbrtf`, `rcbrtf` |
| Statistics and gamma | `erff`, `erfcf`, `erfcxf`, `erfinvf`, `erfcinvf`, `normcdff`, `normcdfinvf`, `lgammaf`, `tgammaf` |
| Whole numbers | `floorf`, `ceilf`, `truncf`, `rintf`, `nearbyintf`, `roundf`; to `long` and `long long`: `lroundf`, `llroundf`, `lrintf`, `llrintf` |
| Bessel | `j0f`, `j1f`, `jnf`, `y0f`, `y1f`, `ynf`, `cyl_bessel_i0f`, `cyl_bessel_i1f` |
| Two or more operands | `powf`, `powif`, `normf`, `rnormf`, `atan2f`, `fmodf`, `remainderf`, `remquof`, `hypotf`, `rhypotf`, `norm3df`, `rnorm3df`, `norm4df`, `rnorm4df`, `fmaf`, `fdimf`, `fmaxf`, `fminf` |
| Least and greatest | `min` and `max` for CUDA's 16 pairs of types each, `umin`, `umax`, `llmin`, `llmax`, `ullmin`, `ullmax`: [tests](../tests/min_max/README.md) |
| Two results | `sincosf`, `sincospif`, `frexpf`, `modff` |
| Parts of a number | `fabsf`, `abs(float)`, `ilogbf`, `ldexpf`, `scalbnf`, `scalblnf`, `copysignf`, `nextafterf` |

`sin(float)`, `std::sin(float)` and the other overloads are the same functions. For a `double` or a whole number they go to the C library as before, but for `logb(double)`
and `ilogb(double)`, which give a GB10's answers for 0, infinities and NaNs too: [tests](../tests/logb_double/README.md). Where the C library has
none, as for `sinpi(double)`, the call does not compile. The names are macros from the include on, but for `min`, `max` and the six beside them, `normf`, `rnormf`, `j0`, `j1`, `jn`, `y0`, `y1`, `yn`,
`cyl_bessel_i0` and `cyl_bessel_i1`, which are functions and overloads for `float`. The last two do not compile for a `double`.
`__signbit`, `__isnan`, `__isinf`, `__finite` and the same with an f give 1 or 0 as on a GB10, where glibc's give other numbers: [tests](../tests/sign_class/README.md).

`remainder`, `fmod` and `remquo` of a `double` are exact and give a GB10's quotient bits and NaNs, without the C library: [tests](../tests/remainder_double/README.md).

A function of one operand has a GB10's bits for all 2^32 inputs. The others have them for 2^32 sets of operands, chosen near each other, near 1, at the edges of the
format and at random. Both hold with subnormals kept and, with `CUDA_EMU_FTZ`, as under `nvcc -ftz=true`. See the [tests](../tests/fast_math/README.md).
`nextafter`, `copysign`, `fdim`, `fmax` and `fmin` of a `double` have the steps of CUDA's own, NaNs included, not the C library's: [tests](../tests/pairs_double/README.md).
The answers are those of CUDA 13.5, the emulator's `CUDART_VERSION`. CUDA 13.0 has the same but for `expm1f` and `erff`, which it computes in another way,
and for `j0f`, `y0f`, `jnf`, `ynf`, `cyl_bessel_i0f`, `cyl_bessel_i1f` and the `long double` forms of `__signbitl` and its like. A build that defines `CUDA_EMU_MATH_TOOLKIT=13000` gets 13.0's under these names. Both are there as `emu::device_math::Device<false>::j0<13000>(x)`, `j0<13050>(x)`, `expm1<13050>(x)` and so on, `true` for `-ftz=true`.
`-use_fast_math`, `-prec-sqrt=false` and `-prec-div=false` make other sequences, which are not here.
`modf` and `frexp` of a `double` have the steps of CUDA's own, not the C library's: [tests](../tests/parts_double/README.md).
`abs(float)` and `std::abs(float)` are `fabsf`. For whole numbers, a `double`, `std::complex` and a program's own classes `abs` stays what it was, and it is no macro, so members of that name stay too. For
this `include/bits/std_abs.h` stands in front of libstdc++'s header. A namespace with a `using std::abs;` from before `device_math.h` keeps the host's there, until it has that line again. A plain `/`, `+`, `*` or the sign in `-x` is not changed by the header, and `-fabsf(x)` or `-abs(x)` of a NaN is 7FFFFFFF on a GB10 and FFFFFFFF here.
`jnf`, `ynf`, `powif`, `normf` and `rnormf` were compared for 2^23 and 2^24 cases, orders up to 2,000 and vectors of up to 70 components, and the others that give or take a whole number for
all 2^32 inputs: [tests](../tests/device_math/README.md). `jnf(n, 0)` for n of 2 or more is 0, as in CUDA 13.5; 13.0 gives NaN. nvcc declares no `powif` with libstdc++, so a program does.
A result past 64 bits is undefined for CUDA. `lroundf` and its like give there what a GB10 does: the nearest end of the range, and -2^63 for a NaN.
`trunc`, `floor`, `ceil`, `rint`, `nearbyint`, `round`, `lrint`, `llrint`, `lround` and `llround` of a `double` do so too, without the C library: [tests](../tests/whole_double/README.md).
The host has to round to nearest.
`ldexp`, `scalbn` and `scalbln` of a `double` have the sequence of CUDA's own, not the C library's: [tests](../tests/scalbn_double/README.md).

## Opt-in vector constructors

Define `CUDA_EMU_MAKE_UINT4` or `CUDA_EMU_MAKE_FLOAT4` before the first emulator
include to enable `make_uint4(x, y, z, w)` or `make_float4(x, y, z, w)` in
`cuda_emu.h`. The four 32-bit words go into the corresponding fields unchanged,
also those of a NaN. The result has size and alignment 16.
Leave a switch off for translation units with their own constructor. The switches
are independent of each other and of the indexed shuffle switch, and outside API 1.

## Unchanged source

`-include nvcc.h` gives a `.cu` file what nvcc gives it before its first line, so it needs no switch and no header of the emulator. Outside API 1.

```sh
g++ -std=c++17 -ffp-contract=off -include nvcc.h ...
```

- **Names:** all device functions of the emulator that CUDA declares without a header, with CUDA's exact types. `cuda_fp16.h` and `cuda_bf16.h` then have all their functions here too, and `cuda_fp8.h` includes them as CUDA's does.
- **Shuffles:** `__shfl_sync`, `__shfl_xor_sync`, `__shfl_up_sync` and `__shfl_down_sync` are functions for every type that CUDA lists, also of 16 and 64 bits, with the width 32 as a default. The limits on masks, widths and offsets stay.
- **Vector types:** all of them, as with [`CUDA_EMU_ENABLE_VECTORS`](#opt-in-vector-types), so `uint2` and `float2` have CUDA's alignment of 8. A file without `nvcc.h` that shares them needs that switch.
- **Macros:** `__CUDACC__`, `__NVCC__` and `__CUDACC_VER_MAJOR__` and `_MINOR__` for 13.5.
- **Order:** it must come before every other header of the emulator, and says so if not.

**What still needs a change of the source:**

- Launches with `<<<...>>>`, and inline PTX. Those of CUB and Thrust [need no change](CCCL.md).
- `half(1.5f)`: write `__float2half(1.5f)`.
- A member named `threadIdx`, as this is a macro. `gridDim`, `blockDim` and `blockIdx` are none here, so `config.gridDim = 4` compiles.

**Shared memory of the launch:** a kernel names it as `extern __shared__ float s[];`, and nothing defines `s`. [tools/shared_memory.py](../tools/shared_memory.py) reads the object files and prints a flag of the linker for each such name. The names are then the shared memory of the launch, and no `emu::shared_region()` is needed:

```sh
g++ launches.o $(python3 tools/shared_memory.py launches.o) -lcuda_emulator_sim -pthread
```

- `emu::blocks_together(n)` then needs no `ready()`, and the race check sees this memory as any other.
- A program with these flags has one shared memory: `emu::shared_region()` stops there.
- **Refused:** a function that uses two of these names. For CUDA they are one address, and g++ keeps old values because it takes them for two arrays. At `-O0` it does not, and there the tool lets it pass.

See the [tests](../tests/extern_shared/README.md).

**One thing compiles and differs:** nvcc fuses a product and a sum such as `x * y + z` into one rounding, unless `-fmad=false`. Here each operator rounds. Write `fmaf`, `fma` or `__hfma` where the bits matter.

See the [tests](../tests/nvcc_names/README.md).

## Opt-in `__noinline__`

Define `CUDA_EMU_NOINLINE` before including `cuda_builtins.h` to enable the qualifier `__noinline__`, outside API 1.
It is a macro, and headers of the C++ library write `__attribute__((__noinline__))`. One that is read after the macro, such as `<string>`, does not compile.
**Include the headers of the C++ library first**, or use [nvcc.h](#unchanged-source). See the [tests](../tests/kernel_names/README.md).

## Opt-in bit casts, saturation and trap

Define the desired switches before including `cuda_builtins.h`. They are independent and outside API 1. Leave a switch off if the
caller has its own definition.

| Switch | Name | What it does |
|---|---|---|
| `CUDA_EMU_INT_AS_FLOAT` | `float __int_as_float(int)` | Returns the 32 bits unchanged, also those of a NaN, a subnormal or a negative zero. |
| `CUDA_EMU_LONGLONG_AS_DOUBLE` | `double __longlong_as_double(long long)` | Copies all 64 bits, including the sign and NaN payload. [CPU checks](../tests/longlong_as_double/verify.py) |
| `CUDA_EMU_FLOAT_BITS` | `__float_as_int`, `__double_as_longlong`, `__double2hiint`, `__double2loint`, `__hiloint2double` | Preserve all bits, including signaling NaNs. The first argument to the join is the high word. |
| `CUDA_EMU_SATURATEF` | `__saturatef` | Clamp FP32 to [0, 1]. Both zeros, negative values and all NaNs give positive zero. Positive subnormals stay. [CPU and device probes](../tests/float_bits/README.md) |
| `CUDA_EMU_TRAP` | `void __trap()` | Stops the process and names the thread. A device ends the kernel and reports an error to the host later. |
| `CUDA_EMU_DEBUG_NAMES` | `void __brkpt()`, `void __prof_trigger(int)` | Without a debugger `__brkpt` does what `__trap` does. The events 0 to 15 have no effect, and any other stops the process: a device ends the kernel there. With the switch `__pm0` to `__pm3` do not compile, since their values are those of hardware counters. They count as absent. [Checks](../tests/debug_names/README.md) |

A kernel that ends the branch for an unsupported device in `__trap` compiles and links here, and stops when it runs. See the
[tests](../tests/cast_and_trap/README.md).

## Opt-in indexed shuffle

Define `CUDA_EMU_SHFL_SYNC` before the first include of any emulator header to enable `__shfl_sync` in
`cuda_emu.h`. Leave it undefined if the caller provides its own implementation. This opt-in name is outside API 1.

Each lane selects its own source lane, modulo the width, in its own part of the warp.

## Shuffles of a part of a warp

`__shfl_sync`, `__shfl_up_sync`, `__shfl_down_sync` and `__shfl_xor_sync` take any mask that has the caller, and a width of 1, 2, 4, 8, 16 or 32. They take values of 32 bits, and integers of 64 bits and `double`, which go as two words.
All of it is as on [a GB10](../tests/partial_shuffles/README.md):

- **Each lane has its own operand,** of which the low five bits count. The lanes of one up, down or xor shuffle can have different ones.
- **A lane that would read past its part** keeps its own value. An xor that leaves its part downwards does read the lower part.
- **A lane that has ended** is left out of the mask.
- **Stops:** reading a lane that is not in the mask or has ended, whose value CUDA does not define; a mask without the caller; another width; and lanes that wait for each other.

A shuffle orders no memory.

## Opt-in named barriers

Define `CUDA_EMU_ENABLE_NAMED_BARRIERS` before the first include of `cuda_builtins.h` for `__barrier_sync(id)` and `__barrier_sync_count(id, count)`, outside API 1. A block has 16 barriers, told apart by their number and not by the place in the source.

- **Without a count** a barrier waits for all warps that have not ended. **With one** it waits for as many warps as have that many threads, and the others go on.
- **Barrier 0 is `__syncthreads()`:** warps at the one meet warps at the other.
- **Stops:** a number above 15; a count that is 0, no multiple of 32 or more than the block has; lanes of a warp at different barriers or with different counts; warps that give different counts at one barrier, or only some of them one, which ends the kernel on a GB10; and warps whose barrier nobody can complete.
- **The race check** orders those who met, and nobody else.

The answers of nine kernels are [those of a GB10](../tests/named_barriers/README.md). Where all are at a `__syncthreads()`, its own rules hold as before: one place in the source, and no thread that has ended.

## Opt-in named barriers

Define `CUDA_EMU_ENABLE_NAMED_BARRIERS` before the first include of `cuda_builtins.h` for `__barrier_sync(id)` and `__barrier_sync_count(id, count)`, outside API 1. A block has 16 barriers, told apart by their number and not by the place in the source.

- **Without a count** a barrier waits for all warps that have not ended. **With one** it waits for as many warps as have that many threads, and the others go on.
- **Barrier 0 is `__syncthreads()`:** warps at the one meet warps at the other.
- **Stops:** a number above 15; a count that is 0, no multiple of 32 or more than the block has; lanes of a warp at different barriers or with different counts; warps that give different counts at one barrier, or only some of them one, which ends the kernel on a GB10; and warps whose barrier nobody can complete.
- **The race check** orders those who met, and nobody else.

The answers of nine kernels are [those of a GB10](../tests/named_barriers/README.md). Where all are at a `__syncthreads()`, its own rules hold as before: one place in the source, and no thread that has ended.

## Opt-in warp votes

Define `CUDA_EMU_ENABLE_ANY_SYNC` for `__any_sync`, `CUDA_EMU_ENABLE_ALL_SYNC` for `__all_sync` or `CUDA_EMU_ENABLE_UNI_SYNC` for `__uni_sync` before the first include of
`cuda_builtins.h`. The switches are independent of each other, and the names are outside API 1.

Each gives the lanes of the mask 1 or 0: whether any of them, all of them, or all or none of them have a nonzero predicate. **Any mask that has the caller** is taken, here and by `__ballot_sync`,
so the groups of a warp can each vote. All lanes of the mask must make the same call with the same mask, and those that have ended are left out, as on [a GB10](../tests/partial_votes/README.md). Lanes that wait for each other stop.
A call on the host or in a callback of the scheduler stops before it looks at the mask. Lanes at different votes stop, also where the answers agree. Two calls of the
same vote at different places in the source are not told apart, as with the ballot. A vote orders no memory: see
[the race check](#opt-in-race-check-for-shared-memory) and the [tests](../tests/warp_votes/README.md).

The predicate is an `int`, as in CUDA, so 0.5f and `1LL << 32` are converted to 0 and vote no. `__ballot_sync` of API 1 is older and takes a
`bool`: there both vote yes, and CUDA, which takes an `int` there too, gives no bit. Write `p != 0` for a predicate that is no `int`.

Or define `CUDA_EMU_ENABLE_BALLOT_INT` before the first include of `cuda_builtins.h`, best for the whole program: then the ballot takes an
`int` as in CUDA, outside API 1. Without it nothing changes. See its [limits and tests](../tests/ballot_int/README.md).

A warp can meet at the same vote, shuffle, `emu::ldmatrix_x4`, `emu::ldmatrix_x2`, `emu::mma_fp16`, `emu::mma_gb10::bf16`, `emu::mma_gb10::e4m3`, `p1::mma_mxf4_fragments`, `emu::mma_mxf4_grouped` or product of `mma_int.h`, `mma_s8.h` and `mma_exact.h` of a
program and of its shared library, also one with hidden names. An `emu::mma_k16` with an E and M of your own still stops there.
See [how to build one](../tests/ballot_library/README.md).

## Opt-in warp reductions

Define `CUDA_EMU_ENABLE_REDUCE_SYNC` before the first include of `cuda_builtins.h` for the nine declarations of `sm_80_rt.h`, outside API 1. Each lane of the mask gets the result over all lanes of the mask.

| Function | Types |
|---|---|
| `__reduce_add_sync`, `__reduce_min_sync`, `__reduce_max_sync` | `unsigned`, `int` |
| `__reduce_and_sync`, `__reduce_or_sync`, `__reduce_xor_sync` | `unsigned` |

- **Any mask that has the caller** is taken. The groups of a warp can each have their own operation and number of calls, and the other lanes can be anywhere. A sum is modulo 2³², also for `int`.
- **Memory:** a reduction orders none, as with the other exchanges.
- **Stops:** a mask without the caller, a call outside a running lane, and lanes of a mask that are at another instruction, have another mask, or are at another type of the same operation. CUDA leaves the last three undefined.
- **A lane of the mask that has ended** is left out, also when it ends while the others wait for it. At `__syncwarp` such a lane still stops the launch. Two calls of one operation at different places in the source are not told apart.

See the [tests](../tests/warp_reductions/README.md).

## Opt-in warp matches

Define `CUDA_EMU_ENABLE_MATCH_SYNC` before the first include of `cuda_builtins.h` for the 16 declarations of `sm_70_rt.h`, outside API 1, on `unsigned`, `int`, `unsigned long`, `long`, `unsigned long long`, `long long`, `float` and `double`.

| Function | Result |
|---|---|
| `__match_any_sync(mask, value)` | the lanes of the mask that have this lane's value |
| `__match_all_sync(mask, value, pred)` | the mask, and 1 in `*pred`, if all lanes of the mask have the same value. If not, 0 in both |

Values are compared by their bits, as in CUDA's header: `0.0f` and `-0.0f` differ, and a NaN is the same as one with its bits. The mask, what stops, and what is not supported are as for the [reductions](#opt-in-warp-reductions), except that two types of the
same size are one instruction and meet. A match orders no memory. See the [tests](../tests/warp_match/README.md).

## The architecture of kernel code

`cuda_builtins.h` defines `__CUDA_ARCH__` as 1210, that of a GB10, if the build does not give another one. nvcc has it in every device compilation, and kernel code under `#ifdef __CUDA_ARCH__` was left out here without a word before. nvcc does not have it in its host
compilation. Here a file is compiled once, so host code behind `#ifndef __CUDA_ARCH__` in a file that includes `cuda_builtins.h` is left out. `cuda_runtime.h`, `api.h` and `launch_ex.h` alone do not define it. `__CUDA_ARCH_SPECIFIC__` is up to the build.

## Opt-in active lanes

Define `CUDA_EMU_ENABLE_ACTIVEMASK` before the first include of `cuda_builtins.h` for `__activemask()`, outside API 1. It gives each lane the lanes of its warp that are at the same `__activemask()` of the source, when no other lane of the warp can go on. So a lane that
has left a loop is not in the mask, and one that comes later is.

CUDA does not say which lanes run together, and a device can give a smaller mask. Here it is always the largest one, so **a kernel that relies on that runs here and can fail on a device**. A kernel that gives the mask to `__match_any_sync` and
adds up the groups is right with any split.

See the [tests](../tests/partial_warp/README.md).

## Warp instructions where no lane runs

Every shuffle, ballot, `ldmatrix` and `mma` goes through `emu::warp_op`. It stops with `a warp instruction outside a running lane` on the host, and in a callback of the scheduler, where the
current lane is suspended, before it copies an input or changes that lane. A wrong mask, width or offset of a shuffle or ballot is told first. See the [tests](../tests/vote_lane/README.md).

Every matrix product checks for a running lane before reading the operand arrays, some with words of their own, such as `MXFP4 outside a running lane` or `mma_u8s8 outside a running fiber`.
This does not validate the caller's argument expressions or pointers in a running lane. See the [tests](../tests/int_mma/README.md).

## Opt-in down shuffle

Define `CUDA_EMU_SHFL_DOWN_SYNC` before the first include of any emulator header to enable `__shfl_down_sync` in
`cuda_emu.h`. The switch is independent of the others, and the name is outside API 1.

Lane i receives the value of lane i + delta, or keeps its own where that is past the last lane of [its part](#shuffles-of-a-part-of-a-warp). It takes `int`, `unsigned` and `float`,
the integers of 64 bits and `double`, which go as two words, and structs of 16 or 32 bits such as `half`. See the [tests](../tests/shfl_down_sync/README.md).

## The shape of a block

A block has up to 1,024 threads: up to 1,024 in x and in y, and 64 in z. Threads are numbered x first, then y, then z, and 32 that follow each other are a warp. The last warp can have fewer lanes.

- **Votes, reductions, matches and `__syncwarp()`** of such a warp are those of the lanes it has, as on a GB10
- **A shuffle from a lane that the warp does not have** gives 0, as a GB10 does. CUDA leaves it open. From a lane that has ended it still stops
- **`mma.sync`, `ldmatrix` and the like** need all 32 lanes, and stop in a warp with fewer

See the [tests](../tests/block_shapes/README.md).

## The size of a launch

A grid has at least one block, and at most 2,147,483,647 x 65,535 x 65,535. A block has at most 1,024 threads. `emu::run_grid` stops on anything else before it
counts the launch or starts the race check, and no thread runs: `a launch of an empty grid`, `a larger grid than a device takes` or `a larger block than a device takes`.
A caller of `emu::run_grid` that can have nothing to do must leave out the launch.

`cudaLaunchKernelEx` has the same limits and words. Only when a launch has a second fault can the two differ in which one they tell: `cudaLaunchKernelEx` tells these sizes before
the other limits of `emu::run_grid`, and `emu::run_grid` by itself tells them last. In a program with the race check, these sizes are told before anything that the race check says at the start of a launch.
See the [tests](../tests/launch_limits/README.md).

## One barrier for a block

A block whose warps wait at different `__syncthreads()` of the source stops with `threads of a block are at different barriers`. CUDA's guide advises against such code, and most often it is a mistake. A device has one barrier for the block, though,
so a kernel with producer and consumer warps can rely on it. For such a kernel, `emu::one_block_barrier(true)` is an opt-in outside API 1. It holds for the later launches of the calling host thread until `emu::one_block_barrier(false)`.

- **Warps** then meet wherever they are in the source, and go on when all threads of the block have arrived.
- **The lanes of a warp** must still be at the same `__syncthreads()`: `lanes of a warp are at different barriers`. The device's instruction is `bar.sync`, whose behavior is undefined otherwise.
- **A block vote** such as `__syncthreads_or` still meets only itself.
- **A thread that does not arrive** still stops the launch: `some threads left the kernel, others wait at a barrier`.
- **Not found:** warps that meet at the wrong pair of places. If each arrives as often as the others, the launch goes on, as on a device.

See the [tests](../tests/barrier_sites/README.md).

## Blocks side by side

`emu::blocks_together(blocks, ready, limit)` is opt-in and outside API 1. It holds for the later launches of the calling host thread, by `emu::run_grid` or `cudaLaunchKernelEx`, until it is called again. Up to `blocks` blocks, 256 at most,
are then there at once and take turns, so that one can wait for a word that another writes. 0 or 1 is the default: one block after the other, in the order and with the random numbers as if it was never called.

```cpp
extern __shared__ uint32_t smem[];                                          // the kernel's
alignas(16) thread_local uint32_t smem[kWords + 1024];                      // the test's: one for each host thread, with 4,096 bytes behind it
emu::blocks_together(48, [] { emu::shared_region(smem, sizeof smem); });
emu::run_grid(48, 768, 4 * kWords, [&] { k_ring(args); });
```

- **Shared memory:** each of these blocks has a host thread of its own, so it also has its own `__shared__` variables and block votes. `ready()` runs once on each of these threads. It must give the thread a shared region of its own, and set what else
  the kernel reads of its host thread, such as `p1::emu_rounding`. Two regions that overlap stop the launch. A `thread_local` variable that the kernel uses as global memory is another one in each of them: use one that all threads have.
- **Turns:** one block runs at a time, so nothing in the kernel needs a lock. A turn ends at every block barrier, and now and then between two warp instructions or at a fence. The next block is drawn, and the same `emu::B.rng` gives the same turns.
  Blocks start in the [block order](#adversarial-scheduling-and-byte-comparison), and the next one starts when one has ended.
- **A cycle of waits** stops when `limit` turns, 1,000,000 by default, go by and no block ends: `no block of the launch ended within the limit of turns`. That is a limit and no proof: a very long kernel can need a higher one.
  It also stops there if a block waits for one that has not started, because `blocks` is too low. In a queue of work no block ends before the queue is empty, so the limit has to be above all the turns of the launch.
- **Blocks stay in step:** the turns are drawn evenly. A kernel whose waits are for work long done may then never wait. To try such a wait, hold a block back: one thread that calls `emu::fence()` in a loop passes turns on and changes no value.
  [The test of a ring of blocks](../tests/k07_ring/README.md) does that.
- **Not found:** a lane that waits in a loop without a barrier, a warp instruction or a fence never lets another one run, so it never ends, and no limit stops it. A turn is no time, and a run that ends is no proof that a device's blocks cannot block each other.
- **The race check** follows them, also from one block to another ([rules](#fences-in-the-race-check)). `emu::shared_accesses_checked()` and `emu::global_accesses_checked()` then count for all blocks of the launch.

See the [tests](../tests/blocks_together/README.md).

## Clusters and distributed shared memory

Define `CUDA_EMU_ENABLE_CLUSTER` before including `cuda_builtins.h` for the cluster names of CUDA's `sm_90_rt.h`, outside API 1. The atomics of that header are not among them.

| Group | Names |
|---|---|
| Where a block is | `__clusterDim`, `__clusterIdx`, `__clusterGridDimInClusters`, `__clusterRelativeBlockIdx`, `__clusterRelativeBlockRank`, `__clusterSizeInBlocks`, `__clusterDimIsSpecified` |
| Shared memory of another block | `__cluster_map_shared_rank`, `__cluster_query_shared_rank`, `__cluster_map_shared_multicast`, `__isClusterShared`, `__isCtaShared` |
| Order | `__cluster_barrier_arrive`, `__cluster_barrier_arrive_relaxed`, `__cluster_barrier_wait`, `__threadfence_cluster` |

```cpp
emu::blocks_together(16, [] { emu::shared_region(smem, sizeof smem); });  // two clusters of 8 at once
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeClusterDimension;                           // then cudaLaunchKernelEx, unchanged
at[0].val.clusterDim.x = 8, at[0].val.clusterDim.y = at[0].val.clusterDim.z = 1;
```

`emu::run_grid(grid, block, cluster, smem, body)` of [cluster.h](../emu/cluster.h) does the same without a configuration. **The answers are those of a GB10** for 58 launches and 157,030 words: see the [tests](../tests/cluster/README.md).

- **A launch** has clusters of up to 8 blocks, and of up to 12, which is what one GB10 runs, if the size [is allowed for the kernel](#clusters-of-more-than-8-blocks). A cluster that does not divide the grid, a larger one and one zero among the three stop. Three zeros, or no attribute, are a
  launch without clusters: each block is then a cluster of its own, and all names work. A scheduling policy changes nothing.
- **The blocks of a cluster** are there at once, so a cluster of more than one needs [blocks side by side](#blocks-side-by-side), with at least as many as it has. A host thread takes a block of the next cluster when all of this one have ended.
- **The barrier** counts threads that have not ended, and all of these of a warp must be at the same instruction, as PTX says. A wait without an arrival and a second arrival before the wait stop. So does a barrier that can never complete, at once: `a cluster barrier that some threads of the cluster do not arrive at`.
- **An address in another block** is an ordinary address: load, store and use an atomic on it. `cp.async` and `ldmatrix` take only the block's own. A floating-point `atomicAdd` there still follows the rule for global memory, which takes subnormal FP32 numbers as zeros; a GB10 follows the one for shared memory. `__shared__` variables of the kernel can be mapped too. Those of a library opened with `dlopen` must have been used in `ready()`.
- **A block that has ended:** its shared memory then has the bytes 0xDD until its cluster has ended, and a write there stops. A write before a block has started is lost, as `run_grid` sets its memory at the start. On a device neither is defined.
- **An address outside shared memory** stops in the three functions that need one, and so does a rank that the cluster does not have. A GB10 gives a number without a meaning there.
- **`__cluster_map_shared_multicast`** gives the words of a GB10 for dynamic shared memory of a kernel without `__shared__` variables. Where nvcc puts such variables is not modeled, so with them the first word is another one. A wrapper of `cp.async.bulk` or another instruction
  that takes the address asks `emu::cluster_multicast_target(address, rank)` where it writes.
- **All orders:** `emu::choose_turns(f)` lets a test decide which block goes on wherever that is open, and so go through every order of the blocks of a small launch. The order of warps and lanes stays the one that is set.
- **The [race check](#opt-in-race-check-for-shared-memory)** looks at accesses to shared memory of all blocks of the cluster. The barrier orders what is before the arrival with what is behind the wait, and nothing between them. A cluster fence is one of the
  [fences](#fences-in-the-race-check) and counts between blocks of one cluster. PTX says that a relaxed arrival orders nothing. The check takes a cluster fence before it as part of it, as it does for a write behind a fence; that is our reading. A read in another block of the destination of a `cp.async` in flight stops at the wait of the block that copies; the message has the reading thread's number and not its block ([test](../tests/cluster_async_peer/README.md)).

### Clusters of more than 8 blocks

`emu::non_portable_clusters(kernel, true)` allows them for later launches of this kernel by `cudaLaunchKernelEx`, until it is called with `false`. It stands for `cudaFuncSetAttribute` with `cudaFuncAttributeNonPortableClusterSizeAllowed`, which the emulator does not have.
`emu::run_grid` takes the same as its last argument.

**`cudaLaunchAttributePortableClusterSizeMode` stops, whatever its value.** That is what a GB10 does with driver 580.196.07, and not what the header of CUDA 13.5 says:

| Value of the attribute (17) | Header of CUDA 13.5 | GB10 with the runtime of CUDA 13.5 and driver 580.196.07 (CUDA 13.0) | Here |
|---|---|---|---|
| `cudaLaunchPortableClusterModeDefault` (0) | The kernel's own attribute decides | `cudaErrorInvalidValue` | Stops |
| `cudaLaunchPortableClusterModeRequirePortable` (1) | The size must be portable | `cudaErrorInvalidValue` | Stops |
| `cudaLaunchPortableClusterModeAllowNonPortable` (2) | The size may be one that is not portable | `cudaErrorInvalidValue` | Stops |
| Any other | `cudaErrorInvalidValue` | `cudaErrorInvalidValue` (3 was tried) | Stops |

The refusal comes before a look at the size, and also without a cluster dimension. The names are there, so that a launcher compiles. A newer driver may take the attribute; no such machine was at hand, so nothing here claims to know what it does then.
See the [launches](../tests/cluster/README.md#which-launches-run-launchescpp).

### A preferred cluster dimension

`cudaLaunchAttributePreferredClusterDimension` names larger clusters that a device may have in place of the regular ones. Every index and size that a block reads is then as if the whole grid had only clusters of its own kind.

- **Which blocks have which:** CUDA leaves that open. A GB10 gives every part of the grid the preferred cluster while there is room, and regular clusters to some parts when the device is full. The emulator always gives the preferred one. With `emu::choose_clusters(f)` a test
  decides for each part, so **try a kernel with both, and mixed**: one that counts on the preferred size runs here and can fail on a device. `emu::blocks_together` must have room for the preferred cluster.
- **Up to 12 blocks** a GB10 takes the preferred cluster, also without the size being allowed for the kernel. With 13 to 32 all clusters are regular. The emulator does the same.
- **Refused**, as `cudaErrorInvalidClusterSize` on a GB10: no cluster dimension beside it, a size that is no multiple of the regular one in x or y, another z, one that does not divide the grid, and one zero. Three zeros are no preferred dimension.
- **More than 32 blocks stop.** CUDA's header permits any size. But with driver 580.196.07 a GB10 returned success though many blocks had left no result, in five launches with 48, 64 and 128 blocks, and ended the context with `cudaErrorLaunchFailure` with 64 in another one. Sizes from 33 to 47 were not measured.

See the [tests](../tests/cluster/README.md#a-preferred-cluster-dimension-preferredh).

### What clusters do not have

`__cluster_dims__`, which does not compile; `cudaFuncSetAttribute`; the occupancy queries; and barrier objects (`mbarrier`).

## A launch inside a launch

`emu::run_grid` and `cudaLaunchKernelEx` stop with `a launch from inside a kernel` when a grid of the same host thread is running, before they change anything and before they look at their own arguments.
That holds in a lane, in a callback of the scheduler, and in a destructor that runs when the emulator lets go of the body of the launch before. There the scheduler has no current lane, and the message names
thread 0. Another host thread has a scheduler of its own, so launches on two of them can run at once, also when a lane starts the other one. See the [tests](../tests/launch_inside/README.md).

## The number of launches

`emu::launch_count()` in [cuda_emu.h](../emu/cuda_emu.h) returns how many grids the calling thread has started. A refused grid does not
count. A harness that logs launches through its own wrapper can compare the two numbers and find a launch that went past the wrapper.
Outside API 1. See the [test](../tests/launch_count/check.cpp).

## Adversarial scheduling and byte comparison

The default warp traversal is unchanged. For diagnostic runs set `CUDA_EMU_WARP_ORDER` to one of:

| Value | Meaning |
|---|---|
| `legacy` (or unset) | Existing pseudo-random warp order at block barriers, each warp runs to its next block boundary. |
| `ascending` / `descending` | Fixed warp order within each block phase, each warp runs to its next block boundary. |
| `seeded:N` | Deterministic shuffled warp order within each block phase. |
| `interleaved:N` | Deterministically shuffle the runnable warps each round; each gets one turn to its next emulated collective or block boundary. |

Seeds are unsigned decimal 32-bit integers. `CUDA_EMU_BLOCK_ORDER=ascending`, `descending` or `seeded:N` independently permutes whole blocks. Interleaving is only between emulated warp rendezvous, not individual scalar instructions or concurrently resident blocks. The schedule changes execution order, **not** memory-order guarantees.

To compare exact output bytes (including registered outputs and guard regions the fixture chooses to capture), use a command which restores identical inputs on each invocation and writes a nonempty raw file to the `{output}` argument:

```sh
python3 tools/check_schedules.py --report evidence.json -- ./my_fixture '{output}'
```

The tool runs 15 fixed block/warp combinations in fresh processes, rejects failures, timeouts, missing/empty output and any byte or length difference, and records the output sizes, hashes and first differing offset. The comparison is not an independent numeric oracle: a fixture still needs an expected result or independent reference. These CPU schedules are neither exhaustive nor physical GPU performance/race certification.

## Cooperative launches

`emu::run_cooperative_grid(grid, block, smem, body)` launches a grid whose blocks are all there together and can meet at one barrier, outside API 1. `grid_group` of `cooperative_groups.h` does not use it yet.

- **It needs `emu::blocks_together` for as many blocks as the grid has,** up to 256. Otherwise it stops before the first block runs. Only this launch is cooperative, and the next `run_grid` is not.
- **The barrier:** `emu::grid_sync()`, or `emu::grid_arrive()` and `emu::grid_wait(arrival)` with work between them. Each part is also a barrier of the block, barrier 0, as in CUDA's own.
- **In an ordinary launch** the barrier stops at the first thread that comes to it, so nothing behind it is done. What threads did before it, they did. `emu::cooperative()` says which launch it is.
- **Stops too:** a block that ends while others wait for it, a block whose thread 0 has ended before it arrives or waits, a second arrival before the wait, and a wait without an arrival or for an old one.
- **The race check** orders all before an arrival with all behind a wait, and nothing between the two.

See the [tests](../tests/grid_barrier/README.md).

## Opt-in race check for shared memory

Explicitly registered global memory is also supported; see the scope and registration rules below.

In the emulator the lanes of a warp meet at every shuffle, ballot, `ldmatrix` and `mma`, and a lane runs on alone until the
next one. A kernel that relies on the first, or is hurt by the second, gets values that no document promises. CUDA orders
the memory accesses of a warp's lanes at `__syncwarp`, and those of a block at `__syncthreads` and its variants. Of
[shuffles and votes](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html) it says
that they order nothing, and of `mma` and `ldmatrix` only that they wait for the warp. A data race has no defined result.

The check is a library of its own. Link it in place of `cuda_emulator::cuda_emulator`. No kernel source changes:

```cmake
target_link_libraries(my_checked_program PRIVATE cuda_emulator::races)
```

CMake then compiles the target's files with `-fsanitize=thread`, `-fno-lto`, `-fno-builtin-memcpy`, `-fno-builtin-memmove`
and `-fno-builtin-memset`, and defines `CUDA_EMU_SHARED_RACES`. The program also gets its `memcpy`, `memmove` and `memset` from
the library. A program that links only `cuda_emulator::cuda_emulator` has no part of this and runs as before.

The process then stops at the second of two unordered accesses to the same checked byte if two device threads make them and
at least one is a store (except compatible supported relaxed atomics on the same aligned object). Same-lane program order,
completed block barriers, and actual participants of `__syncwarp(mask)` establish ordering, including transitive ordering across
overlapping masks. A relaxed atomic operation does not order other memory, but [with fences](#fences-in-the-race-check) it does, and so do [release and acquire](#release-and-acquire-in-the-race-check). Two stores of the same value are a race too.
`addr2line -i -e PROGRAM CODE` gives the reported code locations' lines if the file was compiled with `-g`.

The check adds no wait, changes no value and leaves the order of the lanes as it is. On the path that a run takes, whether
there is a race does not depend on the seed. Which pair of accesses is named first can. So can the message for a store to
the source of another lane's `cp.async`: it is the one for a copy in flight, or a data race once that lane has waited.

| Checked | Not checked |
|---|---|
| Loads, stores and copies in dynamic shared memory and explicitly registered global ranges | Unregistered global memory, and `__shared__` arrays with a size of their own |
| `memcpy`, `memmove` and `memset`, also of a fixed size | Other library functions, such as `memcmp`. `__builtin_memcpy` and its like by that name, inline assembly, and functions marked `no_sanitize` |
| The rows of `emu::ldmatrix_x4`, and the 16 of `emu::ldmatrix_x2`, each as a load by the lane that gives its address | What another function given to `emu::warp_op` loads |
| `cp.async`, as a store where it is issued and one where the thread waits for it or has a barrier track it, in every build type | An ordered plain store between the two, which the wait overwrites |
| A read of the destination of a `cp.async` between its issue and its wait, by any lane of the block, whatever barriers are around it. An atomic is such a read too, whether or not it changes the word. The launch stops before the next plain store to one of these bytes, which is the wait's at the latest. An atomic update does not stop it. A data race found by then is reported instead | What the kernel does between the read and that store |
| A store by any lane of the block to the source of a `cp.async` before the wait, in registered global memory. It stops before the store, except where the store runs before the issue and no barrier orders the two: that stops at the copying lane's next barrier or wait | The same where the source is unregistered or is in shared memory |
| The compiler's atomics of up to 64 bits in every order, also those of libcu++, and the `__nv_atomic` functions with their scopes, with same-object atomic pairs exempted, and C++ fences | A file with an atomic of 128 bits does not link |

A read in flight finds what is in the emulator's memory, as without the check: the pattern 0xA5, or what a plain store or an atomic
update has put there since the issue. A plain store here is also a `memcpy` or `memset`, the issue of another `cp.async`, or the store
of a wait. An atomic update after the read returns, and later reads find its result. Of several such reads the message names one,
and not always the first: it can be the atomic update ([rule](../tests/async_pending/README.md)).

Accesses that the host compiler removes are not seen, nor are paths that the run does not take. So a run without a stop is no
proof that a kernel has no race, and a stop does not say what a device would compute.

### Fences in the race check

`__threadfence`, `__threadfence_block` and `__threadfence_system` order two lanes, also of two blocks, through a word between them:

1. A lane passes a fence. Then it, or a lane behind a barrier with it, updates the word with an atomic.
2. A lane reads the word by a `volatile` load or an atomic, and gets that update or a later one.
3. Then it, or a lane behind a barrier with it, passes a fence.

All that is before the first fence is then before all that is behind the second. Without one of the fences, or if the reader did not look at the word, the accesses are unordered, and a race stops the launch. `__threadfence_block` counts only between
lanes of one block. This is the order of `fence.sc` in the [PTX memory model](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), section 8.9, which `membar` is on a device: if the second fence came first, the reader could
not have seen the update. That this also holds through a chain of atomics is taken from the coherence rule of C++.

- **What was seen counts:** a run tells only of the order that it had. Two fences with nothing read between them do have some order on a device, and the check takes them as unordered.
- **The word itself:** a `volatile` load does not race with an atomic on the same object. An update that a lane has read, also through later atomics, is before what the lane does next, so the last block can clear a count that it has read. That needs no fence, and
  it orders this word alone. A `volatile` store still counts as a plain store, so a flag that is raised by one is reported as a race.
- **An atomic whose result is not used** can be a `red` on a device, which reads nothing for its lane. The check does not know that and takes it as a read. So a missing order there is not found.
- **Which blocks:** one after the other, a block can only wait for blocks before it, so a fence that matters when two wait for each other needs [blocks side by side](#blocks-side-by-side).

See the [tests](../tests/race_fence/README.md).

### Release and acquire in the race check

Atomics of the compiler and of libcu++ order other memory by the rules of C++. All that is before a release is before all that is behind an acquire which reads its value, or a value that atomic updates have made of it since.

- **A plain atomic store in between ends that,** as the reader then has another value. A relaxed update does not.
- **C++ fences count,** and go together with release, acquire and `__threadfence`. A release fence does not acquire, and the other way round.
- **`seq_cst`** is taken as release and acquire. That there is one order of all such operations gives no more.
- **A swap that fails** is a read, with the order given for that case.
- **Scopes of libcu++ are not known.** Its functions for the host leave them out, so an atomic of `thread_scope_block` is taken as one of the device, and its use between two blocks is not found.

See the [tests](../tests/race_order/README.md).

A launch stops instead of running unchecked in these cases:

- One of the program's files includes the emulator's headers without these options.
- `-fsanitize=thread` was given to the linker too. The compiler's own runtime can end the program before the launch.
- The compiler does not report the accesses of a file, as when a later `-flto` wins over `-fno-lto`. Each file with the options and
  the emulator's headers makes a store of its own at program start, and the check did not see it.
- One of these stores was not made yet. They are made at constructor priority 101. So launch from `main`, or from a global object or
  a constructor of the program itself, with a higher priority number or none. Any earlier launch is refused, also one without a
  race. That includes a launch from a global object or constructor of a shared library that the program is linked with, because
  they run before the program's own. `main` can call into that library, or open it with `dlopen` instead.

Two kinds of kernel code are not looked for, and a race there can go unseen: code in a shared library, and code in a file that does
not include the emulator's headers. A file with the options does not link without the library. A checked program linked with `-static`
crashes at its start. `emu::shared_accesses_checked()` in [shared_races.h](../emu/shared_races.h) returns the number
of instrumented shared-memory accesses checked in the last launch. Outside API 1. See the [shared tests](../tests/shared_races/README.md).

To check global memory too, call `emu::register_global_memory(base, bytes)` for each disjoint live device allocation before
`run_grid`; call `emu::clear_global_memory()` when done. Registrations are host-thread-local and persist until cleared. Each
serial kernel launch resets global history; running blocks serially in the emulator does **not** order different CTAs' accesses
within that launch. Actual checked ranges and global registration offsets are reported; `emu::global_accesses_checked()` returns
the last launch's number of intercepted nonempty accesses to registered buffers. Private host/fiber storage and unregistered
addresses are not checked. An overlapping/invalid registration or access straddling a registered boundary is refused. This
opt-in check does not discover all device allocations, model concurrent streams or certify hardware scheduling. See the
[global and masked-clock tests](../tests/global_races/README.md).

## MXFP4 with four groups of 16 products

For grouped integer accumulation, include `mxf4_emu.h` and call
`emu::mma_mxf4_grouped<BYTE_A, THREAD_A, BYTE_B, THREAD_B>(c, a, b, sa, sb)`.
The selectors default to zero. A byte selector is 0 or 2. A thread selector is 0 or 1 for A
and 0 through 3 for B. All 32 lanes must use the same operation and selectors.
The fragments match `p1::mma_mxf4_fragments`. Each selected pair of scale bytes applies
to the low and high halves of K, in that order. The result replaces C.

The emulator adds each set of 16 consecutive products exactly. Each of the four sums
uses the exponent SA + SB − 254 of its half of K. Include that exponent in the
maximum T only if at least one of the 32 products is nonzero. Products that cancel
still count. For nonzero C include its unbiased field exponent, taking −126 for
subnormals. With finite scales, zero products throughout and zero C give +0.

Truncate each group and C toward zero to multiples of 2^max(T−35,−174). Add the
five signed integers exactly, then truncate the result to FP32. Zero results have
positive sign, including underflow. Overflow gives signed infinity. Scale byte 255
or a NaN in C gives 0x7fffffff. Otherwise an infinite C retains its sign.

This rule matches the [GB10 captures](../tests/mxf4_selectors/README.md#gb10-results) on the tested inputs.
It does not specify other devices. The call is outside API 1 and needs no definition
of `p1::emu_rounding`.

## The MXFP4 `mma` needs a definition from you

`mxf4_emu.h` declares `p1::emu_rounding`, and the library does not define it. A program that uses
`p1::mma_mxf4_fragments` must define it in exactly one of its source files, or it does not link:

```cpp
#include "mxf4_emu.h"

thread_local int p1::emu_rounding = 0;
```

Call `p1::mma_mxf4_fragments` only from a running lane. A host call before or after a launch, or a call
from a warp callback while lanes are suspended, stops with `MXFP4 outside a running lane` before the
function reads the operand arrays or starts an exchange. Arguments must still be valid for a running
lane. All 32 lanes must reach the same instruction before the emulator checks the mode.

NVIDIA's instruction set leaves the rounding of this sum open. After checking the lanes agree,
values outside 0 and 1 stop the emulator with `MXFP4 requires p1::emu_rounding 0 or 1`,
even with a NaN scale. The [selector and rounding tests](../tests/mxf4_selectors/README.md) cover both modes.

- 0 adds the two halves of the sum and then C in FP64, and rounds the result to FP32. Each half is exact, but both
  additions can round.
- 1 starts at C. In increasing K order it converts each scaled product to FP32, then adds it to the
  running FP32 value with a separate rounding. With C = 2^-149 and one product of 2^-150, the
  product rounds to zero. Mode 1 keeps 2^-149 while mode 0 gives 2^-148.

The [boundary tests](../tests/mxf4_selectors/boundary.py) assume nearest-even rounding, gradual
underflow and signed zeros. Integer decoding maps both E2M1 zeros to zero. A negative nonzero
product can still round to negative zero. A selected scale byte of 255 sets the output word to
`0x7fffffff` on this emulator. Unselected bytes have no effect. The finite regression keeps every
conversion and FP32 addition in range, including the arithmetic before that scale override.
The optional `profile` cases assume IEEE overflow behavior on the host. Results beyond the finite
range are outside the portable contract.

Each call reads the variable. A warp whose lanes bring two different values stops, as when a lane changes it between the calls of the others, or
when a shared library with hidden names has a definition of its own with another value.

So 0 is not always the exact sum rounded once. With C = 1 and halves of 2^-24 and 2^-60 it gives 1, because FP64
loses the 2^-60 and leaves a tie. The exact sum rounded once is 1 + 2^-23.

A GB10 adds in another way in its FP16 and E4M3 instructions (next section). Whether it does so here is not known: the captures
at hand have the same bytes with 0, with 1 and with that rule.

## The sum inside an `mma`

`emu::mma_fp16` forms its sum as a GB10 does, by [tensor_sum.h](../emu/tensor_sum.h): each addend is cut off 25 bits below the largest
exponent, all are added at once, and the sum is cut off to FP32, toward zero. That is not the exact sum, and nothing is rounded
to nearest. It is held to the words of a real GB10, and so is the block-scaled E4M3 instruction of the opt-in header
[mma_gb10.h](../emu/mma_gb10.h). The BF16 and scaled E4M3 instructions there also match a GB10 underflow sweep.
For these two shapes the smallest alignment unit is 2^−158 and a result truncated to zero is +0. Both are outside API 1.
[What is measured and what is not](../tests/mma_gb10/README.md). Another device may add in another way.

## Every matrix product by its PTX name

Source that has them as `asm` needs no change: [the translator for inline PTX](INLINE_PTX.md) takes every instruction of this section and the next, [as a GB10 runs it](../tests/ptx_tensor/README.md). Without it:

Include [mma_sync.h](../emu/mma_sync.h) explicitly, outside API 1. A wrapper around inline PTX names the instruction and gives its operands in the order of PTX.
Each of d, a, b and c points to the registers of the running lane:

```cpp
CUDA_EMU_MMA("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", d, a, b, c);
CUDA_EMU_MMA("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32", d, a, b, c, metadata, 1);
CUDA_EMU_MMA("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0", d, a, b, c, scale_a, {0, 1}, scale_b, {2, 3});
```

A name that a GB10 (`sm_121a`) has not does not compile. `emu::mma::form(name)` with `emu::mma::sync` does the same at run time, where it stops with the reason.
All 368 instructions below give [the bits of a GB10](../tests/mma_forms/README.md), with NaNs, infinities, subnormal numbers and overflow.

| Element types | Dense | `mma.sp::ordered_metadata` | `mma.sp` |
|---|---|---|---|
| `f16`, D and C `f16` or `f32` | m16n8k8, m16n8k16; m8n8k4 with all four layouts, also C `f16` with D `f32` | m16n8k16, m16n8k32 | the same |
| `bf16` | m16n8k8, m16n8k16 | m16n8k16, m16n8k32 | the same |
| `tf32` | m16n8k4, m16n8k8 | m16n8k8, m16n8k16 | the same |
| `e4m3`, `e5m2`, D and C `f16` or `f32` | m16n8k16, also as `.kind::f8f6f4`, and m16n8k32 | m16n8k64 | m16n8k64 with D `f32` |
| `e4m3`, `e5m2`, `e3m2`, `e2m3`, `e2m1` in any pair, `.kind::f8f6f4`, D and C `f16` or `f32` | m16n8k32 | m16n8k64 | |
| The same pairs, `.kind::mxf8f6f4.block_scale` with one `ue8m0` scale | m16n8k32 | m16n8k64 | |
| `e2m1` of 4 bits, `.kind::mxf4` with 2 `ue8m0` scales, `.kind::mxf4nvf4` with 2 or 4, or with 4 of `ue4m3` | m16n8k64 | m16n8k128 | |
| `f64`, with `.rn`, `.rz`, `.rm`, `.rp` or none | m8n8k4, m16n8k4, m16n8k8, m16n8k16 | | |
| `u8`, `s8` in any pair, with and without `.satfinite` | m8n8k16, m16n8k16, m16n8k32 | m16n8k32, m16n8k64 | the same |
| `u4`, `s4` in any pair, with and without `.satfinite` | m8n8k32, m16n8k32, m16n8k64 | m16n8k64, m16n8k128 | the same |
| `b1` with `.xor.popc` or `.and.popc` | m8n8k128, m16n8k128, m16n8k256 | | |

These are in the [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) and a GB10 does not have them. They are refused:

| Refused | Why |
|---|---|
| 83 names of `mma.sp.sync` with `.kind::f8f6f4`, `.kind::mxf8f6f4`, `.kind::mxf4` or `.kind::mxf4nvf4`, or with `e4m3`, `e5m2` and an `f16` D | `ptxas` 13.5 for `sm_121a` wants `mma.sp::ordered_metadata` (sections 9.7.16.5.14 and 9.7.16.6.3 list both) |
| 4 names of m8n8k4 with D `f16` and C `f32`, 3 of `.kind::mxf4nvf4.block_scale.scale_vec::2X` with `ue4m3` scales | `ptxas` 13.5 refuses them, and the ISA's own table 45 has no such scales |
| `wgmma.mma_async` | An instruction of `sm_90a` alone (section 9.7.17) |
| `tcgen05.mma` and the other `tcgen05` instructions | They need tensor memory, which `sm_100a`, `sm_103a` and `sm_110a` have (section 9.7.18) |

Metadata and selectors that the ISA leaves undefined stop, and so do lanes that disagree on the instruction or a selector. The older wrappers `emu::mma_fp16`,
`p1::mma_mxf4_fragments` and `emu::mma_mxf4_grouped` stay as they are. The last one has the same rule as `.kind::mxf4` here.

## Rows of a matrix by the PTX name

Include [mma_rows.h](../emu/mma_rows.h) explicitly, outside API 1, for the instructions that bring rows of shared memory into the fragments of a product and back:

```cpp
CUDA_EMU_LDMATRIX("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8", r, p);  // uint32_t r[4]
CUDA_EMU_STMATRIX("stmatrix.sync.aligned.m8n8.x4.shared.b16", p, r);
CUDA_EMU_MOVMATRIX("movmatrix.sync.aligned.m8n8.trans.b16", d, a);
```

| Instruction | What a GB10 (`sm_121a`) has |
|---|---|
| `ldmatrix` m8n8 `.b16` | `.x1`, `.x2`, `.x4`, with and without `.trans` |
| `ldmatrix` m16n16 `.trans` | `.x1`, `.x2` of `.b8`, `.b8x16.b6x16_p32` and `.b8x16.b4x16_p64` |
| `ldmatrix` m8n16 | `.x1`, `.x2`, `.x4` of `.b8x16.b6x16_p32`, `.b8x16.b4x16_p64` and `.s8.s4` |
| `stmatrix` | m8n8 `.b16` with and without `.trans`, m16n8 `.trans.b8`, each `.x1`, `.x2`, `.x4` |
| `movmatrix` | m8n8 `.trans.b16` |

All with no space, `.shared` or `.shared::cta`. Another name does not compile, and `emu::mma::rows(name)` says why. [The registers and bytes are those of a GB10](../tests/mma_rows/README.md).
A row outside the launch's shared memory or not aligned stops, and so do lanes at different instructions. The [race check](#opt-in-race-check-for-shared-memory) takes a row as a load or store of the lane that gives its address.

## Tiles of tensors

`cp.async.bulk.tensor`, `cp.reduce.async.bulk.tensor` and `tensormap` work from inline PTX, [as a GB10 runs them](PTX_BULK.md#tiles-of-tensors). What `<cuda/ptx>` of CUDA 13.5 names and an `sm_121a` does not have, as `ptxas` 13.5 says for it: `im2col`,
`tile::scatter4`, `tile::gather4` with a multicast, `cta_group`, `override::global_address` and its like, `multicast::cluster::32b`, and `L2::evict_last` for a prefetch. The translator refuses these. Maps of the packed types `16U4` and `16U6` are open.

## Kernels of whole tiles

CUDA Tile C++: `<cuda_tile.h>` with C++20, [what of it is there and what a GB10 does](TILE_CXX.md). Outside API 1.

## Warp matrix functions

Include `<mma.h>`, as with CUDA, for [emu/include/mma.h](../emu/include/mma.h): `nvcuda::wmma` with the fragments and the bits of a GB10. Outside API 1.
All of this is held to [captures of a GB10](../tests/wmma/README.md) that ran the same source with nvcc's own header.

| Names | What is there |
|---|---|
| `fragment` | The 75 kinds that CUDA 13.5 has, for the products below. Another one does not compile. `x`, `num_elements`, `num_storage_elements` and the types in it are CUDA's |
| `load_matrix_sync`, `store_matrix_sync` | Global and shared memory, both layouts, any address and stride that a GB10 takes, see below |
| `mma_sync` | `__half` in 16x16x16, 32x8x16 and 8x32x16 with `__half` or `float` for each of C and D; `__nv_bfloat16` in the same shapes with `float`; `signed char` or `unsigned char` in the same shapes, `precision::tf32` in 16x16x8, `double` in 8x8x4, `experimental::precision::u4` or `s4` in 8x8x32. Integers with and without `satf` |
| `bmma_sync` | `experimental::precision::b1` in 8x8x128 with `bmmaBitOpXOR` and `bmmaBitOpAND` |
| `fill_fragment`, `__float_to_tf32`, `helper_traits` | As in CUDA |

What a GB10 refuses, or CUDA leaves undefined, stops: lanes with different addresses, strides, layouts or `satf`, a lane that does not take part, and a
store with a stride shorter than a line. `__CUDA_ARCH__` changes nothing: the header has what an `sm_121a` has.

**Addresses and strides:** the guide asks for an address on 32 bytes and a stride in steps of 16. A GB10 takes more, and programs rely on it: NVIDIA's own sample `immaTensorCoreGemm` loads from every 16th byte. So here an address or a stride works
where it does on a GB10 with the bits of plain arithmetic, for `wmma.load` and `wmma.store` in inline PTX too:

| Fragment | Address on | Stride in steps of |
|---|---|---|
| A by rows and B by columns, of 8 bits | 4 bytes | 4 bytes |
| A by columns and B by rows, of 8 bits | any | any |
| A and B of 1, 4, 16 and 32 bits, and `__half` accumulators | 4 bytes | 4 bytes |
| A and B of `double` | 8 bytes | 8 bytes |
| Accumulators of 32 and 64 bits by rows, or by columns in 8x32x16 | two elements | two elements |
| The same with the other layout | one element | one element |

Other addresses are error 716 on a GB10, and so are other strides of 8 and 64 bits. Of 1, 4, 16 and 32 bits a GB10 cuts such a stride down to the step without a word, and then reads the wrong lines. All of that stops here.
The [race check](#opt-in-race-check-for-shared-memory) sees each lane load and store its own elements, as on a GB10.

## Finite tensor reference

Include [mma_exact.h](../emu/mma_exact.h) explicitly for the experimental
[FP16 and BF16 mathematical reference](../tests/mma_exact/README.md).
It sums finite products and the FP32 bias exactly, then rounds once to FP32.
It is outside API 1. Existing kernel wrappers and inline PTX traps are unchanged.

## Launch through a configuration

Include [launch_ex.h](../emu/launch_ex.h) explicitly, before or after `cuda_builtins.h`, for `cudaLaunchKernelEx`. It is
outside API 1. A launcher that fills in a `cudaLaunchConfig_t` then runs unchanged. The rest of the CUDA runtime is still missing.

| Part | What it does |
|---|---|
| Geometry | The grid, the block and the dynamic shared memory go to `emu::run_grid` as they are, with its limits. |
| Arguments | Each is converted to its parameter's type once. Every thread has its own copy. Parameters must be trivially copyable values. |
| Order | The grid is complete when the call returns, whatever the stream. |
| Attributes | Programmatic serialization and priority are accepted and change nothing. |
| Result | 0, or the process stops. An error code could go unseen, because launchers may discard it. |

It stops on: no configuration or kernel, attributes counted and not given, any other attribute, an empty grid, a grid over
2147483647 x 65535 x 65535, a block over 1024 threads, a launch from inside a kernel, and all that `emu::run_grid` stops on.

It does not find a missing wait for the kernel before, a missing dependency between streams, a block over the kernel's
`__launch_bounds__`, shared memory over 48 KiB without `cudaFuncSetAttribute`, or parameters over the device's size limit.
[Its check](../tests/launch_ex/README.md) has the details.

## Tensor inputs

[tensor_inputs.h](../emu/tensor_inputs.h) provides opt-in E4M3 pair conversion
and a bounds-checked 16-byte load from a caller-supplied allocation.
The FP16 path uses the packed conversion measured on GB10, including
`0x7fff` for both NaN codes. The direct BF16 helper remains finite-only.
[Its tests](../tests/tensor_inputs/README.md) list the mappings and
limits. These helpers are outside API 1 and do not redirect inline PTX.

## FP16 and BF16 numbers and pairs

Include [half.h](../emu/half.h) for 197 more functions of `cuda_fp16.h`, the type `half2` and the operators. Include `cuda_bf16.h`, as with CUDA, for the same functions of
`__nv_bfloat16` and `__nv_bfloat162`: 201 with their conversions, such as `__float2bfloat16_rz`. Outside API 1. Subnormals stay. The names below are those of FP16.

| Names | What they do |
|---|---|
| `__hadd`, `__hsub`, `__hmul` and their `_rn` and `_sat`, `__hfma`, `__hfma_sat`, `__hfma_relu`, and the same for a pair, such as `__hadd2_sat` | One rounding to nearest, ties to even. `_sat` ends at 0 and 1 and makes a NaN 0. `_relu` makes what is below 0 a 0 and keeps a NaN |
| `__hcmadd` | a · b + c as complex numbers, with four roundings |
| `__hneg`, `__habs`, `__hmax`, `__hmin`, `__hmax_nan`, `__hmin_nan`, and for a pair | +0 is larger than −0. With one NaN, `__hmax` and `__hmin` give the other number and those with `_nan` a NaN |
| `__hdiv`, `hrcp`, `hsqrt`, `hrsqrt`, `hlog`, `hlog2`, `hlog10`, `hexp`, `hexp2`, `hexp10`, `hsin`, `hcos`, `htanh`, and for a pair, such as `__h2div` and `h2exp` | The exact answer, rounded once. A GB10 gives that for every number of both types. The host's FP64 functions are on the way of all but `__hdiv`, `hrcp` and `hsqrt` |
| `htanh_approx`, `h2tanh_approx` | tanh cut off toward zero, not the nearest number: 14,736 FP16 and 2,086 BF16 numbers are one place nearer to zero than with `htanh`. These are the bits of a GB10 for all 65,536 numbers of each type ([test](../tests/tanh_approx/README.md)); another GPU may give other bits |
| `htrunc`, `hceil`, `hfloor`, `hrint`, and `h2trunc` to `h2rint` | A whole number, with the sign kept on a zero |
| `__heq`, `__hne`, `__hle`, `__hge`, `__hlt`, `__hgt`, each with a `u`, as a `bool`; with `2`, `2_mask`, and as `__hbeq2` | For a pair: 1 or 0 in each half, all bits or none in each half, and whether both are true. A NaN makes a comparison false, and one with a `u` true |
| `__hisnan`, `__hisnan2`, `__hisinf` | |
| `__half2` to and from `int`, `uint`, `short`, `ushort`, `ll`, `ull` | `_rn`, `_rz`, `_ru`, `_rd`. To `char` and `uchar` only `_rz` |
| `__float2half`, `__float2half_rz`, `_ru`, `_rd`, `__double2half`, and `__float2half2_rn`, `__floats2half2_rn`, `__float22half2_rn`, `__half22float2`, `__low2float`, `__high2float` | One rounding, from FP64 too |
| `make_half2`, `__halves2half2` and the others that move halves | |

A NaN comes out as 0x7fff, and as 0x7fffffff from FP16 to FP32. `__double2half` and `__double2bfloat16` keep the sign and the first bits of an FP64 NaN and make it quiet, and BF16 to FP32 keeps all 16 bits. A number past the ends of an integer gives that end; a NaN gives 0, or 2⁶³ where the integer has 64 bits. The rules are those of IEEE 754 and of PTX,
and the answers those of a GB10 for the 65,536 inputs of each function in the [tests](../tests/half/README.md).

The shuffles of these types come with `emu/nvcc.h`.
The numbers are plain structs: write `__float2half(1.5f)` for `half(1.5f)`, and `__half2float(h)` for a conversion.

## Rounding with a direction, and conversions between numbers

Include [rounding.h](../emu/rounding.h). It works in integers, so an answer does not depend on the rounding of the host, and subnormals stay. Outside API 1.

The [FP64 functions taking cudaRoundMode](../tests/double_modes/README.md)
use the same arithmetic. This includes the four-argument overload of `fma`.
Omitting the mode on a conversion to an integer truncates. Other optional
modes default to nearest even. Widening a float preserves the sign and
payload of a NaN and sets its quiet bit.

`rn` is to nearest with ties to even, `rz` toward zero, `ru` up and `rd` down.

| Names | Directions |
|---|---|
| `__fadd`, `__fsub`, `__fmul`, `__fdiv`, `__fsqrt`, `__fmaf`, `__dadd`, `__dsub`, `__dmul`, `__ddiv` | `_rz`, `_ru`, `_rd`. The `_rn` of some are in other headers |
| `__frcp`, `__fmaf_ieee`, `__dsqrt`, `__drcp`, `__fma`, `__double2float` | all four |
| `__float2` and `__double2` to `int`, `uint`, `ll` and `ull` | all four. `__float2int_rn` is in `cuda_emu.h` |
| `__int2float`, `__uint2float`, `__ll2float`, `__ull2float`, `__ll2double`, `__ull2double` | all four, and `__int2double_rn`, `__uint2double_rn` |
| `__frsqrt` | `_rn` |

A number past the ends of an integer gives that end. A NaN gives 2⁶³ where the integer has 64 bits; where it has 32, 2³¹ from FP64 and 0 from FP32.
An FP32 NaN is 0x7fffffff. An FP64 operation gives the NaN of an operand, made quiet, with its sign and other bits; of two, the second one of a sum, a difference or a product, and the first one of a quotient. `__fma` looks at y, z and x, in this order. The answers are those of a GB10 for the inputs of the [tests](../tests/rounding/README.md).

## Square root and narrowing to BF16

Include `sqrt_bf16_rn.h` explicitly. These internal operations keep subnormals and round to nearest, ties to even.
`__fsqrt_rn` takes binary32, keeps signed zeros and positive infinity, and returns a quiet NaN for negative nonzero
inputs. The square root uses integer squares and exact midpoint comparisons. `emu::bf16_rn` returns the BF16 bits
in a 16-bit word. `emu::bf16x2_rn(high, low)` places the first operand in bits 31 through 16 and the second in
bits 15 through 0. Overflow rounds to signed infinity. The local canonical NaN words are 0x7fffffff and 0x7fff.
No device NaN sign or payload is promised.

These helpers do not implement approximate, directed, saturating, stochastic or flush-to-zero variants, exception
flags, a CUDA BF16 class or automatic translation of PTX. API 1 and ABI 2 are unchanged.
The `sqrt_bf16_rn_values` test uses exact integer distances on a grid with step 2^-149. The separate optional
`sqrt_bf16_probe` target reads one 63,520-byte little-endian fixture on stdin and writes 40,224 bytes on stdout.

## Limits of a result

The emulator does not model time, caches, occupancy or the memory order of a device. Equal bytes here show what the
kernel computed on the CPU. They do not show what a GPU computes.

## Surface object access

`cuda_builtins.h` includes the seven surface read and write pairs, outside API 1. Both pointer and value reads use
byte offsets in x. A [GB10 replay](../tests/surface/README.md) checks 1D, 2D, 3D, layered 1D and 2D, cubemaps and
layered cubemaps. The last coordinate of a layered cubemap is the combined face index, six faces per cube.
Zero mode discards out-of-range stores and returns zero bits on loads. Clamp selects the closest valid coordinate
on each axis. The GB10 treats layer and face indices as unsigned 16-bit values before this check. Ordinary 3D depth
is signed. Trap (the default) stops the emulator with a diagnostic.

The CPU launcher binds caller-owned packed storage with `emu::Surface` from `surface.h` and passes its `object()`
to the kernel. Keep both alive through the launch. The constructor takes a cudaSurfaceType constant, storage pointer,
capacity in bytes, bytes per element, width, height and depth. Omitted dimensions are one. Array allocation and
CUDA runtime creation and destruction of objects are separate from this binding.

Payloads are char, signed and unsigned char, signed and unsigned short, int and long long (both signs), float,
uint2, uint4, float2, float4 and short2 with CUDA_EMU_SHORT2. With `CUDA_EMU_ENABLE_VECTORS`, all 35 payload
types from CUDA 13.5 are supported. These include one, two and four components of signed and unsigned 8-, 16-
and 32-bit integers and float, plus one or two components of signed and unsigned long long.
Access must be aligned to the element size and transfer one full element. Use separate launches for writing and
reading. Cache visibility within a launch, conflicting writes, sparse arrays and format conversion are outside this test.
