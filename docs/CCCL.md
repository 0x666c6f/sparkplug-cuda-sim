# CUB, Thrust and libcu++

The headers of CUB and Thrust from a CUDA toolkit run as they are: `cub::DeviceReduce::Sum` launches CUB's own kernels, with their own tuning for an `sm_121a`, and those run on the emulator. Opt-in, outside API 1.
All of it is held to [captures of a GB10](../tests/cccl/README.md), sums of `float` and `double` too.

```sh
flags="-std=c++17 -DCUDA_EMU_ENABLE_TEXTURES -DCUDA_EMU_ENABLE_HALF_CLASSES -U_FORTIFY_SOURCE -fno-strict-aliasing -fno-extern-tls-init -ffp-contract=off -pthread -Iemu -Iemu/include"
g++ $flags -include nvcc.h -include cccl.h -isystem /usr/local/cuda-13.5/include/cccl -x c++ -E -DCUDA_EMULATOR_TRANSLATE_PTX -DCUDA_EMU_MARK_CONSTANTS program.cu -o in.ii
python3 tools/constant_memory.py in.ii -o marked.ii
python3 tools/inline_ptx.py marked.ii -o out.ii
g++ $flags -w -O2 -c out.ii -o program.o
g++ -pthread program.o $(python3 tools/shared_memory.py program.o) -lcuda_emulator_sim -ldl -o program
```

`cccl.h` comes behind `nvcc.h` and before everything of CCCL. The [translation](INLINE_PTX.md) is needed because CUB has PTX of its own, and a statement that
it does not know stops when a kernel comes to it. The [marks of constant memory](../tools/constant_memory.py) let `cuda::device::is_address_from`, `__isConstant` and the conversions of `<cuda/memory>` find `__constant__` variables, as on a GB10; without `-DCUDA_EMU_MARK_CONSTANTS` a `__constant__` variable does not compile here. Launches of your own with `<<<…>>>` are written [as elsewhere](CUDA_SCOPE.md).

## How it works

`cccl.h` lets CCCL see a compiler of one pass, such as nvc++: host and device code are one, and `if target` asks at run time whether a kernel runs. Some files of CCCL have a stand-in in `emu/include`, which hands on to CCCL's own without `cccl.h`:

- `<nv/target>`, for that question
- Thrust's `triple_chevron_launch.h`, through which both libraries launch
- libcu++'s `launch.h`, for `cuda::launch`, and `for_each_canceled.h`, whose PTX goes over several `asm` statements
- libcu++'s `driver_api.h`, which opens `libcuda.so.1` and takes each driver function from it. It gets the emulator's driver functions, also on a machine that has a driver
- libcu++'s `group_traits.h`, which declares the classes of `<cooperative_groups.h>`

CUB sizes its launches by the device. It gets the answers of a GB10: 48 processors, and blocks per processor from the warps and the shared memory of a block. Registers would count too, and only nvcc knows them. A sum of floating-point
numbers depends on these answers, and all that were tried came out with the bits of a GB10.

## What runs

| | Held to a GB10 |
|---|---|
| `cub::DeviceReduce` | `Sum`, `Min`, `Max`, `ArgMax`, `ReduceByKey` |
| `cub::DeviceSegmentedReduce` | `Sum`, `Reduce` |
| `cub::DeviceScan`, `DeviceSegmentedScan` | `InclusiveSum`, `ExclusiveScan`, `ExclusiveSumByKey`, `InclusiveSegmentedSum` |
| `cub::DeviceRadixSort`, `DeviceMergeSort`, `DeviceSegmentedSort`, `DeviceSegmentedRadixSort` | Keys and pairs, up and down, of 8, 32 and 64 bits, `float` and `double` |
| `cub::DeviceSelect`, `DevicePartition`, `DeviceRunLengthEncode` | `If`, `Flagged`, `FlaggedIf`, `Unique`, `UniqueByKey`, `Encode`, `NonTrivialRuns` |
| `cub::DeviceMerge`, `DeviceTopK`, `DeviceFind`, `DeviceMemcpy` | `MergeKeys`, `MergePairs`, `MaxKeys`, `MinKeys`, `FindIf`, `LowerBound`, `Batched` |
| `cub::DeviceHistogram`, `DeviceAdjacentDifference`, `DeviceTransform`, `DeviceFor` | `HistogramEven`, `HistogramRange`, `SubtractLeftCopy`, `Transform`, `Bulk` |
| In your own kernels | `cub::BlockLoad`, `BlockRadixSort`, `BlockMergeSort`, `BlockScan`, `BlockReduce`, `BlockDiscontinuity`, `BlockAdjacentDifference`, `BlockShuffle`, `BlockExchange`, `BlockHistogram`; `WarpScan`, `WarpReduce`, `WarpExchange` and `WarpMergeSort` for warps of 32, 16, 8 and 4 |
| libcu++ | `cuda::barrier` in a `__shared__` variable, `cuda::memcpy_async`, the functions of `<cuda/warp>`, sums and products of `complex<float>` |
| [CUDA's C++ runtime](../tests/cuda_cxx/README.md) | `cuda::devices` and their attributes, `cuda::stream`, events, `cuda::launch` of functors and `__global__` functions with hierarchies, clusters, shared memory, priorities and `cooperative_launch`, `cuda::device::for_each_canceled_block`, `cuda::make_buffer`, `copy_bytes`, `fill_bytes`, `host_launch`, memory pools of the device, `cuda::cuda_error` |
| [Between threads](../tests/cuda_cxx/README.md) | `cuda::atomic` and `cuda::atomic_ref` of 1 to 16 bytes in every order and scope, `wait` and `notify_all`, `cuda::latch`, `cuda::counting_semaphore`, `cuda::pipeline` |
| Thrust | `sort`, `stable_sort`, `sort_by_key`, `reduce`, `transform_reduce`, `count_if`, scans, `copy_if`, `stable_partition`, `unique`, `set_union`, `set_difference`, `lower_bound`, `gather`, `tabulate`, `minmax_element` |

Other algorithms may run. They have no evidence yet. All 373 public headers of CUB, Thrust and libcu++ in CUDA 13.5 compile.

## What to know

- **Order of the blocks:** scans and all that is made of them wait for earlier blocks. They need `CUDA_EMU_BLOCK_ORDER` as it is by default, and stop with another one.
- **No elements:** some algorithms launch for them too, such as `cub::DeviceFind`. A GB10 answers `cudaErrorInvalidValue`, and so does this.
- **Scans of floating-point numbers** come out with other last bits from run to run on a GB10, from 100,000 elements on. Here they are always the same.
- **A product and a sum in one expression** are rounded twice here, and once with nvcc's default. Write `fmaf` where it matters.
- **Types:** CCCL is told that there are no `__half`, `__nv_bfloat16`, FP8, FP6, FP4 and `__float128`.
- **Mathematical functions in your functors** have the host's bits, unless your source includes `device_math.h` [behind all headers of CCCL](../tests/cccl/algorithms.cu): then they have those of a GB10. CCCL refuses that header in front of its own.
- **`lane_mask::all_active()`** has one `__activemask()` for all its callers, so lanes that call it on both sides of an `if` count as one group, where a GB10 has two. Write `lane_mask{__activemask()}` there.
- **A cooperative launch** by `cuda::launch` has up to 256 blocks and no clusters. Others stop. 
- **Memory pools of the host** (`cuda::pinned_default_memory_pool()`) throw `cuda::cuda_error`, as the emulator's driver has pools of the device only. `cuda::mr::legacy_pinned_memory_resource` works.
- **`cuda::atomic` of 16 bytes** needs `-latomic` for the linker, as the part of it for the host is compiled too.
- **A loop that waits** for another thread can look at a `cuda::atomic` in any way. One that looks with `atomicAdd(p, 0)` or at a `volatile` variable never ends here, because a lane runs on until it waits for others: write a `__nanosleep` in it.
- **The shared memory that a kernel's own variables take** is not known to `cuda::launch`. nvcc counts it against the limit of a block.
- **In a kernel** CUB and Thrust do not launch, as with nvcc without `-rdc=true`.
- **Loads that promise constant memory** (`ld.global.nc`) take any memory here. Without `cccl.h` they need `emu::weights`.
