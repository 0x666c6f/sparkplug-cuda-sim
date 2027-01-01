# Inline PTX on a GB10

[The translator](../tools/inline_ptx.py) takes preprocessed CUDA C++ with GNU inline assembly.
It lowers all 40 instruction spellings found in the [pinned production source](https://github.com/0x666c6f/sparkplug/tree/36832d679773cdb85e6f9bcddbc2922b0dd5898e/crates/sparkplug-cuda/kernels).
The 40 spellings correspond to 30 groups in
the production census, which groups several cache modifiers together and stops at uppercase
letters. No CUDA intrinsic name, API number or launch ABI changes.

See [floating min and max](PTX_EXTREMA.md) for the additional scalar, packed and ternary forms.
[Register groups and selection](PTX_PICK.md) covers integer comparisons, packed choices, register moves and shuffle assembly.
[Integer bit operations](PTX_BITS.md) covers field limits, offsets, shifts, permutations, truth tables and packed dot products.
[CTA barrier states](PTX_MBARRIER.md) lists the supported private arrival tokens, waits and copy completion forms.

## Using the pass

Include `ptx_traps.h` **after** the host and emulator headers and **before** the code that uses
inline PTX. It can be in a test harness that includes unchanged device code. Without the switch,
all combinations of `asm`, `__asm` or `__asm__` with no qualifier, `volatile`, `__volatile`
or `__volatile__` stop at use, showing the statement before evaluating its operands.
The keyword aliases are for GNU inline syntax. A variable qualifier such as `volatile int x`
is unaffected. Other assembly syntax (for instance `asm goto`) is outside the subset.
With the switch, the header
inserts a marker that fails C++ compilation if the pass is skipped. Use GNU C++17 and Python 3.
Here is the complete CPU replay from the source tree.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target cuda_emulator_sim hosttest_smoke
ctest --test-dir build -R 'inline_ptx|plain_ptx|volatile_ptx' --output-on-failure
```

### `<cuda/ptx>` of CUDA

The functions of `cuda::ptx` work from CUDA's own header, which has a statement of PTX in each. Put the toolkit's `include/cccl` behind the emulator's `include`, and [nvcc.h](CUDA_SCOPE.md#unchanged-source) in front of the source:

```sh
g++ $flags -include nvcc.h -Iemu -Iemu/include -isystem /usr/local/cuda-13.5/include/cccl -x c++ -E -P -DCUDA_EMULATOR_TRANSLATE_PTX kernel.cu -o "$work/input.ii"
python3 -IB tools/inline_ptx.py "$work/input.ii" -o "$work/lowered.ii"
```

`ptx_traps.h` is only for `asm` of your own, and then comes after `<cuda/ptx>`. Without the translation the header is empty, so a call does not compile.

| Of the header's functions | What there is |
|---|---|
| `cp_async_bulk`, `cp_reduce_async_bulk`, both of tensors, `tensormap_replace`, `st_async`, `red_async`, `mbarrier`, `fence_proxy` | [As a GB10 has them](PTX_BULK.md) |
| `ld`, `st`, `ldmatrix`, `stmatrix`, `prefetch`, `fence`, `barrier_cluster`, `elect_sync`, `exit`, `getctarank`, `get_sreg` | All but the registers of `smid`, `warpid`, `gridid`, `globaltimer`, `total_smem_size`, `aggr_smem_size` and `current_graph_exec` |
| `bfind`, `bmsk`, `prmt`, `shl`, `shr` | [As a GB10 has them](PTX_BITS.md) |
| `clusterlaunchcontrol` | The next cluster in the order of the launch that has not started never does, and the caller gets its first block. A cluster can so take all of the work, more than on a GB10. Not in a launch with a preferred cluster dimension |
| `multimem`, `fabric` | Not there. They need several GPUs |
| `tcgen05`, `cta_group`, `gather4` with a multicast, `scatter4`, overrides | Not there, as on an `sm_121a` |

Of the 1,170 statements of the header that `ptxas` 13.5 takes for an `sm_121a`, the translator has 672 (`cuda_ptx_statements` counts them). Of the 498 it refuses, 497 are `multimem` and `fabric` statements, which need several GPUs; the other is `cp.async.mbarrier.arrive.noinc`, which needs SIMT's scheduler credit model. [Their list and the replay against a GB10](../tests/cuda_ptx/README.md). `<cuda/tma>` needs DLPack, which the toolkit does not have, and was not tried.

### One file

To translate one file directly, keep the same compile options for preprocessing and compilation.
Use a fresh output directory and stop if a command fails.

```sh
set -e
work=$(mktemp -d)
flags="-std=c++17 -O3 -U_FORTIFY_SOURCE -fno-strict-aliasing -fno-extern-tls-init -ffp-contract=off -pthread"
g++ $flags -Iemu -Iemu/include -x c++ -E -P -DCUDA_EMULATOR_TRANSLATE_PTX \
    tests/inline_ptx/replay.cu -o "$work/input.ii"
python3 -IB tools/inline_ptx.py "$work/input.ii" -o "$work/lowered.ii" --report "$work/ops.json"
g++ $flags "$work/lowered.ii" build/libcuda_emulator_sim.a -o "$work/replay"
(cd "$work" && ./replay && sha256sum *.in *.out)
(cd "$work" && for op in ex2 rcp rsqrt; do ./replay "$op"; done)
(cd "$work" && sha256sum ex2 rcp rsqrt)
```

The three `.approx.ftz.f32` forms use the
[GB10 integer approximation unit](../emu/approx_unit.h) on raw register bits.
No runtime data file, host math library or GPU is needed.

The compiler expands macros and selects architecture guards first. The pass reads C++ tokens
after the marker, checks each whole PTX template, and leaves each C++ operand for the compiler.
It binds output lvalues and snapshots input register bits once, executes instructions in order,
then writes outputs. A repeated placeholder reads the same register. Volatile outputs are consumed
even if dead, and a `"memory"` clobber adds compiler barriers. The supported syntax includes
adjacent strings, braced `.reg` locals (also typed ones such as `.u8` and `.s32`, and predicates),
`@p` and `@!p` before one instruction, numbered `%0` operands, `h/r/l/f/d/q` registers,
`=` and `+` outputs, and `"n"` immediate waits. Addresses use 64-bit generic pointers and
32-bit shared addresses from `__cvta_generic_to_shared`. No C++ expression is evaluated by Python.

Unknown instructions, unimplemented modifiers, invalid register flow, unset predicates, labels and
unsupported operand shapes stop the **entire statement** before any operand is evaluated.
`--strict` rejects such a unit at translation, including unreachable code. A malformed C++
interface, unsupported constraint or missing marker is a translation error. The compiler checks
expression types, register widths and immediate bounds. `--report` lists static occurrences,
including inline helpers that might never execute. Only marked asm is in scope. This pass does
not translate host launch syntax, implement CUDA scheduling, parse external PTX modules, or
make arbitrary host pointers safe. It rejects a global load or nonempty copy source
inside the current registered shared allocation.

See also the [269 global cache load and store opcodes](PTX_CACHE.md) emitted for the CUDA memory intrinsics. The same cache operators and `.nc` on global accesses in every type ptxas 13.5 takes: [cache-operator types](PTX_CACHE_TYPES.md).

See [explicit arithmetic](PTX_ARITHMETIC.md) for the underflow experiment and the 20 partial FP64 forms.

Eviction priorities, cache policies and prefetch sizes on every type of global load and store: [hinted global accesses](PTX_GLOBAL_HINTS.md). See [block synchronization and asynchronous transfers](PTX_CONTROL.md) for full-block votes, waits, predicated copies and policy-qualified loads.

## Hardware evidence by instruction

The column numbers below are zero-based raw 32-bit words in the output of
[replay.cu](../tests/inline_ptx/replay.cu). Each exact mnemonic appears in the source.
`S` is 1,048,576 scalar cases of 7 words. `T` is 2,048 warp tiles of 32 lanes and 24 words
per lane. `M` is 2,048 lanes of 71 words. The [runtime](../emu/ptx_inline.h) uses the existing
emulator operations and checks. Abbreviations in the table expand only to the listed forms.

| Instruction | Operation | Evidence |
|---|---|---|
| `cvt.rn.f16x2.f32` | Two `half_rn` calls, first source high | S0, swapped operands must fail |
| `cvt.rn.bf16x2.f32` | `bf16x2_rn` | S1, reversed placeholders |
| `add.rn.bf16x2` | `add_rn_bf16x2` | S2, every BF16 code against its negation and seeded pairs |
| `cvt.u8.u32`, `cvt.rn.f16x2.e2m1x2` | Truncate into a local byte, expand both nibbles | S3, all 256 pairs |
| `cvt.rn.f16x2.e4m3x2` | `cvt_rn_f16x2_e4m3x2` | S4, all 65,536 pairs |
| `cvt.rn.satfinite.e4m3x2.f32` | `cvt_rn_satfinite_e4m3x2_f32` on the raw input bits | S5 and production quantization |
| `cvt.u32.u16` | Zero extend a halfword | S5 and S6, all 65,536 codes |
| `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` | `mma_fp16` | T0–3, in-place accumulator |
| `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` | `mma_k16<8, 7>` | T4–7, repeated zero input, also accumulated in production |
| `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0` | `mma_gb10::e4m3<>`, selectors `{0,0}` only | T8–11 |
| `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` | `mma_s8` | T12–15 |
| `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` | `mma_u8s8` | T16–19 |
| `mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32` | `mma_u4s4` | T20–23 |
| `createpolicy.fractional`, `createpolicy.range{,.global}` with every primary and secondary priority, `createpolicy.cvt.L2.b64` | The GB10's word for every operand; loads take only words createpolicy makes. See [cache policies](PTX_CREATEPOLICY.md) | M0–3, `tests/ptx_createpolicy`, invalid policy control |
| `ld.global.u32` | Aligned scalar read | M4 |
| `ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.{b32,b64,v4.u32}` | Check policy and full registered weight range before load | M5–11 |
| `ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32` | Checked policy, 16-byte read | M12–15 |
| `ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.b32` | Registered, 32-byte aligned load | M16–23 |
| `ld.global.L1::no_allocate.L2::cache_hint.v4.u32` | Checked policy, 16-byte read | M24–27 |
| `ld.global.nc.L1::no_allocate.L2::256B.{b32,b64,v4.u32}` | Same read-only range check without a policy input | M28–34 |
| `ld.global.L1::no_allocate.L2::256B.v4.u32` | Aligned 16-byte read | M35–38 |
| `cp.async.ca.shared.global` | Queue 4, 8 or 16 bytes, optionally zero the suffix in the same group | M43–46, M65–70, every source length |
| `cp.async.cg.shared.global` | Queue 16 bytes with optional source size | M39–42 and M61–64 |
| `cp.async.cg.shared.global.L2::cache_hint` | Same with checked policy | M47–54, both full and partial |
| `cp.async.commit_group`, `cp.async.wait_group` | `copies_commit`, `copies_wait<N>` with an immediate, 63 for a larger one as in ptxas | M39–54 and M61–70, two groups, waits 1 and 0 |
| `atom` and `red` with an order or a scope, `ld` and `st` plain, `.volatile`, `.mmio` or with an order, all at generic addresses | [All 2,242 names](../tests/ptx_generic/README.md) that `ptxas` takes for an `sm_121a`: one word of any type, 128 bits too | All of them on 256 pairs of numbers in both memories |
| `membar.cta`, `membar.gl`, `membar.sys` | `fence` | In `cuda::atomic`, no numbers |
| `ldmatrix.sync.aligned.m8n8.x2.shared.b16`, `ldmatrix.sync.aligned.m8n8.x4.shared.b16` | `ldmatrix_x2`, `ldmatrix_x4` with 16 and 32 supplying lanes | M55–56 and M57–60, permuted rows |
| `prefetch.global.L2` | Host prefetch, no architectural result | Issued in M and production, no latency or residency claim |
| `griddepcontrol.wait`, `griddepcontrol.launch_dependents` | Compiler barriers within a serial `run_grid` launch | Issued in M and production. No overlapping grids or detection of missing dependencies |
| `ex2.approx.ftz.f32`, `rcp.approx.ftz.f32`, `rsqrt.approx.ftz.f32` | `approx_unit::ex2`, `rcp`, `rsqrt` on raw register bits | Three independent captures with 1,048,576 words each from the first S column. |

All other matrix products, `ldmatrix`, `stmatrix` and `movmatrix` of an `sm_121a` are taken too: see [their replay and limits](../tests/ptx_tensor/README.md).

### Warp matrices

`wmma.load`, `wmma.store` and `wmma.mma` work with each shape, type and layout that `ptxas` 13.5 takes for an `sm_121a`: the 138 products, FP64 with all four roundings, and 122 loads and stores in global, shared or generic memory. The words after `.aligned` stand in any order.
The fragments have the registers of a GB10, the same as those of [`<mma.h>`](CUDA_SCOPE.md#warp-matrix-functions). [Their replay](../tests/ptx_wmma/README.md).

- **The address** must be a multiple of the bytes that a lane gets, and the stride of 16 bytes, or of the lane's bytes where they are fewer. Without a stride the lines follow each other. Anything else stops, and so do lanes of a warp with different addresses.
- **`wmma` with factors of two types**, as `s8` and `u8`, is refused, as by `ptxas`.

### Small instructions of memory

| Instruction | What it does here |
|---|---|
| `st.bulk`, `.weak`, `.shared::cta` or generic | Zeros in shared memory. The address and the size are multiples of 8, or it stops |
| `discard.L2` | The 128 bytes have no value until the next write: 0xA5 is there |
| `applypriority.L2::evict_normal` | Checks the address. There is no cache |
| `tensormap.replace.tile` with `.alloc_small`, `.alloc_large` or `.alloc_same`, `tensormap.query.alloc_class_large` | [The allocation class of a tensor map](PTX_BULK.md) |

And with `CUDA_EMU_ENABLE_TEXTURES` for the whole build, reads of texture objects:

### Texture reads

| | What is there |
|---|---|
| `tex`, `tex.base`, `tex.level`, `tex.grad` | `.1d`, `.2d`, `.3d`, `.a1d`, `.a2d`, `.cube` and `.acube` with `.f32` coordinates, and `.1d` with `.s32` for linear memory |
| `tld4` | Each component of `.2d` |
| Types | `.v4.u32`, `.v4.s32` and `.v4.f32` give the same words. `.v4.f16` and `.v2.f16x2` round each word, taken as FP32, to nearest even |
| The predicate <code>&#124;p</code> | Always true: no array here is sparse |
| A value to compare with | Read and without effect, as on a GB10 for arrays of colors. Not with `.grad` |

The words are [those of a GB10](../tests/ptx_texture/README.md), as in [C++](CUDA_SCOPE.md#opt-in-texture-objects). Refused by name: offsets, `.s32` coordinates of arrays, samplers of their own, `tld4` of layers and cubes, `txq`, and `.2dms`.

### Surface reads and writes

`suld.b` and `sust.b` work on the objects of [`emu::Surface`](CUDA_SCOPE.md#surface-object-access), without a switch: `.1d`, `.2d`, `.3d`, `.a1d` and `.a2d`, one, two or four numbers of 8 to 64 bits up to 16 bytes, with `.trap`, `.clamp` and `.zero`. Those are 330 names, and each
moves [the bytes that a GB10 moves](../tests/ptx_surface/README.md). x counts bytes. A number of 8 bits may be in a register of 16 or 32 bits, and a read leaves 0 above it.

These stop: `.a2d` on a cubemap, which `emu::Surface` has as a type of its own, and a name with another number of bytes than an element of the surface has. Refused by name: cache operators (`suld.b.2d.ca`), `sust.p`, `sured.p`, and `suq`. `emu::Surface` keeps no format.

`sured.b` works too, all 117 spellings that `ptxas` takes: `.add` of `.u32`, `.s32` and `.u64`, `.min` and `.max` of `.u32`, `.s32`, `.u64` and `.s64`, `.and` and `.or` of `.b32`, on
`.1d`, `.2d` and `.3d`, with `.trap`, `.clamp` and `.zero`. Each is one atomic step on the element at byte x, with [the bytes that a GB10 has after it](../tests/ptx_surface_reduce/README.md):
outside, `.zero` changes nothing and `.clamp` takes the element at the edge of each axis; an x that is no multiple of the size of the value stops, where a GB10 ends with error 716.
The element must be as wide as the value. A GB10 also takes a 32-bit part of a wider element, and does nothing on elements of 1 or 2 bytes; both stop here.

`suq.width`, `suq.height` and `suq.depth` answer as on a GB10 ([tests/ptx_surface_query](../tests/ptx_surface_query/README.md)). The other four `suq` stay refused: ptxas takes them, and a GB10 does not load a kernel with one of them (801).

Taken without a switch are `cp.async.bulk`, `cp.async.bulk.tensor`, both as reductions, `tensormap`, `st.async`, `red.async` and `mbarrier` with transactions: see [bulk copies and tiles of tensors](PTX_BULK.md).

Global pointers must refer to valid objects. The pass checks alignment and null addresses for loads,
and checks the entire range of `.nc` loads against `emu::weights`. Shared rows and copies must lie
inside the registered dynamic shared region. A partial copy cannot read past the declared source
length. Its zero tail becomes visible at the same group wait. Existing launch, warp participation,
and race-check restrictions still apply. The test makes no assertion about partially completed
copies before the wait.

See [precision conversions](PTX_CONVERT.md) for the additional 236 spellings and the FP64 to FP32 boundary.

See [the GB10 approximation tests](PTX_APPROX.md) for the complete root sweeps and the measured integer polynomial.

## Very small products

The arithmetic of the BF16 and scaled E4M3 instructions needs a lower bound
on the alignment grid. A sweep found the following behavior for these two shapes
on GB10. Let `top` be the greatest unbiased exponent of the nonzero addends,
using the sum of factor and scale exponents for a product before normalization.
Cut the magnitude of each addend at 2^`max(top - 25, -158)` before addition.
Cut the sum toward zero to FP32 and return positive zero whenever no bits remain.
A nonzero accumulator already has exponent at least -126 and can only need the
zero-sign rule. For zero C and all product exponents below -133, even 32 products
sum to less than `32 * 4 * 2^-134`, below the smallest normal FP32. The translated
instructions delegate directly to the warp operations, which implement this
rule in [the tensor sum](../emu/tensor_sum.h).

The [holdout](../tests/inline_ptx/tiny.cu) has 16,384 tiles with 4,194,304
raw output words. It includes a single power of two, a second signed power near
the cancellation boundary, all 509 finite scale sums, signed zero, nonzero
accumulators, subnormal factors and mixed tiles. The original implementation
missed 161,009 E4M3 and 63,521 BF16 words. An independent integer sum on these
same inputs missed 2,274 words with a floor at -159, 2,438 at -157, and 43,108
when retaining the sign of a negative sum smaller than the least subnormal.
The rule above and the translated replay both matched every word. These are
observations for the specified forms, not an assertion about other tensor shapes.

See [masked warp instructions](PTX_WARP.md) for shuffles, votes, comparisons, reductions and lane registers.

See [floating atomic additions](PTX_ATOMIC_ADD.md) for per-component updates and exhaustive short-format tests.

See [address spaces](PTX_ADDRESS.md) for object bindings and cluster address forms.
[Relaxed memory operands](PTX_RELAXED.md) covers atomic operations, reductions, loads and stores in CUDA templates.

## Reproducing the evidence

`inline_ptx_underflow` compares the additional input and output digests for this holdout.

`inline_ptx_gb10` compares three input and six output SHA-256 digests in
[gb10.json](../tests/inline_ptx/gb10.json). It then swaps the inputs of the FP16 pack in the
preprocessed source, recompiles and requires only the scalar output digest to change.
[The spelling probe](../tests/inline_ptx/aliases.cu) tests all 12 combinations on
every 16-bit input. Each statement converts a different permutation of the inputs
and increments two distinct counters, once in the output expression and once in
the input. On a GB10, CUDA 13.5.79 with `-std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a`
and each of `-Xptxas=-O0` and `-Xptxas=-O3` produced identical `aliases.out`.
The 65,536 rows each have 12 zero extensions and two evaluation counts.
[The check](../tests/inline_ptx/check.py) pins the source and result digests.
It also requires 24 named stops on an unknown opcode before the input can run.
The spelling variants add no CUDA instructions to the coverage total.

`inline_ptx_fail_closed` exercises the default traps, malformed templates, strict mode,
out-of-bounds copies, invalid policies, local registers and ignored row addresses.
Scalar inputs sweep all upper halfwords of a float crossed with eight low-word boundaries,
then seeded random words. The tests include both zeros, signed subnormals, infinities, finite
saturation, rounding ties and NaN bits. Tensor inputs include uniform and sparse special tiles,
finite fragments and random words. A digest covers every byte, including NaN signs and payloads.

The optional `inline_ptx_production` test takes an **existing** copy of the pinned
`crates/sparkplug-cuda` directory. Set `CUDA_EMULATOR_PTX_FIXTURE` to its absolute path on
the CMake command line. The [extractor](../tests/inline_ptx/production.py) verifies the files,
selects byte-exact device definitions and checks their combined digest. Both compilers use those
same definitions, including the original assembly. The harness replaces host launchers only.
It runs `k_linear_gate_bf16`, `k_fp8_quant`, `k_router_gate<8,6>`, `k_router_gate<3,12>`,
`k_router_gate<1,12>` and `k_router_gate_rows`. The router shapes must agree independently.
This is four kernel bodies, six instantiations and 39,308 output words, in addition to the
9,058,304 words in S, T and M and 3,145,728 words from the three approximate instructions.
It does not exercise every production kernel. Coverage of the inline instructions does not
give the host math library CUDA semantics. For example, a separate sweep of `clamp_tanh`
on an Arm host exposed 126 signaling BF16 NaNs per scale for which the C++ `fmaxf(x, 0)`
path preserved a quieted NaN instead of returning the device's positive zero. That helper
is outside the four-kernel parity result.
The same option enables [five more kernel definitions and a device helper sweep](PTX_KERNELS.md).
It also enables [the intact router translation unit and all four global kernels](PTX_UNITS.md).
These tests combine `device_math.h` with the inline pass and reproduce the GB10 results for
all 1,260 previously divergent `clamp_tanh` outputs. They compare 11,758,244 output words
including inactive values and guards and detect two injected instruction errors.

To rebuild the device probes with CUDA 13.5, set `crate` to that same directory. The explicit
code target avoids generating a generic compute pass without the architecture-specific features.

```sh
set -e
d=$(mktemp -d)
t=tests/inline_ptx
python3 -IB "$t/production.py" "$crate" "$d"
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo "$t/tiny.cu" -o "$d/tiny"
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo "$t/replay.cu" -o "$d/probe"
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo \
    -I"$crate/kernels" -I"$crate/include" -I"$d" "$t/production.cu" -o "$d/prod"
```

Run the following as a single correctness job on the GB10, with `d` pointing at that directory.

```sh
set -e
cd "$d"
./prod
./tiny
./probe
for name in ex2 rcp rsqrt; do ./probe "$name"; done
sha256sum *.in *.out ex2 rcp rsqrt
```

See [128-bit atomics](PTX_ATOMIC.md) for the register interface and ordering checks.

Reference semantics are in NVIDIA's [Inline PTX Assembly guide](https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html)
and [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html). The source of
hardware-specific values is the measured device output.
