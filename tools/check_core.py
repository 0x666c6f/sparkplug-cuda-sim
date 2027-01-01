"""Checks that the core stands alone, and that it is exactly the files listed here.

    python3 tools/check_core.py [--package PREFIX]

With --package: that the installed package has the core's headers and licenses, and nothing else."""
import argparse, re, sys
from pathlib import Path

SYSTEM = set('algorithm array bitset chrono condition_variable float.h functional link.h map math.h memory mutex setjmp.h stddef.h stdint.h stdio.h stdlib.h string string.h sys/mman.h sys/stat.h system_error thread type_traits ucontext.h unistd.h unordered_map unordered_set utility vector'.split())
CORE = set("""
    emu/captured_codes.h emu/cuda_device_runtime_api.h emu/device_error_text.cpp
    emu/surface.cpp emu/surface.h emu/include/surface_types.h emu/include/surface_indirect_functions.h
    emu/add_bf16x2.h emu/approx_capture.h emu/approx_ftz.h emu/gb10_approx_ftz.h emu/gb10_math.h emu/e2m1x2.h
    emu/include/cuda_awbarrier.h emu/include/cuda_awbarrier_primitives.h emu/include/cuda_pipeline.h emu/include/cuda_pipeline_primitives.h
    emu/device_names.h emu/gb10_device.h emu/last_error.h
    emu/fp32_pairs.h emu/small_float.h emu/include/cuda_fp4.h emu/include/cuda_fp6.h emu/include/cuda_fp8.h
    emu/api.cpp emu/api.h emu/arith.h emu/atomics.h emu/nv_atomics.h emu/cuda_builtins.h emu/cuda_emu.cpp emu/cuda_emu.h emu/fdiv_rn.h emu/fsub_rn.h
    emu/cache_hints.h emu/fp16_class.h emu/fp16_raw.h
    emu/device_math.h
    emu/include/vector_functions.h emu/include/vector_types.h
    emu/include/nv/target emu/include/cuda/std/__cccl/compiler.h emu/include/cuda/std/__thread/threading_support.h
    emu/include/cuda/std/__cmath/fpclassify.h emu/include/cuda/std/__cmath/traits.h emu/include/cuda/std/__cstdlib/aligned_alloc.h
    emu/cluster.h
    emu/nvcc.h emu/cccl.h emu/include/cudaTypedefs.h emu/include/thrust/system/cuda/detail/core/triple_chevron_launch.h
    emu/include/cuda.h emu/include/cuda_fp16.h emu/include/cuda_core_types.h emu/include/cuda_runtime.h emu/include/cuda_runtime_api.h emu/include/dim3.h emu/include/driver_types.h
    emu/integer.h emu/launch_ex.h emu/mma_exact.h emu/mma_gb10.h emu/mma_int.h emu/mma_s8.h
    emu/mxf4_emu.h emu/ptx_const_ld.h emu/ptx_inline.h emu/ptx_traps.h emu/runtime_core.cpp emu/runtime_state.h emu/shared_races.cpp emu/shared_races.h emu/sqrt_bf16_rn.h emu/tanh_approx.h emu/tensor_inputs.h emu/tensor_sum.h emu/include/cooperative_groups.h
    emu/include/cooperative_groups/details/invoke.h
    emu/cooperative_groups_fp64.cpp emu/include/cooperative_groups/reduce.h emu/include/cooperative_groups/scan.h
    emu/include/cooperative_groups/memcpy_async.h
    emu/include/cooperative_groups/details/operations.h
    emu/approx_unit.h emu/fast_math.h emu/fp16_family.h emu/half.h emu/include/cuda_bf16.h emu/rounding.h emu/round_mode.h
    emu/e4m3x2.h emu/e5m2x2.h emu/ue8m0x2.h
    emu/w25.h
    emu/texture.cpp emu/texture.h emu/texture_tables.inc emu/include/texture_types.h emu/include/channel_descriptor.h emu/include/texture_indirect_functions.h
""".split())  # a new file of the core is added here
LICENSES = {'LICENSE', 'NOTICE', 'BSD-3-Clause-CUTLASS.txt'}
SYSTEM.add('string_view')
SYSTEM.update({'cerrno', 'cfenv', 'charconv'})  # PTX initializer parsing and rounding
CORE |= {'emu/mma_forms.h', 'emu/mma_sync.cpp', 'emu/mma_sync.h'}  # matrix products by their PTX names
CORE |= {'emu/function_parameters.cpp'}  # cudaFuncGetParamInfo for kernels of a loaded library
CORE.add('emu/include/cooperative_groups/details/atomic_update.h')  # group reductions into cuda::atomic and cuda::atomic_ref
CORE.add('emu/include/bits/std_abs.h')  # room for a GB10's abs(float) beside the library's
SYSTEM |= {'bits/c++config.h', 'bits/std_abs.h'}
CORE.add('emu/ptx_generic.h')  # atomics, loads and stores at generic addresses from inline PTX
CORE.add('emu/last_error.h')  # cudaGetLastError and cudaPeekAtLastError
CORE.add('emu/ptx_bits.h')  # integer register operations from inline PTX
CORE.add('emu/ptx_int.h')  # integer arithmetic operations from inline PTX
CORE.add('emu/ptx_sreg.h')  # special-register reads from inline PTX
CORE.add('emu/ptx_mem_order.h')  # memory-ordered ld/st from inline PTX
CORE.add('emu/ptx_cvt_int.h')  # integer-to-integer conversions from inline PTX
CORE.add('emu/ptx_video.h')  # SIMD video instructions from inline PTX
CORE.add('emu/ptx_mov.h')  # scalar mov and vector pack/unpack from inline PTX
CORE.add('emu/ptx_shared_ldst.h')  # shared-memory scalar and vector ld/st from inline PTX
CORE.add('emu/ptx_atom_generic.h')  # plain generic atom/red with cas.b16 (in the file list in #750)
CORE.add('emu/ptx_atom_f64.h')  # global and shared f64 atom/red (in the file list in #763)
CORE.add('emu/ptx_atom_scalar.h')  # plain integer scalar atom/red from inline PTX
CORE.add('emu/ptx_dsmem.h')  # ld, st, atom and red of .shared::cluster (distributed shared memory)
CORE.add('emu/ptx_local_ldst.h')  # plain/.volatile local scalar and vector ld/st from inline PTX
CORE.add('emu/ptx_atom_order.h')  # memory-ordered integer scalar atom/red from inline PTX
CORE.add('emu/ptx_global_ldst.h')  # plain/.volatile global scalar, vector, and 256-bit ld/st from inline PTX
CORE.add('emu/ptx_generic_ldst.h')  # plain/.volatile generic ld/st from inline PTX (in the file list in #734)
CORE.add('emu/ptx_carry.h')  # extended-precision integer carry-chain operations from inline PTX
CORE |= {'emu/ptx_cvt_f64_short.h', 'emu/ptx_cvt_fp32_short.h', 'emu/ptx_cvt_short_cross.h', 'emu/ptx_cvt_short_f64.h', 'emu/ptx_fp32_fp46.h', 'emu/ptx_fp32_fp8.h', 'emu/ptx_fp32_half_pair_rn.h', 'emu/ptx_packed_half_fp46.h', 'emu/ptx_packed_integer.h', 'emu/ptx_s2f6_encode.h'}  # conversions and packed integer arithmetic from inline PTX
CORE |= {'emu/ptx_bf16_fp8.h', 'emu/ptx_cvt_fp6_scaled.h', 'emu/ptx_cvt_fp8_scaled.h', 'emu/ptx_cvt_s2f6_expand_scale.h', 'emu/ptx_cvt_s2f6_scaled.h', 'emu/ptx_fp32_half_pair_rz.h', 'emu/ptx_fp46_half.h', 'emu/ptx_fp8_narrow.h', 'emu/ptx_fp_self.h', 'emu/ptx_packed_bf16_expand.h', 'emu/ptx_s2f6_decode.h', 'emu/ptx_tf32_narrow.h'}  # conversions from inline PTX
CORE |= {'emu/ptx_gb10_smem.h', 'emu/ptx_packed_extrema.h', 'emu/ptx_packed_wrap.h'}  # packed integer arithmetic and special registers from inline PTX
CORE.add('emu/ptx_mixed.h')  # add, sub and fma of FP16 or BF16 operands with an FP32 result from inline PTX
CORE.add('emu/include/mma.h')  # CUDA's warp matrix functions
CORE |= {'emu/block_occupancy.cpp', 'emu/block_occupancy.h'}
CORE |= {'emu/device_runtime.cpp', 'emu/include/cuda_device_runtime_api.h'}  # the device-side launch, as far as it goes
CORE |= {'emu/last_error.cpp', 'emu/device_queries.cpp'}  # cudaGetLastError, cudaPeekAtLastError, cudaDeviceGetAttribute and cudaGetDeviceProperties
CORE.add('emu/launch_memory.cpp')  # `extern __shared__` arrays
CORE.add('emu/mma_rows.h')  # ldmatrix, stmatrix and movmatrix
CORE.add('emu/ptx_tensor.h')  # the same from inline PTX
CORE |= {'emu/bulk.h', 'emu/ptx_bulk.h', 'emu/ptx_tile.h'}  # bulk copies, tiles of tensors and the transactions of an mbarrier
CORE |= {f'emu/include/cuda/__{x}.h' for x in ('driver/driver_api', 'functional/for_each_canceled', 'launch/launch', 'memcpy_async/group_traits')}  # libcu++'s C++ runtime
CORE.add('emu/include/cuda_tile.h')  # CUDA Tile C++
CORE.add('emu/ptx_texture.h')  # tex and tld4 from inline PTX
CORE.add('emu/ptx_surface.h')  # suld.b and sust.b from inline PTX
CORE.add('emu/include/cuda/ptx')  # the functions of <cuda/ptx>, from CUDA's own header
SYSTEM |= {'concepts', 'limits', 'tuple'}  # of cuda_tile.h
CORE |= {'emu/ptx_wmma.h', 'emu/wmma_tile.h'}  # wmma.load, wmma.store and wmma.mma from inline PTX
SYSTEM.add('time.h')  # clock_t, for clock()
CORE |= {'emu/include/cuda/__ptx/instructions/get_sreg.h', 'emu/include/cuda/__warp/lane_mask.h'}  # cuda::device::lane_mask
SYSTEM.add('unwind.h')  # _Unwind_Backtrace, for lane_mask::all_active() call-site grouping
SYSTEM.add('dlfcn.h')  # dlopen and dlsym, before driver_api.h of libcu++ gets the emulator's
SYSTEM.add('new')  # std::bad_alloc when storing compiler launch configurations
SYSTEM.update({'cxxabi.h', 'fcntl.h'})  # the names and sizes of `__shared__` variables, from the program's symbol table
SYSTEM.update({'pthread.h', 'sched.h', 'semaphore.h'})  # those of libcu++'s threading_support.h, before the emulator gives sched_yield another meaning


def includes(root):
    """Every include of the core ends in the core or in the C and C++ libraries."""
    emu, wrong = root / 'emu', []
    for f in sorted(p for p in emu.rglob('*') if p.is_file()):
        for line in re.findall(r'^\s*#\s*include\s+(.+?)\s*(?:/[/*].*)?$', f.read_text(), re.M):
            name = line[1:-1]
            places = [emu, emu / 'include'] + ([f.parent] if line[0] == '"' else [])
            inside = any((p / name).is_file() and (p / name).resolve().is_relative_to(emu.resolve()) for p in places)
            if not (inside or line[0] == '<' and name in SYSTEM):
                wrong.append(f'{f.relative_to(root)} includes {line}, which is not of the core')
    cmake = '\n'.join(l.split('#')[0] for l in (root / 'CMakeLists.txt').read_text().splitlines())
    for word in ('adapters', 'FetchContent', 'ExternalProject', 'find_package', 'find_library', 'add_subdirectory'):
        if word in cmake:
            wrong.append(f'CMakeLists.txt names {word}: the core builds from its own files alone')
    return wrong


def roster(root):
    """The core is the files of CORE, and the license texts are there."""
    here = {str(p.relative_to(root)) for p in (root / 'emu').rglob('*') if p.is_file()}
    wrong = [f'{name} is missing from the core' for name in sorted(CORE - here)]
    wrong += [f'{name} is not listed in tools/check_core.py' for name in sorted(here - CORE)]
    for name, words in (('LICENSE', 'Apache License'), ('NOTICE', 'CUTLASS'),
                        ('LICENSES/BSD-3-Clause-CUTLASS.txt', 'Redistribution and use in source and binary forms')):
        if words not in text(root / name):
            wrong.append(f'{name} is missing or lacks "{words}"')
    return wrong


def package(root, prefix):
    want = {f'include/cuda-emulator/{f.relative_to(root / "emu")}': f for f in (root / 'emu').rglob('*') if f.is_file() and (f.suffix == '.h' or f.name in ('target', 'ptx'))}
    want.update({f'share/licenses/cuda-emulator/{n}': root / ('LICENSES' if n.startswith('BSD') else '') / n for n in LICENSES})
    have = {str(f.relative_to(prefix)): f for f in prefix.rglob('*') if f.is_file()}
    wrong = [f'the package lacks {n}' for n in sorted(want.keys() - have.keys())]
    wrong += [f'the package has another {n}' for n in sorted(want.keys() & have.keys()) if want[n].read_bytes() != have[n].read_bytes()]
    built = re.compile(r'lib[^/]*(/[^/]+)?/(libcuda_emulator_(sim|races|device_error_text)\.a|cmake/cuda_emulator/cuda_emulator-[a-z-]+\.cmake)')
    return wrong + [f'the package has {n}, which is not of the core' for n in sorted(have.keys() - want.keys()) if not built.fullmatch(n)]


def text(p):
    return p.read_text() if p.is_file() else ''


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    a.add_argument('--package', type=Path)
    a = a.parse_args(argv)
    wrong = includes(a.root) + roster(a.root) + (package(a.root, a.package) if a.package else [])
    print('\n'.join(wrong) or 'the core stands alone and has the listed files')
    return 1 if wrong else 0


if __name__ == '__main__':
    sys.exit(main())
