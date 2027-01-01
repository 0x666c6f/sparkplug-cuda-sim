# SPDX-License-Identifier: Apache-2.0
"""CUB and Thrust of a CUDA toolkit on the emulator against a GB10. README.md says what each part holds.

check.py replay|faults|stops CXX OPT LIBRARY CCCL
check.py digests FOLDER    gb10.txt from what the programs of part 0 to 12 printed there"""
import os
import resource
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-w', '-DCUDA_EMU_ENABLE_TEXTURES', '-DCUDA_EMU_ENABLE_HALF_CLASSES', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off',
         '-pthread']


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=400, **more)


def build(work, part, changes=(), source=HERE / 'algorithms.cu'):
    """A program of `source`, by the steps of docs/CCCL.md. `changes` are of the emulator, which is copied for them."""
    cxx, opt, library, cccl = sys.argv[2:]
    root = ROOT
    work.mkdir()
    if changes:
        root = work / 'changed'
        shutil.copytree(ROOT / 'emu', root / 'emu')
        shutil.copytree(ROOT / 'tools', root / 'tools')
        for file, old, new in changes:
            text = (root / file).read_text()
            assert text.count(old) == 1, (file, old, text.count(old))
            (root / file).write_text(text.replace(old, new))
    emu = [f'-I{root / "emu"}', f'-I{root / "emu/include"}']
    run(cxx, *FLAGS, *emu, '-include', 'nvcc.h', '-include', 'cccl.h', '-isystem', cccl, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', f'-DCCCL_PART={part}',
        '-DCUDA_EMU_MARK_CONSTANTS', source, '-o', work / 'in.ii', check=True)
    run(sys.executable, '-IB', root / 'tools/constant_memory.py', work / 'in.ii', '-o', work / 'marked.ii', check=True)
    run(sys.executable, '-IB', root / 'tools/inline_ptx.py', work / 'marked.ii', '-o', work / 'out.ii', check=True, stdout=subprocess.DEVNULL)
    run(cxx, *FLAGS, *emu, f'-O{opt}', '-c', work / 'out.ii', '-o', work / 'one.o', check=True)
    names = run(sys.executable, '-IB', root / 'tools/shared_memory.py', work / 'one.o', stdout=subprocess.PIPE, text=True, check=True).stdout.split()
    run(cxx, '-pthread', *names, work / 'one.o', Path(library).resolve(), '-ldl', '-latomic', '-o', work / 'program', check=True)
    return work / 'program'


def recorded():
    parts = {}
    for line in (HERE / 'gb10.txt').read_text().splitlines():
        if line[0] != '#':
            part, case = line.split(' ', 1)
            parts.setdefault(int(part), []).append(case)
    return parts


def replay(work):
    want = recorded()

    def one(part):
        got = run(build(work / str(part), part), stdout=subprocess.PIPE, text=True, check=True).stdout.splitlines()
        assert len(got) == len(want[part]), (part, len(got))
        return [b for a, b in zip(want[part], got) if a != b]
    with ThreadPoolExecutor(3) as pool:
        wrong = [line for lines in pool.map(one, want) for line in lines]
    assert not wrong, wrong
    print(f'{sum(map(len, want.values()))} cases with the bytes of a GB10')


FAULTS = {  # changes of the emulator, the part that notices, and cases that must differ
    'one processor that runs one block': ((('emu/device_names.h', '{ return emu::rt::record_error(cudaError_t(emu::gb10::get_attribute(value, attribute, device))); }',
                                            '{ if (attribute == cudaDevAttrMultiProcessorCount) return *value = 1, cudaSuccess; return emu::rt::record_error(cudaError_t(emu::gb10::get_attribute(value, attribute, device))); }'),
                                           ('emu/device_names.h', '*blocks = emu::occupancy::active(reinterpret_cast<const void*>(kernel), threads, bytes);', '*blocks = 1;')),
                                          2, {'sum float 70001'}),
    'a predicate the other way': ((('tools/inline_ptx.py', "f'if ({guard[1]}{truth}) {{'", "f'if (!({guard[1]}{truth})) {{'"),), 0, {'radix keys int 70001', 'radix keys float 4096'}),
    'a shuffle that misses the last thread': ((('emu/ptx_inline.h', 'from >= limit : from <= limit;', 'from >= limit : from < limit;'),), 2, {'sum float 4096', 'segments int 4096'}),
}


def faults(work):
    want = recorded()
    for i, (what, (changes, part, cases)) in enumerate(FAULTS.items()):
        done = run(build(work / str(i), part, changes), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        got = set(done.stdout.splitlines())
        differ = {line.rsplit(' ', 1)[0] for line in want[part] if line not in got}
        assert cases <= differ, (what, differ)
        print(f'{what}: {len(differ)} of {len(want[part])} cases differ')


def stops(work):
    done = run(build(work / 'scan', 3), capture_output=True, text=True, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': 'descending'})
    assert done.returncode == -6 and 'CUB needs the blocks in their own order' in done.stderr, done
    cxx, _, _, cccl = sys.argv[2:]
    for flags, words in ((['-include', 'nvcc.h', '-include', 'cccl.h'], 'build all files with'), (FLAGS + ['-include', 'cccl.h'], 'cccl.h comes behind nvcc.h')):
        done = run(cxx, *flags, f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}', '-isystem', cccl, '-fsyntax-only', '-x', 'c++', '/dev/null', capture_output=True, text=True)
        assert done.returncode and words in done.stderr, done.stderr
    print('a scan with the blocks in another order, and two wrong builds stop')


if __name__ == '__main__':
    if sys.argv[1] == 'digests':
        for part in range(13):
            for line in (Path(sys.argv[2]) / str(part)).read_text().splitlines():
                print(part, line)
    else:
        # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
        resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
        with tempfile.TemporaryDirectory(prefix='cccl-') as folder:
            {'replay': replay, 'faults': faults, 'stops': stops}[sys.argv[1]](Path(folder))
