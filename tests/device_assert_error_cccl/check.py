# SPDX-License-Identifier: Apache-2.0
"""A failed <cuda/std/cassert> assert in a CCCL kernel launched by cuda::launch, against the GB10 capture of gates 2403 and 2409.

check.py CXX LIBRARY CCCL   builds probe/cassert_false.cu with -DFAULT_FALSE from the source tree, runs it on the input of
tests/libcudacxx_cassert, and compares its stderr, stdout, output file and exit status with the GB10.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-w', '-DCUDA_EMU_ENABLE_TEXTURES', '-DCUDA_EMU_ENABLE_HALF_CLASSES', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing',
         '-fno-extern-tls-init', '-ffp-contract=off', '-pthread']
# The function is written by the compiler of the host code: nvcc's front end spells `const unsigned long *`, GCC keeps the typedef,
# `const uint64_t*`. Everything else of the line has to be the GB10's byte for byte.
LINE = re.compile(r'^(probe/cassert_false\.cu:26: )(void Kernel::operator\(\)\(.+\) const)(: block: \[3,0,0\], thread: \[232,0,0\] '
                  r'Assertion `r != 1000` failed\.)$')


def shape(stderr):
    lines = stderr.splitlines()
    if len(lines) != 2:
        return None
    m = LINE.match(lines[0])
    return (m.group(1), m.group(3), lines[1]) if m else None


def agrees(code, stdout, out_bytes, stderr, golden):
    return code == 2 and stdout == '' and out_bytes == 0 and shape(stderr) is not None and shape(stderr) == shape(golden)


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=600, check=True, **more)


def main():
    cxx, library, cccl = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3]
    golden = (HERE / 'gb10.stderr').read_text()
    assert shape(golden), 'the GB10 capture has another shape'
    # The control: a run that keeps the host's abort, as the emulator did before, has to be rejected.
    aborted = 'a: probe/cassert_false.cu:26: void Kernel::operator()(const uint64_t*, uint64_t*) const: Assertion `r != 1000\' failed.\n'
    assert not agrees(-6, '', 0, aborted, golden), 'an abort was not detected'
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / 'probe').mkdir()
        (work / 'probe/cassert_false.cu').write_bytes((HERE / 'probe/cassert_false.cu').read_bytes())
        emu = ROOT / 'emu'
        # No -P: the line markers keep probe/cassert_false.cu:26 in the message, as nvcc has it.
        run(cxx, *FLAGS, '-DFAULT_FALSE', '-include', 'nvcc.h', '-include', 'cccl.h', f'-I{emu}', f'-I{emu / "include"}', '-isystem', cccl,
            '-x', 'c++', '-E', '-DCUDA_EMULATOR_TRANSLATE_PTX', 'probe/cassert_false.cu', '-o', 'fault.in.ii', cwd=work)
        run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', 'fault.in.ii', '-o', 'fault.ii', cwd=work, stdout=subprocess.DEVNULL)
        run(cxx, *FLAGS, f'-I{emu}', f'-I{emu / "include"}', '-O1', '-c', 'fault.ii', '-o', 'fault.o', cwd=work)
        run(cxx, '-pthread', 'fault.o', library, '-ldl', '-latomic', '-o', 'fault', cwd=work)
        run(sys.executable, '-IB', ROOT / 'tests/libcudacxx_cassert/check.py', '--inputs', 'cassert.in', cwd=work)
        done = subprocess.run(['./fault', 'cassert.in', 'fault.out'], cwd=work, capture_output=True, text=True, timeout=300)
        size = (work / 'fault.out').stat().st_size if (work / 'fault.out').exists() else -1
        if not agrees(done.returncode, done.stdout, size, done.stderr, golden):
            raise AssertionError(f'exit {done.returncode}, {size} output bytes\n--- GB10\n{golden}--- emulator\n{done.stdout}{done.stderr}')
    print('the failed CCCL assert gives the GB10 message, cudaErrorAssert at the synchronization and exit 2; an abort is rejected')


if __name__ == '__main__':
    main()
