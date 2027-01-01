# SPDX-License-Identifier: Apache-2.0
"""A kernel that calls libcu++, built by the steps of docs/CCCL.md and held to the GB10 answers of its folder.

libcudacxx_replay.py replay FOLDER SOURCE CXX OPT LIBRARY CCCL                 the answers of SOURCE have to be those of the GB10
libcudacxx_replay.py faults FOLDER SOURCE CXX OPT LIBRARY CCCL FLAG...        each program with -DFLAG has to miss them
libcudacxx_replay.py installed FOLDER SOURCE CXX OPT BUILD CONFIG CCCL        as replay, from the package of a build that was moved

FOLDER has check.py: `check.py --inputs IN` writes the inputs, the program reads IN and writes OUT, and `check.py OUT` exits with 0
only for the answers of the GB10 in gb10.txt."""
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ['-std=c++17', '-w', '-DCUDA_EMU_ENABLE_TEXTURES', '-DCUDA_EMU_ENABLE_HALF_CLASSES', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread']


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=600, **more)


def answers(at, folder, source, cxx, opt, emu, library, cccl, *defines):
    """The exit status of check.py for the answers of one program, and its last line."""
    must = dict(check=True)
    run(cxx, *FLAGS, *defines, '-include', 'nvcc.h', '-include', 'cccl.h', f'-I{emu}', f'-I{emu / "include"}', '-isystem', cccl, '-x', 'c++', '-E', '-P',
        '-DCUDA_EMULATOR_TRANSLATE_PTX', '-DCUDA_EMU_MARK_CONSTANTS', folder / source, '-o', f'{at}.in.ii', **must)
    run(sys.executable, '-IB', ROOT / 'tools/constant_memory.py', f'{at}.in.ii', '-o', f'{at}.marked.ii', **must)   # __constant__ variables, as docs/CCCL.md
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', f'{at}.marked.ii', '-o', f'{at}.ii', stdout=subprocess.DEVNULL, **must)
    run(cxx, *FLAGS, f'-I{emu}', f'-I{emu / "include"}', f'-O{opt}', '-c', f'{at}.ii', '-o', f'{at}.o', **must)
    run(cxx, '-pthread', f'{at}.o', library, '-ldl', '-latomic', '-o', at, **must)
    run(sys.executable, '-IB', folder / 'check.py', '--inputs', f'{at}.in', **must)
    run(at, f'{at}.in', f'{at}.out', **must)
    done = run(sys.executable, '-IB', folder / 'check.py', f'{at}.out', capture_output=True, text=True)
    return done.returncode, (done.stdout + done.stderr).strip().splitlines()[-1:]


def hold(work, folder, source, cxx, opt, emu, library, cccl):
    code, last = answers(work / 'replay', folder, source, cxx, opt, emu, library, cccl)
    print(*last)
    assert code == 0, f'{folder.name}: not the answers of the GB10'


def main(work):
    mode, folder, source, cxx, opt = sys.argv[1], Path(sys.argv[2]).resolve(), *sys.argv[3:6]
    if mode == 'replay':
        library, cccl = Path(sys.argv[6]).resolve(), sys.argv[7]
        hold(work, folder, source, cxx, opt, ROOT / 'emu', library, cccl)
    elif mode == 'faults':
        library, cccl, flags = Path(sys.argv[6]).resolve(), sys.argv[7], sys.argv[8:]
        assert flags, 'faults needs at least one FLAG'
        with ThreadPoolExecutor(len(flags)) as pool:
            got = list(pool.map(lambda f: answers(work / f, folder, source, cxx, opt, ROOT / 'emu', library, cccl, f'-D{f}'), flags))
        for flag, (code, last) in zip(flags, got):
            print(flag, *last)
            assert code != 0, f'{folder.name}: -D{flag} was not caught'
    elif mode == 'installed':
        build, config, cccl = sys.argv[6:9]
        run('cmake', '--install', build, '--config', config, '--prefix', work / 'first', stdout=subprocess.DEVNULL, check=True)
        (work / 'first').rename(work / 'moved')
        found = list((work / 'moved').rglob('libcuda_emulator_sim.a'))
        assert len(found) == 1, found
        hold(work, folder, source, cxx, opt, work / 'moved/include/cuda-emulator', found[0], cccl)
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    if len(sys.argv) < 8 or sys.argv[1] not in ('replay', 'faults', 'installed') or (sys.argv[1] == 'installed') != (len(sys.argv) == 9) and sys.argv[1] != 'faults':
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory() as folder:
        main(Path(folder))
