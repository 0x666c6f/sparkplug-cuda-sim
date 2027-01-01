"""unmarked.py CXX CCCL: space.cu preprocessed as docs/CCCL.md says, but without -DCUDA_EMU_MARK_CONSTANTS, must not compile, and must say why.
Before, such a build ran and answered "global" for each __constant__ pointer, where a GB10 answers "constant"."""
import subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; EMU = ROOT / 'emu'
sys.path.insert(0, str(ROOT / 'tests')); from libcudacxx_replay import FLAGS
cxx, cccl = sys.argv[1:3]
p = subprocess.run([cxx, *FLAGS, '-include', 'nvcc.h', '-include', 'cccl.h', f'-I{EMU}', f'-I{EMU / "include"}', '-isystem', cccl, '-x', 'c++', '-fsyntax-only',
                    '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'space.cu'], capture_output=True, text=True, timeout=300)
want = '__constant__ in a CCCL build: preprocess with -DCUDA_EMU_MARK_CONSTANTS and run tools/constant_memory.py'
assert p.returncode != 0 and want in p.stderr, (p.returncode, p.stderr[-600:])
print(f'unmarked build refused: {p.stderr.count(want)} __constant__ variables, each with the message')
