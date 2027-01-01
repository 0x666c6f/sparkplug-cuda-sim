# SPDX-License-Identifier: Apache-2.0
"""Cache operators on generic addresses in global, shared and local memory, held to a GB10 (gb10.json).

    check.py build CC LIBRARY OPT       the translator's forms against forms.py, operands it must refuse, generic.cu
                                        translated and run = the GB10 and the model, every spelling's three spaces
                                        told apart, the translator without this lowering detected, a stop by name
    check.py installed BUILD CONFIG CC  the same source built from a relocated install = the GB10 and the model"""
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import forms  # noqa: E402
import generate as g  # noqa: E402
import oracle  # noqa: E402

# Operands the translator must refuse for these spellings, naming the spelling: a register narrower than the type,
# a 32-bit address register, an immediate address, a store of an immediate.
BAD = (('ld.cg.u64 %0, [%1];', '"=r"(x) : "l"(p)'), ('ld.cs.u32 %0, [%1];', '"=r"(x) : "r"(a)'),
       ('ld.lu.s16 %0, [64];', '"=h"(y)'), ('st.wt.u32 [%0], 7;', ': "l"(p)'))
# The translator as it was before: without this lowering, generic cache operators take the address as global.
FAULT = ('        elif op in GENERIC_COP:  # before CACHE, which would take the address as global\n'
         '            self.generic_cop(args)\n', '')


def need(condition, message):
    if not condition:
        sys.exit(f'FAIL {message}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inventory(t):
    spellings = forms.scope()
    table = t['GENERIC_COP']
    need(len(spellings) == len(set(spellings)) == 261, 'forms.py does not give 261 distinct spellings')
    need(set(table) == set(spellings), sorted(set(table) ^ set(spellings))[:5])
    for s in spellings:
        twin = table[s]
        need(twin == s.split('.', 2)[0] + '.' + s.split('.', 2)[2] and twin in t['GENERIC_LDST'], f'{s} -> {twin}')
    for text, ops in BAD:
        op = text.split(' ', 1)[0]
        try:
            t['translate'](f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile({json.dumps(text)} : {ops});',
                           True)
            sys.exit(f'FAIL {text} was taken')
        except t['Refuse'] as error:
            need(f'unsupported PTX {op}:' in str(error), str(error))


def translate(tool, compiler, includes, library, opt, work, name):
    raw, low, exe = work / f'{name}.ii', work / f'{name}.low.ii', work / name
    subprocess.run([compiler, '-x', 'c++', '-E', '-P', '-std=c++17', '-DCUDA_EMULATOR_TRANSLATE_PTX',
                    '-DCUDA_EMU_CORE_TYPES_ONLY', f'-DGENERIC="{work / "generic.cu"}"',
                    *[f'-I{i}' for i in includes], HERE / 'run.cu', '-o', raw], check=True, timeout=300)
    text, report = runpy.run_path(str(tool))['translate'](raw.read_text(), strict=True)
    need(not report['refused'], report['refused'])
    low.write_text(text)
    subprocess.run([compiler, f'-O{opt}', '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE',
                    '-fno-extern-tls-init', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread',
                    *[f'-I{i}' for i in includes], low, library, '-o', exe], check=True, timeout=900)
    return exe


def run(exe, work, *argv):
    (work / 'generic.bin').unlink(missing_ok=True)
    return subprocess.run([exe, *argv], cwd=work, capture_output=True, text=True, timeout=300)


def held(gold, data, what):
    need(data == oracle.records(), f'{what}: a record differs from the independent model')
    need(sha(data) == gold['rows'], f'{what}: records differ from the GB10')


def sources(gold, work):
    subprocess.run([sys.executable, '-IB', HERE / 'generate.py', work / 'generic.cu'], check=True, timeout=120)
    need(sha((work / 'generic.cu').read_bytes()) == gold['sources']['generic.cu'], 'generic.cu differs from the GB10 source')
    need(sha((HERE / 'run.cu').read_bytes()) == gold['sources']['run.cu'], 'run.cu differs from the GB10 source')


def build_mode(compiler, library, opt):
    gold = json.loads((HERE / 'gb10.json').read_text())
    tool = ROOT / 'tools' / 'inline_ptx.py'
    library = str(Path(library).resolve())
    includes = [ROOT / 'emu', ROOT / 'emu' / 'include']
    inventory(runpy.run_path(str(tool)))
    R, spellings = g.RECORD, forms.scope()
    with tempfile.TemporaryDirectory(prefix='generic-cop-') as path:
        work = Path(path)
        sources(gold, work)
        exe = translate(tool, compiler, includes, library, opt, work, 'run')
        done = run(exe, work)
        need(done.returncode == 0, done.stderr[-300:])
        data = (work / 'generic.bin').read_bytes()
        held(gold, data, 'build tree')
        # Each space holds other bytes: a lowering that reached another space would give another record.
        same = [s for j, s in enumerate(spellings)
                if len({data[R * (3 * j + k):R * (3 * j + k + 1)] for k in range(3)}) != 3]
        need(not same, f'the three spaces give the same record for {same[:5]}')
        faulty = work / 'inline_ptx_fault.py'
        source = tool.read_text()
        need(source.count(FAULT[0]) == 1, 'fault anchor')
        faulty.write_text(source.replace(FAULT[0], FAULT[1]))
        bad = run(translate(faulty, compiler, includes, library, opt, work, 'fault'), work)
        need(bad.returncode == -signal.SIGABRT and 'shared address' in bad.stderr,
             f'the global lowering of generic cache operators was not detected: {bad.returncode} {bad.stderr[-200:]}')
        stop = run(exe, work, 'misaligned')
        need(stop.returncode == -signal.SIGABRT and 'misaligned' in stop.stderr, stop.stderr[-300:])
    print(f'{len(spellings)} generic cache-operator spellings in global, shared and local memory: {len(data):,} bytes '
          f'equal to the GB10 and to the model; every spelling\'s three spaces give three records; {len(BAD)} operand '
          'shapes refused by name; the global lowering stops at the first shared address; a misaligned shared '
          'address stops by name')


def installed_mode(build, config, compiler):
    gold = json.loads((HERE / 'gb10.json').read_text())
    with tempfile.TemporaryDirectory(prefix='generic-cop-installed-') as path:
        work = Path(path)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build, '--config', config or 'Release', '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        headers = list(package.rglob('ptx_inline.h'))
        need(len(archives) == len(headers) == 1, 'the install has one library and one ptx_inline.h')
        include = headers[0].parent
        sources(gold, work)
        exe = translate(ROOT / 'tools' / 'inline_ptx.py', compiler, [include, include / 'include'], archives[0], '2',
                        work, 'run')
        done = run(exe, work)
        need(done.returncode == 0, done.stderr[-300:])
        held(gold, (work / 'generic.bin').read_bytes(), 'installed')
    print(f'{len(forms.scope())} generic cache-operator spellings from the relocated install equal to the GB10 and '
          'to the model in all three spaces')


def main():
    if len(sys.argv) == 5 and sys.argv[1] == 'build':
        build_mode(*sys.argv[2:])
    elif len(sys.argv) == 5 and sys.argv[1] == 'installed':
        installed_mode(*sys.argv[2:])
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    os.environ.pop('CUDA_EMU_BLOCK_ORDER', None)
    main()
