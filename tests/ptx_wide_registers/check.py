# SPDX-License-Identifier: Apache-2.0
"""32-bit integer cache-operator, .nc and L2-hint spellings with each lane in a 64-bit register, held to a GB10.

    check.py CC LIBRARY OPT

The translator must take every spelling of forms.scope() and refuse each spelling of refused.txt and every ordered
spelling by name. wide.cu translated and run must equal the GB10 (gb10.json) and the model of oracle.py; mutant.cu
(one .s32 load spelled .u32) must change that record alone, as on the GB10; and a copy of the headers that
zero-extends signed loads must be detected."""
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import forms  # noqa: E402
import generate  # noqa: E402
import oracle  # noqa: E402

FAULT = ('(v ^ sign) - sign : v', 'v : v')  # signed elements zero-extended, in every load helper


def need(condition, message):
    if not condition:
        sys.exit(f'FAIL {message}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def statement(op):
    n, hint = forms.lanes(op), forms.hinted(op)
    pol = f', %{n + 1}' if hint else ''
    if op.startswith('ld'):
        place = '{' + ', '.join(f'%{i}' for i in range(n)) + '}' if n > 1 else '%0'
        text = f'{op} {place}, [%{n}]{pol};'
        ops = ', '.join(f'"=l"(v{i})' for i in range(n)) + ' : "l"(p)' + (', "l"(q)' if hint else '')
    else:
        values = '{' + ', '.join(f'%{i + 1}' for i in range(n)) + '}' if n > 1 else '%1'
        text = f'{op} [%0], {values}{pol};'
        ops = ' : "l"(p), ' + ', '.join(f'"l"(v{i})' for i in range(n)) + (', "l"(q)' if hint else '')
    return f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile({json.dumps(text)} : {ops});'


def matrix(tool):
    t = runpy.run_path(str(tool))

    def refusal(op):
        try:
            t['translate'](statement(op), True)
        except t['Refuse'] as error:
            return str(error)
        return None

    candidates = forms.candidates()
    scope, refused = forms.scope(), forms.refused()
    need(set(refused) <= set(candidates), 'refused.txt names a spelling that is not a candidate')
    taken = [op for op in scope if refusal(op) is None]
    need(taken == scope, f'not taken in a 64-bit register: {sorted(set(scope) - set(taken))[:5]}')
    defect = [op for op in candidates if forms.ptxas_defect(op) and not op.startswith(forms.ORDERED)]
    need(len(defect) == 24, f'{len(defect)} spellings of the ptxas defect, not 24')
    stopped = [op for op in candidates if op not in scope and op not in defect]
    for op in stopped:
        said = refusal(op)
        need(said and f'unsupported PTX {op}:' in said, f'{op} was not refused by name: {said}')
    return len(candidates), len(scope), len(stopped), len(defect)


def build(work, flags, library, source, include):
    raw, low, binary = work / 'raw.ii', work / 'low.ii', work / 'run'
    shutil.copy(HERE / 'common.h', work)
    shutil.copy(HERE / 'run.cu', work)
    subprocess.run([*flags, '-I', include, '-I', include / 'include', '-x', 'c++', '-E', '-P',
                    '-DCUDA_EMULATOR_TRANSLATE_PTX', f'-DWIDE="{source.name}"', work / 'run.cu', '-o', raw],
                   cwd=work, check=True, timeout=300)
    subprocess.run([sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw, '-o', low, '--strict'], cwd=work,
                   check=True, timeout=300)
    subprocess.run([*flags, '-I', include, '-I', include / 'include', low, library, '-o', binary], cwd=work,
                   check=True, timeout=900)
    (work / 'wide.bin').unlink(missing_ok=True)
    subprocess.run([binary], cwd=work, check=True, timeout=300)
    return (work / 'wide.bin').read_bytes()


def main():
    gold = json.loads((HERE / 'gb10.json').read_text())
    cc, library, opt = sys.argv[1:]
    library = str(Path(library).resolve())
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread']
    candidates, scope, stopped, defect = matrix(ROOT / 'tools' / 'inline_ptx.py')
    spellings = forms.scope()
    R = generate.RECORD
    with tempfile.TemporaryDirectory(prefix='wide-registers-') as path:
        work = Path(path)
        for name, extra in (('wide.cu', []), ('mutant.cu', ['mutant'])):
            subprocess.run([sys.executable, '-IB', HERE / 'generate.py', work / name, *extra], check=True, timeout=120)
            need(sha((work / name).read_bytes()) == gold['sources'][name], f'{name} differs from the GB10 source')
        for name in ('common.h', 'run.cu'):
            need(sha((HERE / name).read_bytes()) == gold['sources'][name], f'{name} differs from the GB10 source')
        normal = build(work, flags, library, work / 'wide.cu', ROOT / 'emu')
        need(normal == oracle.records(spellings), 'a record differs from the independent model')
        need(sha(normal) == gold['normal'], 'records differ from the GB10')
        mutant = build(work, flags, library, work / 'mutant.cu', ROOT / 'emu')
        need(sha(mutant) == gold['mutant'], 'mutant records differ from the GB10')
        changed = [j for j in range(len(spellings)) if normal[R * j:R * j + R] != mutant[R * j:R * j + R]]
        need(changed == [generate.mutant_index(spellings)], changed)
        faulty = work / 'emu-fault'
        shutil.copytree(ROOT / 'emu', faulty)
        header = faulty / 'ptx_inline.h'
        text = header.read_text()
        need(text.count(FAULT[0]) >= 1, 'fault anchor')
        header.write_text(text.replace(FAULT[0], FAULT[1]))
        wrong = build(work, flags, library, work / 'wide.cu', faulty)
        shown = sum(normal[R * j:R * j + R] != wrong[R * j:R * j + R] for j in range(len(spellings)))
        need(shown and sha(wrong) != gold['normal'], 'signed loads zero-extended were not detected')
    print(f'{candidates} 32-bit integer spellings of the cache-operator and hint tests: {scope} taken in 64-bit '
          f'registers, {len(normal)} bytes equal to the GB10 and to the model; {stopped} refused by name '
          f'(refused.txt and the ordered forms); {defect} v8 loads left out for the ptxas defect. Mutant: record {changed[0]} only; zero-extended signed loads '
          f'change {shown} records.')


if __name__ == '__main__':
    main()
