# SPDX-License-Identifier: Apache-2.0
"""Replay one family of FP16 and BF16 add, sub, mul and fma through tools/inline_ptx.py against GB10 gate 2369."""
import array
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import generate  # noqa: E402
import oracle  # noqa: E402

GOLD = json.loads((HERE / 'gb10.json').read_text())
FAMILIES = {
    'f16': lambda op: not op.startswith('fma') and op.endswith('.f16'),
    'f16x2': lambda op: not op.startswith('fma') and op.endswith('.f16x2'),
    'bf16': lambda op: not op.startswith('fma') and 'bf16' in op,
    'fma_f16': lambda op: op.startswith('fma') and '.f16' in op,
    'fma_bf16': lambda op: op.startswith('fma') and 'bf16' in op,
}
# Per family: wrong sources (never a wrong expectation), wrong rules for the oracle, forms that must stay refused.
MUTANTS = {
    'f16': {'add as sub': ('"add.rn.f16 ', '"sub.rn.f16 '), 'ftz dropped from mul': ('"mul.ftz.f16 ', '"mul.f16 ')},
    'f16x2': {'sat dropped from add': ('"add.sat.f16x2 ', '"add.f16x2 '), 'ftz dropped from mul': ('"mul.rn.ftz.f16x2 ', '"mul.rn.f16x2 ')},
    'bf16': {'sub as add': ('"sub.bf16x2 ', '"add.bf16x2 '), 'mul as add': ('"mul.rn.bf16 ', '"add.rn.bf16 ')},
    'fma_f16': {'sat dropped': ('"fma.rn.sat.f16 ', '"fma.rn.f16 '), 'relu dropped': ('"fma.rn.ftz.relu.f16x2 ', '"fma.rn.ftz.f16x2 ')},
    'fma_bf16': {'relu dropped': ('"fma.rn.relu.bf16 ', '"fma.rn.bf16 '), 'relu dropped from x2': ('"fma.rn.relu.bf16x2 ', '"fma.rn.bf16x2 ')},
}
RULES = {'f16': ('nan-payload', 'no-input-flush', 'subnormal-rounding'), 'f16x2': ('nan-payload', 'no-input-flush', 'subnormal-rounding'),
         'bf16': ('nan-payload',), 'fma_f16': ('nan-payload', 'no-input-flush', 'subnormal-rounding'), 'fma_bf16': ('nan-payload',)}
REFUSED = {'f16': ('add.rz.f16', 'mul.rm.ftz.f16'), 'f16x2': ('mul.rm.f16x2', 'sub.rp.f16x2'), 'bf16': ('add.ftz.bf16', 'mul.sat.bf16'),
           'fma_f16': ('fma.rz.f16', 'fma.f16'), 'fma_bf16': ('fma.rz.bf16', 'fma.rm.relu.bf16x2')}
ANCHOR = {'f16': 'add.rn.f16', 'f16x2': 'mul.f16x2', 'bf16': 'add.rn.bf16', 'fma_f16': 'fma.rn.f16', 'fma_bf16': 'fma.rn.bf16'}


def need(ok, message):
    if not ok:
        sys.exit(message)


def run(work, *command, **kw):
    return subprocess.run(command, cwd=work, check=True, timeout=240, **kw)


def build(work, flags, library, name, text):
    source, raw, translated, report = (work / (name + s) for s in ('.cu', '.raw.ii', '.ii', '.json'))
    source.write_text(text)
    run(work, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', source, '-o', raw)
    command = [sys.executable, '-IB', ROOT / 'tools' / 'inline_ptx.py', raw, '-o', translated, '--report', report, '--strict']
    run(work, *command)
    exe = work / name
    run(work, *flags, translated, library, '-o', exe)
    out = work / (name + '.bin')
    run(work, exe, out)
    return out.read_bytes(), json.loads(report.read_text()), raw, command


def columns(data):
    inp = array.array('H')
    inp.frombytes(data[:12 * oracle.ROWS])
    out = array.array('I')
    out.frombytes(data[12 * oracle.ROWS:])
    return inp, out


def main():
    family, cc, library, opt = sys.argv[1:]
    flags = [cc, '-O' + opt, '-std=c++17', '-fno-strict-aliasing', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
             '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY', '-pthread', '-I', ROOT / 'emu', '-I', ROOT / 'emu/include']
    forms = generate.forms()
    picks = [j for j, op in enumerate(forms) if FAMILIES[family](op)]
    need(picks, 'empty family')
    with tempfile.TemporaryDirectory() as path:
        work = Path(path)
        source = work / 'half_arith.cu'
        run(work, sys.executable, '-IB', HERE / 'generate.py', source, HERE / 'template.cu')
        text = source.read_text()
        need(hashlib.sha256(text.encode()).hexdigest() == GOLD['source']['half_arith.cu'], 'generated source differs from the captured one')
        data, report, raw, command = build(work, flags, library, 'half', text)
        need(report == {'lowered': dict.fromkeys(forms, 1), 'refused': {}}, report)
        need(hashlib.sha256(data).hexdigest() == GOLD['sha256']['half_arith.out'], 'emulator differs from the GB10 words')
        inp, out = columns(data)
        rows = oracle.sample()

        def wrong(words, rule=''):
            n = 0
            for i in rows:
                x = inp[6 * i:6 * i + 6]
                n += sum(words[len(forms) * i + j] != oracle.expected(forms[j], x, rule) for j in picks)
            return n
        need(wrong(out) == 0, 'GB10 words differ from the exact rules')
        rules = {rule: wrong(out, rule) for rule in RULES[family]}
        changed = {}
        for name, (old, new) in MUTANTS[family].items():
            need(text.count(old) == 1, 'cannot locate ' + old)
            mutant, _, _, _ = build(work, flags, library, 'mutant', text.replace(old, new))
            changed[name] = sum(a != b for a, b in zip(out, array.array('I', mutant[12 * oracle.ROWS:])))
        found = {'rules': rules, 'mutants': changed}
        print(json.dumps(found))
        need(all(rules.values()) and all(changed.values()) and found == GOLD['families'][family], f'expected {GOLD["families"][family]}')
        original = raw.read_text()
        anchor = f'"{ANCHOR[family]} '
        need(original.count(anchor) == 1, 'cannot introduce an unsupported variant')
        for invalid in REFUSED[family]:
            raw.write_text(original.replace(anchor, f'"{invalid} ', 1))
            refused = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=240)
            need(refused.returncode == 1 and f'unsupported PTX {invalid}' in refused.stderr, (invalid, refused.stderr[-300:]))
    print(f'{family}: {len(picks)} forms match GB10 on {oracle.ROWS:,} rows and the exact rules on {len(rows):,} sampled rows; '
          f'{len(rules)} wrong rules and {len(changed)} wrong sources rejected; {len(REFUSED[family])} forms stay refused')


if __name__ == '__main__':
    main()
