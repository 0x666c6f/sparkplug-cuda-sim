#!/usr/bin/env python3
"""Relocated installed-consumer replay of emu::surface::reduce against GB10 gate capture 2548 (gb10_results.txt):
every sured.b form of one operation and type, in 1D, 2D and 3D and all three boundary modes.

check.py OP_TYPE BUILD-DIR [CONFIG], OP_TYPE like add_u32 or min_s64."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PAIRS = ('add_u32', 'add_s32', 'add_u64', 'min_u32', 'min_s32', 'min_u64', 'min_s64',
         'max_u32', 'max_s32', 'max_u64', 'max_s64', 'and_b32', 'or_b32')
GEOMS, MODES = ('1d', '2d', '3d'), ('trap', 'clamp', 'zero')
W, H, D = 4, 2, 2
S32 = (0xFFFFFFF0, 0x00000003, 0x7FFFFFFF, 0x80000000)
S64 = (0xFFFFFFFFFFFFFFF0, 3, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000)


def probes(g):
    ym, zm = int(g >= 2), int(g >= 3)
    out = [('in0', 0, ym, zm, 0x20), ('in1', 3, ym, zm, 0x7FFFFFFFFFFFFFFF), ('x_high', W, ym, zm, 5), ('x_low', -1, ym, zm, 5)]
    if g >= 2:
        out.append(('y_high', 1, H, zm, 5))
    if g >= 3:
        out.append(('z_high', 1, ym, D, 5))
    return out


def model(op, t, g, mode, probe):
    """What CUDA documents for sured.b, which the GB10 capture is checked against first: None for a trap."""
    bits = int(t[1:])
    mask = (1 << bits) - 1
    h, d = (H if g >= 2 else 1), (D if g >= 3 else 1)
    cells = [((S32 if bits == 32 else S64)[i % 4] ^ ((i // 4) << 8)) & mask for i in range(W * h * d)]
    _, x, y, z, operand = probe
    operand &= mask
    if not (0 <= x < W and 0 <= y < h and 0 <= z < d):
        if mode == 'trap':
            return None
        if mode == 'zero':
            return cells
        x, y, z = min(max(x, 0), W - 1), min(max(y, 0), h - 1), min(max(z, 0), d - 1)
    i = (z * h + y) * W + x
    signed = lambda v: v - (1 << bits) if v >> (bits - 1) else v
    key = signed if t[0] == 's' else (lambda v: v)
    old = cells[i]
    cells[i] = {'add': (old + operand) & mask, 'min': min(old, operand, key=key), 'max': max(old, operand, key=key),
                'and': old & operand, 'or': old | operand}[op]
    return cells


def parse(text):
    out = {}
    for line in text.splitlines():
        if line.startswith('form='):
            kv = dict(tok.split('=', 1) for tok in line.split())
            out[(kv['form'], kv['probe'])] = kv
    return out


def run_cmd(cmd):
    return subprocess.run([str(c) for c in cmd], check=True, text=True, capture_output=True)


def consumer(build_dir, config, work):
    staged, prefix = work / 'staged', work / 'relocated'
    cmd = ['cmake', '--install', build_dir, '--prefix', staged]
    if config:
        cmd += ['--config', config]
    run_cmd(cmd)
    shutil.copytree(staged, prefix)
    shutil.rmtree(staged)
    out = work / 'consumer-build'
    run_cmd(['cmake', '-S', ROOT / 'consumer', '-B', out, f'-DCMAKE_PREFIX_PATH={prefix}', f'-DCMAKE_BUILD_TYPE={config or "Release"}'])
    run_cmd(['cmake', '--build', out])
    return out / 'surface_reductions_consumer'


def main():
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in PAIRS:
        raise SystemExit(f'usage: {sys.argv[0]} {"|".join(PAIRS)} <build-dir> [config]')
    op, t = sys.argv[1].split('_')
    build_dir, config = Path(sys.argv[2]).resolve(), sys.argv[3] if len(sys.argv) == 4 else ''
    gb10 = parse((ROOT / 'gb10_results.txt').read_text())
    # The index of each form as probes.inc and capture.cu number them.
    order = [(o, ty, g, m) for pair in PAIRS for o, ty in [pair.split('_')] for g in GEOMS for m in MODES]
    mine = [(i, f) for i, f in enumerate(order) if f[:2] == (op, t)]
    checked = traps = 0
    with tempfile.TemporaryDirectory(prefix=f'surface_reductions_{op}_{t}_') as tmp:
        exe = consumer(build_dir, config, Path(tmp))
        emu = parse(run_cmd([exe]).stdout)
        for index, (_, _, g, m) in mine:
            name = f'sured.b.{op}.{g}.{t}.{m}'
            for p, probe in enumerate(probes(int(g[0]))):
                ref = gb10.get((name, probe[0]))
                if ref is None:
                    raise SystemExit(f'no GB10 record for {name} {probe[0]}')
                want = model(op, t, int(g[0]), m, probe)
                if want is None:
                    if ref['cuda_err'] != '700':
                        raise SystemExit(f'GB10 {name} {probe[0]}: expected a trap (700), got {ref["cuda_err"]}')
                    proc = subprocess.run([str(exe), str(index), str(p)], capture_output=True, text=True)
                    if proc.returncode >= 0 or 'surface boundary trap' not in proc.stderr:
                        raise SystemExit(f'{name} {probe[0]}: GB10 trapped, the emulator rc={proc.returncode}')
                    traps += 1
                    continue
                digits = 16 if t.endswith('64') else 8
                expect = ','.join(f'{v:0{digits}x}' for v in want)
                if ref['cuda_err'] != '0' or ref['array'] != expect:
                    raise SystemExit(f'GB10 {name} {probe[0]}: {ref["array"]} differs from the CUDA contract {expect}')
                got = emu.get((name, probe[0]))
                if got is None or got['array'] != ref['array']:
                    raise SystemExit(f'{name} {probe[0]}: emulator {got and got["array"]} differs from GB10 {ref["array"]}')
                # Mutation control: one bit off in any element of the GB10 answer must fail the same comparison.
                words = ref['array'].split(',')
                for k in range(len(words)):
                    wrong = list(words)
                    wrong[k] = f'{int(wrong[k], 16) ^ 1:0{digits}x}'
                    if got['array'] == ','.join(wrong):
                        raise SystemExit(f'{name} {probe[0]}: a one-bit change of element {k} was accepted')
                checked += 1
    print(f'PASS: sured.b.{op}.*.{t}: {checked} reductions equal to GB10 gate job 2548 and to the CUDA contract, '
          f'{traps} out-of-range Trap probes stop as the GB10 trapped (700); one-bit changes of every element rejected')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
