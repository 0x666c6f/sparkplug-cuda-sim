#!/usr/bin/env python3
"""Relocated installed-consumer replay of every suld.b and sust.b form of forms.inc (plain and with each cache operator)
on texels of 1, 2, 4, 8 and 16 bytes, against GB10 gate job 2855 (gb10_results.txt, gb10_faults.txt).
check.py loads|stores|faults BUILD-DIR [CONFIG]."""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CACHE = re.compile(r'\.(ca|cg|cs|cv|wb|wt)\.')
ELEMENTS = (1, 2, 4, 8, 16)


def records(text):
    return [line for line in text.splitlines() if line and not line.startswith('#')]


def keyed(lines):
    out = {}
    for line in lines:
        e, name, place, value = line.split()
        if (e, name, place) in out:
            raise SystemExit(f'twice: {line}')
        out[(e, name, place)] = value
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
    return out / 'surface_access_widths_consumer'


def differ(gb10, emu):
    """The first record where the two differ, or None."""
    for key in sorted(set(gb10) | set(emu)):
        if gb10.get(key) != emu.get(key):
            return f'{" ".join(key)}: emulator {emu.get(key)}, GB10 {gb10.get(key)}'
    return None


def stopped(proc, words):
    return proc.returncode < 0 and words in proc.stderr


def main():
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in ('loads', 'stores', 'faults'):
        raise SystemExit(f'usage: {sys.argv[0]} loads|stores|faults <build-dir> [config]')
    part, build_dir = sys.argv[1], Path(sys.argv[2]).resolve()
    config = sys.argv[3] if len(sys.argv) == 4 else ''
    forms = [l.split('"')[-2] for l in (ROOT / 'forms.inc').read_text().splitlines()[1:]]
    with tempfile.TemporaryDirectory(prefix=f'surface_access_widths_{part}_') as tmp:
        work = Path(tmp)
        run_cmd([sys.executable, '-IB', ROOT / 'gen.py', work])
        if (work / 'forms.inc').read_text() != (ROOT / 'forms.inc').read_text():
            raise SystemExit('forms.inc is not what gen.py writes')
        exe = consumer(build_dir, config, work)
        if part == 'faults':
            lines = records((ROOT / 'gb10_faults.txt').read_text())
            if len(lines) != 94 or any(not re.search(r' error=(700|716)$', l) for l in lines):
                raise SystemExit('expected 44 faulting 16-byte runs on 1-byte texels and 50 .trap places, with error 700 or 716')
            for line in lines:
                e, name, place, error = line.split()
                trap = e == 'e=16'
                proc = subprocess.run([str(exe), 'trap' if trap else e[2:], str(forms.index(name))], capture_output=True, text=True)
                words = 'surface boundary trap' if trap else 'surface access of 16 bytes on 1-byte texels'
                if not stopped(proc, words):
                    raise SystemExit(f'{line}: the emulator rc={proc.returncode} {proc.stderr.strip()[:200]}')
            # The 16-byte forms on 1-byte texels that did not fault on a GB10 read zeros or wrote nothing there: stops too.
            quiet = [k for k in keyed(records((ROOT / 'gb10_results.txt').read_text())) if k[0] == 'e=1' and re.search(r'\.v(2\.b64|4\.b32)\.', k[1])]
            for name in sorted(set(k[1] for k in quiet)):
                proc = subprocess.run([str(exe), '1', str(forms.index(name))], capture_output=True, text=True)
                if not stopped(proc, 'surface access of 16 bytes on 1-byte texels'):
                    raise SystemExit(f'{name} on 1-byte texels: the emulator rc={proc.returncode}')
            print(f'PASS: {len(lines) - 50} faulting and {len(set(k[1] for k in quiet))} quiet 16-byte forms on 1-byte texels stop, and all 50 .trap places outside the row stop, where GB10 job 2855 faulted (700/716)')
            return 0
        op = 'suld' if part == 'loads' else 'sust'
        gb10 = {k: v for k, v in keyed(records((ROOT / 'gb10_results.txt').read_text())).items()
                if k[1].startswith(op) and not (k[0] == 'e=1' and re.search(r'\.v(2\.b64|4\.b32)\.', k[1]))}
        emu = {}
        for element in ELEMENTS:
            proc = subprocess.run([str(exe), str(element)], capture_output=True, text=True)
            if proc.returncode != 0:
                raise SystemExit(f'the consumer stopped on {element}-byte texels: {proc.stderr.strip()[:300]}')
            emu.update({k: v for k, v in keyed(records(proc.stdout)).items() if k[1].startswith(op)})
        diff = differ(gb10, emu)
        if diff:
            raise SystemExit(diff)
        # The GB10 fact the translator relies on: a cache operator never changes a byte.
        plain = {}
        for (e, name, place), value in gb10.items():
            plain.setdefault((e, CACHE.sub('.', name), place), set()).add(value)
        if any(len(v) != 1 for v in plain.values()):
            raise SystemExit('on GB10 a cache operator changed a result')
        # Controls: one changed nibble; an engine that clamps to the last texel instead of the last access; one that
        # still refuses accesses narrower than a texel. Each must miss.
        key = max(emu)
        nibble = dict(emu)
        nibble[key] = emu[key][:-1] + ('0' if emu[key][-1] != '0' else '1')
        if differ(gb10, nibble) is None:
            raise SystemExit('a one-nibble change was not detected')
        texel = dict(emu)
        for k in [k for k in emu if k[0] == 'e=16' and '.clamp' in k[1] and k[2] == 'place=1' and not re.search(r'\.v(2\.b64|4\.b32)\.', k[1])]:
            texel[k] = 'clamped-to-the-last-texel'
        if differ(gb10, texel) is None:
            raise SystemExit('an engine that clamps to the last texel was not detected')
        narrow = {k: v for k, v in emu.items() if not (k[0] == 'e=16' and not re.search(r'\.v(2\.b64|4\.b32)\.', k[1]))}
        if differ(gb10, narrow) is None:
            raise SystemExit('an engine that refuses narrower accesses was not detected')
    spellings = len(set(k[1] for k in gb10))
    print(f'PASS: {len(gb10)} {part} of {spellings} {op}.b spellings on 1- to 16-byte texels equal GB10 job 2855 byte for byte; the controls miss')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
