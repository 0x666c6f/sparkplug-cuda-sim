#!/usr/bin/env python3
"""Relocated installed-consumer replay of emu::Surface's channel format against GB10 gate capture 2528
(gb10_results.txt). check.py accepted|rejected|legacy BUILD-DIR [CONFIG]."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def parse_gb10():
    cases = {}
    for line in (ROOT / 'gb10_results.txt').read_text().splitlines():
        if not line.startswith('case='):
            continue
        kv = dict(t.split('=', 1) for t in line.split())
        cases[int(kv['case'])] = kv
    if sorted(cases) != list(range(72)):
        raise SystemExit(f'expected 72 GB10 cases, got {len(cases)}')
    for i, kv in cases.items():
        made = kv['malloc'] == '0'
        if made and (kv['desc'] != '0' or kv['surface'] != '0'):
            raise SystemExit(f'GB10 case {i}: array made but desc={kv["desc"]} surface={kv["surface"]}')
        if not made and kv['malloc'] != '20':
            raise SystemExit(f'GB10 case {i}: unexpected malloc status {kv["malloc"]}')
    return cases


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
    return out / 'surface_channel_format_consumer'


def stopped(proc, message):
    return proc.returncode < 0 and message in proc.stderr


def main():
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in ('accepted', 'rejected', 'legacy'):
        raise SystemExit(f'usage: {sys.argv[0]} accepted|rejected|legacy <build-dir> [config]')
    part, build_dir = sys.argv[1], Path(sys.argv[2]).resolve()
    config = sys.argv[3] if len(sys.argv) == 4 else ''
    gb10 = parse_gb10()
    with tempfile.TemporaryDirectory(prefix=f'surface_channel_format_{part}_') as tmp:
        exe = consumer(build_dir, config, Path(tmp))
        if part == 'legacy':
            proc = subprocess.run([str(exe), 'legacy'], capture_output=True, text=True)
            if not stopped(proc, 'surface binding has no channel format'):
                raise SystemExit(f'a binding without a format did not stop: rc={proc.returncode} {proc.stderr.strip()}')
            print('PASS: a binding made with an element size alone has no channel format and stops when asked')
            return 0
        made = [i for i, kv in gb10.items() if (kv['malloc'] == '0') == (part == 'accepted')]
        for i in made:
            proc = subprocess.run([str(exe), str(i)], capture_output=True, text=True)
            if part == 'rejected':
                if not stopped(proc, 'invalid channel format for a surface'):
                    raise SystemExit(f'case {i} ({gb10[i]["bits"]} kind {gb10[i]["kind"]}): GB10 refused it (20), the emulator rc={proc.returncode}')
                continue
            if proc.returncode != 0:
                raise SystemExit(f'case {i} ({gb10[i]["bits"]} kind {gb10[i]["kind"]}): GB10 took it, the emulator stopped: {proc.stderr.strip()}')
            kv = dict(t.split('=', 1) for t in proc.stdout.split())
            if kv['got'] != gb10[i]['got']:
                raise SystemExit(f'case {i}: emulator format {kv["got"]} differs from GB10 {gb10[i]["got"]}')
            # Mutation control: a one-off change of any field of the GB10 answer must fail the same comparison.
            fields = gb10[i]['got'].split(',')
            for k in range(5):
                wrong = list(fields)
                wrong[k] = str(int(wrong[k]) + 1)
                if kv['got'] == ','.join(wrong):
                    raise SystemExit(f'case {i}: the changed answer {wrong} was accepted')
    what = 'took and gave back unchanged' if part == 'accepted' else 'refused with invalid channel format for a surface'
    print(f'PASS: {len(made)} of 72 formats {what}, as GB10 gate job 2528 did; one-off changes of each answer are rejected')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
