# SPDX-License-Identifier: Apache-2.0
"""Replay the native driver probe against a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
G = 2 << 20
DEVICE, HOST, NUMA = 1, 2, 3
ENTRIES = [(1, 0, 3), (1, 0, 1), (1, 0, 0), (2, 0, 3), (2, 7, 1), (2, 0, 0), (3, 0, 3), (3, 7, 1), (3, -1, 0), (2, 0, 2), (4, 0, 1), (1, 7, 1)]


class Mapping:
    """In host memory it has two accesses: of the device, and of the CPU."""

    def __init__(self, in_host, wrong):
        self.in_host, self.wrong, self.flags, self.last = in_host, wrong, {'device': 0, 'cpu': 0}, 'device'

    def set(self, side, flags):
        if self.flags[side] != flags or self.wrong == 'every':
            self.flags[side], self.last = flags, side
        if self.wrong == 'one':
            self.flags = {'device': flags, 'cpu': flags}

    def seen(self):
        """What the device, HOST and a NUMA node are told."""
        other = 'cpu' if self.last == 'device' else 'device'
        host = self.flags[self.last] or self.flags[other]
        if self.wrong == 'cpu':
            host = self.flags['cpu'] or self.flags['device']
        return f"/{self.flags['device']}/{host}/{self.flags['cpu']}"


def set_access(mappings, entries):
    if any(kind not in (1, 2, 3) or kind == 1 and number or flags == 2 for kind, number, flags in entries):
        return 1
    pairs = [(m, e) for m in mappings for e in entries]
    if mappings and mappings[0].wrong == 'entries':
        pairs = [(m, e) for e in entries for m in mappings]
    for m, (kind, _, flags) in pairs:
        if kind == DEVICE:
            m.set('device', flags)
        elif m.in_host:
            m.set('cpu', flags)
        elif flags:
            return 801
    return 0


def pointer(device, cpu):
    seen = 'same' if cpu else 'null'
    return f" type 0 1 host {0 if cpu else 1}{' same' if cpu else ''} list 0 1 {seen} runtime 0 1 0 {'same' if device else 'null'} {seen}\n"


def expected(wrong=None):
    text = ''
    for kind in (HOST, NUMA):
        for number in (0, -1, 1, 7):
            text += f'create {kind} {number}'
            for handles in (0, 1, 2, 4, 8, 16, 17):  # bit 0: file descriptor, bits 1 to 3: not here
                bad = handles if kind == HOST else handles & 14 or number
                text += ' 1' if bad else f' 0({1} {2 if wrong == "place" and kind == HOST else 3} 0 {handles & 1})'
            text += ' 1' * 5 + '\n'
    for kind in (HOST, NUMA):
        a, b = Mapping(True, wrong), Mapping(True, wrong)

        def both(mappings, device, cpu):
            assert set_access(mappings, [(DEVICE, 0, device), (HOST, 0, cpu)]) == 0
        text += f'map {kind} 801 801' + a.seen() + pointer(0, 0)
        for start in (0, 1):
            for i, first in enumerate(ENTRIES):
                text += f'set {kind} {start} {i}'
                for second in [None, *ENTRIES]:
                    both([a], *((0, 1) if start else (3, 0)))
                    r = set_access([a], [first, second] if second else [first])
                    text += f' {r}' + a.seen()
                text += '\n'
        both([a, b], 0, 0)
        text += f'range {kind}'
        for hit in ([], [], [], [a, b], [], [], [], []):  # whole mappings only
            r = set_access(hit, [ENTRIES[7]]) if hit else 1
            text += f' {r}' + a.seen() + b.seen()
            both([a, b], 0, 0)
        text += ' 1 1\n'
        for device in (0, 1, 3):
            for cpu in (0, 1, 3):
                both([a], device, cpu)
                text += f'pointer {kind} {device} {cpu}' + pointer(device, cpu)
        text += 'write 0 0 0 0\nthrough_device 0 5a 5a 1 2 3 4 5 6\nstart 0 7 0 0 0 5a 5a 5a 5a\n'
        text += 'runtime 0 0 0 1 2 3 4 5 6 7 8\n' + f'retained 1(1 3 0 {int(kind == NUMA)})\n'
        text += 'second/0/0/0 0 1 2 3 4 5 6 7 8\nmapped_again/0/0/0\n'
        if kind == NUMA:
            text += 'imported(1 3 0) 0 1 2 3 4 5 6 7 8\nimported' + pointer(3, 3)
        text += 'device_after 0 3\n'
        for device_first in (1, 0):
            for i, first in enumerate(ENTRIES[:6]):
                text += f'mixed {kind} {device_first} {i}'
                for second in [None, *ENTRIES[:6]]:
                    d, h = Mapping(False, wrong), Mapping(True, wrong)
                    r = set_access([d, h] if device_first else [h, d], [first, second] if second else [first])
                    text += f" {r}/{d.flags['device']}" + h.seen()
                text += '\n'
    return text


def replay(build, config, compiler):
    golden = (HERE / 'gb10.txt').read_text()
    assert golden == expected(), 'GB10 capture differs from the independent rules:\n' + ''.join(difflib.unified_diff(
        golden.splitlines(True), expected().splitlines(True), fromfile='GB10', tofile='rules', n=0))
    # one access for both, HOST told only of the CPU, a set without a change counts, HOST kept as asked for,
    # each entry for all mappings before the next one
    for wrong in ('one', 'cpu', 'every', 'place', 'entries'):
        assert golden != expected(wrong), wrong
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / 'stage', work / 'relocated package'
        subprocess.run(['cmake', '--install', build, '--config', config, '--prefix', stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob('lib*/libcuda_emulator_sim.a'))
        assert len(archives) == 1, archives
        exe = work / 'probe'
        subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                        '-I', package / 'include/cuda-emulator/include',
                        HERE / 'probe.cpp', archives[0], '-pthread', '-o', exe], check=True)
        run = subprocess.run([exe], timeout=60, stdout=subprocess.PIPE, text=True)
        if run.stdout != golden or run.returncode != 0:
            raise AssertionError(f'exit {run.returncode}\n' + ''.join(difflib.unified_diff(
                golden.splitlines(True), run.stdout.splitlines(True), fromfile='GB10', tofile=config, n=0)))
        print(f'{config} matched {len(golden)} GB10 bytes')


if __name__ == '__main__':
    replay(*sys.argv[1:])
