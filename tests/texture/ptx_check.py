"""ptx_check.py: what check.py of each folder with cases of tld4_cases.cuh or txq_cases.cuh asks. Each line of the replay is that of a GB10 in
gb10.txt, bit for bit: the words of tld4 or the answers of txq. Each fault of the replay changes as many lines as the folder names."""
import subprocess, sys
from pathlib import Path


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return done.stdout.splitlines()


def check(folder, replay, faults):
    golden = (Path(folder) / 'gb10.txt').read_text().splitlines()
    if not golden or [line.split(' ')[0] for line in golden] != [str(n) for n in range(len(golden))]:
        sys.exit('gb10.txt is not whole')
    exact = run(replay)
    wrong = [' '.join(line.split(' ')[:3]) for line, taken in zip(exact, golden) if line != taken]
    if wrong or len(exact) != len(golden):
        sys.exit(f'{len(wrong)} of {len(golden)} lines are unlike the GB10 ({len(exact)} lines): ' + '; '.join(wrong[:6]))
    for fault, lines in faults.items():
        out = run(replay, fault)
        changed = sum(a != b for a, b in zip(out, golden)) + abs(len(out) - len(golden))
        if changed != lines:
            sys.exit(f'the fault {fault} changes {changed} lines, not {lines}')
    print(f'{len(golden)} lines like the GB10; faults change ' + ', '.join(f'{lines} ({fault})' for fault, lines in faults.items()))
