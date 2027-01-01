"""check.py REPLAY: channel.cu on the emulator gives every line of a GB10 in gb10.txt, bit for bit, and each fault of the replay changes the lines it names."""
import subprocess, sys
from pathlib import Path

LINES = 55
FAULTS = {'null': 1}  # lines that each fault changes
STOPS = ['freed', 'level-freed', 'device', 'mipmapped']  # handles that are no live array: each must stop with the message
MESSAGE = 'cuda_emu: cudaGetChannelDesc of a handle that is no live CUDA array'


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return done.stdout.splitlines()


def main():
    golden = (Path(__file__).resolve().parent / 'gb10.txt').read_text().splitlines()
    if [line.split(' ')[0] for line in golden] != [str(n) for n in range(LINES)]:
        sys.exit('gb10.txt is not whole')
    exact = run(sys.argv[1])
    wrong = [' '.join(line.split(' ')[:3]) for line, taken in zip(exact, golden) if line != taken]
    if wrong or len(exact) != len(golden):
        sys.exit(f'{len(wrong)} of {len(golden)} lines are unlike the GB10 ({len(exact)} lines): ' + '; '.join(wrong[:6]))
    for fault, lines in FAULTS.items():
        out = run(sys.argv[1], fault)
        changed = sum(a != b for a, b in zip(out, golden)) + abs(len(out) - len(golden))
        if changed != lines:
            sys.exit(f'the fault {fault} changes {changed} lines, not {lines}')
    for case in STOPS:
        done = subprocess.run([sys.argv[1], case], capture_output=True, text=True, timeout=100)
        if done.returncode == 0 or MESSAGE not in done.stderr:
            sys.exit(f'{case} did not stop with the message: {done.returncode} {done.stderr[-200:]}')
    answers = sum(line.split(' ')[2:3] == ['0'] for line in golden)
    print(f'{len(golden)} lines like the GB10, {answers} of them with a format; faults change ' + ', '.join(f'{n} ({f})' for f, n in FAULTS.items()) + f'; {len(STOPS)} handles that are no live array stop')


if __name__ == '__main__':
    main()
