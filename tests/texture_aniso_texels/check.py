"""check.py REPLAY: each line of texels.cu is that of a GB10 in gb10.txt. One sample in place of several changes the reads that take several, and normalizedCoords = 1 for 0 those in texels.
A wrong boundary of maxAnisotropy is noticed too: an odd limit under 16 rounded up, or a limit from 16 on taken as 15."""
import subprocess, sys
from pathlib import Path

LINES, SEVERAL, ONE_SAMPLE = 640, 591, 49  # all, those with a limit over 1, those with 1
ODD, CAP = 236, 150  # lines that change when an odd limit under 16 is rounded up (1 to 2 and 15 to 16 too; 13 to 14 changes none, 14 is as 12), and when 16 and more are 15
ODD_LIMITS, CAP_LIMITS = {'1', '3', '5', '7', '9', '11', '15'}, {'16', '17', '1000', '2147483648', '4294967295'}
ONE, NORMALIZED = 562, 546  # lines that change with one sample, and with normalizedCoords = 1. In the others all texels or all reads are the same, as with one texel


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=200)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return [line.split(' ') for line in done.stdout.splitlines()]


def main():
    golden = [line.split(' ') for line in (Path(__file__).resolve().parent / 'gb10.txt').read_text().splitlines()]
    single = {line[0] for line in golden if line[1].endswith('/1')}
    if [line[0] for line in golden] != [str(n) for n in range(LINES)] or any(len(line) != 4 for line in golden) or (len(golden) - len(single), len(single)) != (SEVERAL, ONE_SAMPLE):
        sys.exit('gb10.txt is not whole')
    exact, one, normalized = run(sys.argv[1]), run(sys.argv[1], 'one'), run(sys.argv[1], 'normalized')
    wrong = [' '.join(line[:2]) for line, taken in zip(exact, golden) if line != taken]
    if wrong or len(exact) != len(golden):
        sys.exit(f'{len(wrong)} of {len(golden)} lines are unlike the GB10: ' + '; '.join(wrong[:8]))
    # Both digests go by the number of samples; only the first one is with normalizedCoords = 0.
    changed = {taken[0] for taken, other in zip(golden, one) if taken[2:] != other[2:]}
    if changed & single or len(changed) != ONE:
        sys.exit(f'one sample changes {len(changed)} lines, {len(changed & single)} of them with one sample already')
    other = sum(taken[2] != with_one[2] for taken, with_one in zip(golden, normalized))
    if other != NORMALIZED or any(taken[3] != with_one[3] for taken, with_one in zip(golden, normalized)):
        sys.exit(f'normalizedCoords = 1 changes {other} lines, or reads that have it already')
    for way, count, limits in ('odd', ODD, ODD_LIMITS), ('cap', CAP, CAP_LIMITS):
        moved = [taken for taken, other in zip(golden, run(sys.argv[1], way)) if taken != other]
        if len(moved) != count or {taken[1].rsplit('/', 1)[1] for taken in moved} != limits:
            sys.exit(f'the wrong boundary {way} changes {len(moved)} lines, of limits ' + ' '.join(sorted({taken[1].rsplit("/", 1)[1] for taken in moved})))
    print(f'{len(golden)} lines like the GB10, {SEVERAL} of them with several samples. One sample changes {ONE}, normalizedCoords = 1 for 0 {NORMALIZED};'
          f' an odd limit rounded up {ODD}, a limit from 16 on taken as 15 {CAP}')


if __name__ == '__main__':
    main()
