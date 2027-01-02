"""memory_check.py: what check.py of each folder with cases of memory_cases.cuh asks. Each line of the replay is that of a GB10 in gb10.txt: what cudaCreateTextureObject answers for
linear memory, pitched memory or an array at its edges, and the words of the reads. Places one further change the lines the folder names."""
import subprocess, sys
from pathlib import Path


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return done.stdout.splitlines()


def check(folder, replay, moved):
    golden = (Path(folder) / 'gb10.txt').read_text().splitlines()
    if not golden or [line.split(' ')[0] for line in golden] != [str(n) for n in range(len(golden))]:
        sys.exit('gb10.txt is not whole')
    exact, move = run(replay), run(replay, 'move')
    wrong = [' '.join(line.split(' ')[:3]) for line, taken in zip(exact, golden) if line != taken]
    if wrong or len(exact) != len(golden):
        sys.exit(f'{len(wrong)} of {len(golden)} lines are unlike the GB10: ' + '; '.join(wrong[:6]))
    changed = sum(a != b for a, b in zip(move, golden))
    if len(move) != len(golden) or changed != moved:
        sys.exit(f'places one further change {changed} lines, not {moved}')
    made = sum(' made ' in line for line in golden)
    print(f'{len(golden)} objects like the GB10: {made} made and read, {len(golden) - made} refused; places one further change {moved}')
