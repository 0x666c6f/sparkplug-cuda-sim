"""check.py REPLAY: texture objects over pitched memory at the edges of the pitch, like a GB10 in gb10.txt, and the faults of the replay change the
lines they name. See ../texture/memory_check.py."""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from memory_check import check, run

MOVED = 85  # lines that places one further change
REFUSED = 34  # lines that a refused pitch of 0 changes

if __name__ == '__main__':
    check(HERE, sys.argv[1], MOVED)
    golden = (HERE / 'gb10.txt').read_text().splitlines()
    out = run(sys.argv[1], 'refused')
    changed = sum(a != b for a, b in zip(out, golden)) + abs(len(out) - len(golden))
    if changed != REFUSED:
        sys.exit(f'a refused pitch of 0 changes {changed} lines, not {REFUSED}')
    print(f'a refused pitch of 0 changes {REFUSED} lines')
