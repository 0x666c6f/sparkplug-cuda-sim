"""check.py REPLAY: texture objects over pitched memory with widths and heights of 0, 1 and more, up to and past 131,072 by 65,000 texels and a pitch of 2,097,120 bytes, with one and four channels of bytes, like a GB10 in gb10.txt. See ../texture/memory_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from memory_check import check

MOVED = 241  # lines that places one further change

if __name__ == '__main__':
    check(HERE, sys.argv[1], MOVED)
