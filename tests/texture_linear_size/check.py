"""check.py REPLAY: texture objects over linear memory with sizeInBytes from 0 to past 2^28 texels, also sizes that are not whole texels, with one, two and four channels of bytes, like a GB10 in gb10.txt. See ../texture/memory_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from memory_check import check

MOVED = 60  # lines that places one further change

if __name__ == '__main__':
    check(HERE, sys.argv[1], MOVED)
