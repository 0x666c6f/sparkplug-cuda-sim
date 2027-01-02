"""check.py REPLAY: texture objects over every read function on linear memory, pitched memory and CUDA arrays of every shape: lines, planes, layers of planes, volumes, cubemaps, layers of cubemaps and planes for tex2Dgather, like a GB10 in gb10.txt. See ../texture/memory_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from memory_check import check

MOVED = 70  # lines that places one further change

if __name__ == '__main__':
    check(HERE, sys.argv[1], MOVED)
