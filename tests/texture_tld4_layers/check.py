"""check.py REPLAY: tld4.cu on the emulator gives every line of a GB10 in gb10.txt, and each fault changes the lines it names. See ../texture/ptx_check.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'texture'))
from ptx_check import check

FAULTS = {'move': 36, 'component': 36, 'layer': 36}  # lines that each fault changes

if __name__ == '__main__':
    check(HERE, sys.argv[1], FAULTS)
