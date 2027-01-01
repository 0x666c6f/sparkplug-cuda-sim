"""Write video_scalar_secondary.cu: scalar vadd, vsub, vabsdiff, vmin and vmax with a secondary operation (.add, .min,
.max), every u32/s32 type triple, with and without .sat: the 178 of those 240 forms whose GB10 result is the PTX ISA
rule. The other 62 (refused.json) stay refused: GB10 job 3183 gave other words for them (README.md)."""
import itertools
import json
from pathlib import Path
import sys

REFUSED = set(json.loads((Path(__file__).resolve().parent / 'refused.json').read_text()))

OPS = ('vadd', 'vsub', 'vabsdiff', 'vmin', 'vmax')


def all_forms():
    for op in OPS:
        for d, a, b in itertools.product(('u32', 's32'), repeat=3):
            for sat in ('', '.sat'):
                for op2 in ('add', 'min', 'max'):
                    yield f'{op}.{d}.{a}.{b}{sat}.{op2}'


def forms():
    return [op for op in all_forms() if op not in REFUSED]


if __name__ == '__main__':
    fs = list(forms())
    lines = [f'  {{ unsigned o; asm volatile("{op} %0, %1, %2, %3;" : "=r"(o) : "r"(x[0]), "r"(x[1]), "r"(x[2])); out[{j}] = o; }}'
             for j, op in enumerate(fs)]
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
