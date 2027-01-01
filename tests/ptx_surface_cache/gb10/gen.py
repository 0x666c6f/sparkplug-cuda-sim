"""Writes forms.inc (every suld.b and sust.b form a GB10 takes: 5 geometries x 11 widths x 3 modes, plain and with each
cache operator) and capture.cu, the GB10 program that runs them all, into FOLDER. gen.py FOLDER"""
import sys
from pathlib import Path

GEOMETRIES = ('1d', '2d', '3d', 'a1d', 'a2d')
AXES = {'1d': 'x', '2d': 'xy', '3d': 'xyzz', 'a1d': 'zx', 'a2d': 'zxyy'}  # PTX order; a layer is z
WIDTHS = ((1, 8), (1, 16), (1, 32), (1, 64), (2, 8), (2, 16), (2, 32), (2, 64), (4, 8), (4, 16), (4, 32))
MODES = ('trap', 'clamp', 'zero')
CACHE = {'ld': ('', '.ca', '.cg', '.cs', '.cv'), 'st': ('', '.wb', '.cg', '.cs', '.wt')}
REG = {8: ('unsigned short', 'h'), 16: ('unsigned short', 'h'), 32: ('unsigned', 'r'), 64: ('unsigned long long', 'l')}


def forms():
    for op in ('ld', 'st'):
        for cop in CACHE[op]:
            for g in GEOMETRIES:
                for n, w in WIDTHS:
                    for m in MODES:
                        yield op, cop, g, n, w, m, f'su{op}.b.{g}{cop}{f".v{n}" if n > 1 else ""}.b{w}.{m}'


def case(i, op, cop, g, n, w, m, name):
    c, t = REG[w][1], REG[w][0]
    first = n if op == 'ld' else 0
    place = f'[%{first}, {{{", ".join(f"%{first + 1 + "xyz".index(a)}" for a in AXES[g])}}}]'
    regs = '{' + ', '.join(f'%{i + 4 * (op == "st")}' for i in range(n)) + '}'
    ends = '"l"(s), "r"(x), "r"(y), "r"(z)'
    vals = ', '.join(f'"{"=" if op == "ld" else ""}{c}"(v[{k}])' for k in range(n))
    size = w // 8
    out = [f'  case {i}: {{ {t} v[{n}];']
    if op == 'st':
        out.append(f'    for (int k = 0; k < {n}; k++) {{ v[k] = 0; memcpy(&v[k], io + k * {size}, {size}); }}')
        out.append(f'    asm volatile("{name} {place}, {regs};" : : {ends}, {vals} : "memory");')
    else:
        out.append(f'    asm volatile("{name} {regs}, {place};" : {vals} : {ends} : "memory");')
        out.append(f'    for (int k = 0; k < {n}; k++) memcpy(io + k * {size}, &v[k], {size});')
    out.append('    break; }')
    return '\n'.join(out)


def main():
    folder = Path(sys.argv[1])
    all_forms = list(forms())
    inc = ['// op (0 load, 1 store), cache operator, geometry (0..4 as gen.py GEOMETRIES), registers, bits, mode (0 trap, 1 clamp, 2 zero), spelling']
    for op, cop, g, n, w, m, name in all_forms:
        inc.append(f'X({int(op == "st")}, "{cop[1:]}", {GEOMETRIES.index(g)}, {n}, {w}, {MODES.index(m)}, "{name}")')
    (folder / 'forms.inc').write_text('\n'.join(inc) + '\n')
    body = '\n'.join(case(i, *f) for i, f in enumerate(all_forms))
    (folder / 'capture.cu').write_text((Path(__file__).resolve().parent / 'capture.cu.in').read_text().replace('@CASES@', body))


if __name__ == '__main__':
    main()
