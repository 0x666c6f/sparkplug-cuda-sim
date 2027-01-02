"""Write half_arith.cu from template.cu: the FP16 and BF16 add, sub, mul and fma forms the translator refused."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def forms():
    return json.loads((HERE / 'forms.json').read_text())


if __name__ == '__main__':
    lines = []
    for j, op in enumerate(forms()):
        pair = op.endswith('x2')
        k, v = ('r', 'p') if pair else ('h', 's')
        n = 3 if op.startswith('fma') else 2
        ins = ', '.join(f'"{k}"({v}[{m}])' for m in range(n))
        regs = ', '.join(f'%{m + 1}' for m in range(n))
        lines.append(f'  {{ {"U" if pair else "H"} o; asm volatile("{op} {"%0"}, {regs};" : "={k}"(o) : {ins}); out[{j}] = o; }}')
    text = Path(sys.argv[2]).read_text().replace('// FORMS', '\n'.join(lines)).replace('FORM_COUNT', str(len(forms())))
    Path(sys.argv[1]).write_text(text)
