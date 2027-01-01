"""Write video_scalar_minmax.cu: scalar vmin and vmax on u32 and s32 with and without .sat, vshl and vshr with .clamp,
vmad and vset.eq on u32."""
import sys


def forms():
    """(op, number of source operands)."""
    for op in ('vmin', 'vmax'):
        for t in ('u32', 's32'):
            for sat in ('', '.sat'):
                yield f'{op}.{t}.{t}.{t}{sat}', 2
    yield 'vshl.u32.u32.u32.clamp', 2
    yield 'vshr.u32.u32.u32.clamp', 2
    yield 'vmad.u32.u32.u32', 3
    yield 'vset.u32.u32.eq', 2


if __name__ == '__main__':
    fs = list(forms())
    lines = []
    for j, (op, n) in enumerate(fs):
        operands = ', '.join(f'%{i + 1}' for i in range(n))
        ins = ', '.join(f'"r"(x[{i}])' for i in range(n))
        lines.append(f'  {{ unsigned o; asm volatile("{op} %0, {operands};" : "=r"(o) : {ins}); out[{j}] = o; }}')
    text = open(sys.argv[2]).read().replace('// CASES', '\n'.join(lines)).replace('CASE_COUNT', str(len(fs)))
    open(sys.argv[1], 'w').write(text)
    print(len(fs), 'forms')
