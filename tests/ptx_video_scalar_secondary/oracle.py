"""Exact rules for tests/ptx_video_scalar_secondary, written from PTX ISA 9.5 Section 9.7.17 and checked against the GB10 words."""
import array
import generate


def word(v, signed):
    return v - (1 << 32) if signed and v >> 31 else v


def value(op, a, b, c, rule=None):
    """PTX ISA rule, as a GB10 gives it for these forms: a and b read as 32-bit words by their types and combined
    exactly (vabsdiff: the absolute difference; vmin and vmax: the smaller and the larger); .sat clamps that result to
    the destination type; c is read by the destination type; the secondary operation adds c or takes the smaller or the
    larger of the two exactly; the low 32 bits are kept. A rule name gives a deliberately wrong variant."""
    p = op.split('.')
    name, d, ta, tb = p[0], p[1], p[2], p[3]
    x, y = word(a, ta == 's32'), word(b, tb == 's32' if rule != 'b-unsigned' else False)
    r = {'vadd': x + y, 'vsub': x - y, 'vabsdiff': abs(x - y), 'vmin': min(x, y), 'vmax': max(x, y)}[name]
    if 'sat' in p and rule != 'sat-after-op2':
        lo, hi = (-(1 << 31), (1 << 31) - 1) if d == 's32' else (0, (1 << 32) - 1)
        r = min(max(r, lo), hi)
    z = word(c, d == 's32' if rule != 'c-signed' else True)
    op2 = p[-1]
    r = r + z if op2 == 'add' else min(r, z) if op2 == 'min' else max(r, z)
    if 'sat' in p and rule == 'sat-after-op2':
        lo, hi = (-(1 << 31), (1 << 31) - 1) if d == 's32' else (0, (1 << 32) - 1)
        r = min(max(r, lo), hi)
    return r & 0xffffffff


def expected(inputs, rule=None):
    fs = list(generate.forms())
    return array.array('I', (value(op, *inputs[3 * i:3 * i + 3], rule) for i in range(len(inputs) // 3) for op in fs))
