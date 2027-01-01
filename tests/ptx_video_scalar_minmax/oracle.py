"""Exact rules for tests/ptx_video_scalar_minmax, written from PTX ISA 9.5 Section 9.7.17 and checked against the GB10 words."""
import array
import generate


def word(v, signed):
    return v - (1 << 32) if signed and v >> 31 else v


def value(op, a, b, c, rule=None):
    """vmin/vmax: a and b read by their type, the smaller or larger (.sat cannot change it); vshl/vshr .clamp: the
    shift count clamped to 32, so 32 or more gives 0; vmad: the low 32 bits of a * b + c; vset.eq: 1 if a == b, else 0."""
    parts = op.split('.')
    name = parts[0]
    if name in ('vmin', 'vmax'):
        signed = parts[1] == 's32' and rule != 'unsigned'
        x, y = word(a, signed), word(b, signed)
        return (min(x, y) if name == 'vmin' else max(x, y)) & 0xffffffff
    if name in ('vshl', 'vshr'):
        n = b if rule != 'wrap-count' else b & 31
        n = min(n, 32)
        return (a << n if name == 'vshl' else a >> n) & 0xffffffff
    if name == 'vmad':
        return (a * b + (c if rule != 'no-addend' else 0)) & 0xffffffff
    return int(a == b)


def expected(inputs, rule=None):
    fs = list(generate.forms())
    return array.array('I', (value(op, *inputs[3 * i:3 * i + 3], rule) for i in range(len(inputs) // 3) for op, _ in fs))
