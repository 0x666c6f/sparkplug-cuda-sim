"""Exact rules for FP16 and BF16 add, sub, mul and fma, from fractions."""
from fractions import Fraction
import array
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FMT = {'f16': (10, 5), 'bf16': (7, 8)}
NAN = 0x7fff
ROWS = 1 << 18


def decode(w, t):
    m, e = FMT[t]
    sign = w >> 15
    field, frac = (w >> m) & ((1 << e) - 1), w & ((1 << m) - 1)
    if field == (1 << e) - 1:
        return ('nan' if frac else 'inf'), sign
    bias = (1 << (e - 1)) - 1
    v = Fraction(frac, 1 << m) * (Fraction(2) ** (1 - bias)) if field == 0 else (1 + Fraction(frac, 1 << m)) * (Fraction(2) ** (field - bias))
    return (-v if sign else v), sign


def subnormal(w, t):
    m, e = FMT[t]
    return (w >> m) & ((1 << e) - 1) == 0 and w & ((1 << m) - 1)


def encode(v, sign_of_zero, t, mode, ftz=False):
    """Round the exact value v in mode (rn, rz, rm, rp). With ftz, round at full precision and flush a result below the first normal."""
    m, e = FMT[t]
    bias = (1 << (e - 1)) - 1
    if v == 0:
        return sign_of_zero << 15
    neg = v < 0
    a = -v if neg else v
    exp = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** exp > a:
        exp -= 1
    if not ftz:
        exp = max(exp, 1 - bias)
    q = a / (Fraction(2) ** exp) * (1 << m)  # scaled significand
    n, r = divmod(q.numerator, q.denominator)
    rest = Fraction(r, q.denominator)
    up = {'rn': rest > Fraction(1, 2) or (rest == Fraction(1, 2) and n & 1), 'rz': False,
          'rm': neg and rest > 0, 'rp': (not neg) and rest > 0}[mode]
    n += up
    if n >> (m + 1):
        n >>= 1
        exp += 1
    if ftz and exp < 1 - bias:
        return neg << 15
    field = exp + bias if n >> m else 0
    if field >= (1 << e) - 1:
        big = {'rn': True, 'rz': False, 'rm': neg, 'rp': not neg}[mode]
        w = ((1 << e) - 1) << m if big else (((1 << e) - 2) << m) | ((1 << m) - 1)
    else:
        w = field << m | (n & ((1 << m) - 1))
    return w | (neg << 15)


def lane(op, mode, t, ftz, sat, relu, ws, rule=''):
    vals = []
    if rule == 'nan-payload':
        for w in ws:
            if (w & 0x7fff) > (0x7c00 if t == 'f16' else 0x7f80):
                return finish(w | (0x200 if t == 'f16' else 0x40), t, sat, relu, ftz, rule)
    for w in ws:
        if ftz and subnormal(w, t) and rule != 'no-input-flush':
            w &= 0x8000
        vals.append(decode(w, t))
    if any(v == 'nan' for v, _ in vals):
        r = NAN
    else:
        if op == 'fma':
            (a, sa), (b, sb), (c, sc) = vals
            prod_sign = sa ^ sb
            if 'inf' in (a, b):
                if 0 in (a, b):
                    return finish(NAN, t, sat, relu, ftz, rule)
                if c == 'inf' and sc != prod_sign:
                    return finish(NAN, t, sat, relu, ftz, rule)
                r = (0x7c00 if t == 'f16' else 0x7f80) | prod_sign << 15
            elif c == 'inf':
                r = (0x7c00 if t == 'f16' else 0x7f80) | sc << 15
            else:
                exact = a * b + c
                zero_sign = (prod_sign & sc) if (a * b == 0 and c == 0) or exact != 0 else (1 if mode == 'rm' else 0)
                if a * b == 0 and c == 0:
                    zero_sign = (prod_sign & sc) if prod_sign == sc else (1 if mode == 'rm' else 0)
                r = encode(exact, zero_sign, t, mode, ftz and rule != 'subnormal-rounding')
        else:
            (a, sa), (b, sb) = vals
            if op == 'sub':
                b = -b if b != 'inf' else b
                sb ^= 1
            if op == 'mul':
                s = sa ^ sb
                if 'inf' in (a, b):
                    r = NAN if 0 in (a, b) else (0x7c00 if t == 'f16' else 0x7f80) | s << 15
                else:
                    r = encode(a * b, s, t, mode, ftz and rule != 'subnormal-rounding')
            else:
                if a == 'inf' or b == 'inf':
                    if a == 'inf' and b == 'inf' and sa != sb:
                        r = NAN
                    else:
                        r = (0x7c00 if t == 'f16' else 0x7f80) | (sa if a == 'inf' else sb) << 15
                else:
                    zero_sign = (sa & sb) if sa == sb else (1 if mode == 'rm' else 0)
                    r = encode(a + b, zero_sign, t, mode, ftz and rule != 'subnormal-rounding')
    return finish(r, t, sat, relu, ftz, rule)


def finish(r, t, sat, relu, ftz, rule):
    if sat:
        r = 0 if r > 0x7c00 else 0x3c00 if r >= 0x3c00 else r
    if relu:
        if (r & 0x7fff) > (0x7c00 if t == 'f16' else 0x7f80):
            r = r if rule == 'nan-payload' else NAN
        elif r & 0x8000:
            r = 0
    return r


def parse(op):
    parts = op.split('.')
    t = parts[-1]
    pair = t.endswith('x2')
    t = t[:-2] if pair else t
    mode = next((p for p in parts if p in ('rn', 'rz', 'rm', 'rp')), 'rn')
    return parts[0], mode, t, pair, 'ftz' in parts, 'sat' in parts, 'relu' in parts


def expected(op, x, rule=''):
    """x: the six input halves of one row."""
    name, mode, t, pair, ftz, sat, relu = parse(op)
    n = 3 if name == 'fma' else 2
    lo = lane(name, mode, t, ftz, sat, relu, x[:n], rule)
    if not pair:
        return lo
    return lo | lane(name, mode, t, ftz, sat, relu, x[3:3 + n], rule) << 16


def sample():
    return [i for i in range(ROWS) if i % 61 == 0 or ((i >> 16) & 3 == 1 and i % 7 == 0)]


if __name__ == '__main__':
    import sys, collections
    forms = json.loads((HERE / 'forms.json').read_text())
    d = open(sys.argv[1], 'rb').read()
    inp = array.array('H'); inp.frombytes(d[:12 * ROWS]); out = array.array('I'); out.frombytes(d[12 * ROWS:])
    bad = collections.Counter(); ex = {}
    rows = sample()
    for i in rows:
        x = inp[6 * i:6 * i + 6]
        for j, op in enumerate(forms):
            if out[len(forms) * i + j] != expected(op, x):
                bad[op] += 1
                ex.setdefault(op, ([hex(v) for v in x], hex(out[len(forms) * i + j]), hex(expected(op, x))))
    print(len(rows), 'rows sampled;', sum(bad.values()), 'mismatches in', len(bad), 'forms')
    for op in sorted(bad): print(' ', op, bad[op], ex[op])
