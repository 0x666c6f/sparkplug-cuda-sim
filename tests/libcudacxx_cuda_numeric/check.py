# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of numeric.cu to gb10.txt, and every word to what libcu++ 3.5.0
writes: isclose(a, b, rel, abs) is a == b, or both finite and |a - b| <= max(abs, rel * max(|a|, |b|)), each step rounded as in its type,
with rel 1e-5 for float and 1e-9 for double by default; narrow_cast is a cast and narrow of a value that fits is that value. For complex<float>,
whose distances are hypotf of the GB10, Python holds the rows that are not within 1e-6 of the bound. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, math, pathlib, random, struct, sys
N, K = 4096, 14
M64 = (1 << 64) - 1
S32 = [0x00000000, 0x80000000, 0x00000001, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0x40490FDB, 0x00800000]


def f32(x):
    try: return struct.unpack('<f', struct.pack('<f', x))[0]
    except OverflowError: return math.copysign(math.inf, x)
def fw(u): return struct.unpack('<f', struct.pack('<I', u & 0xFFFFFFFF))[0]
def dw(u): return struct.unpack('<d', struct.pack('<Q', u))[0]
def uf(x): return struct.unpack('<I', struct.pack('<f', x))[0]
def ud(x): return struct.unpack('<Q', struct.pack('<d', x))[0]
def sx(v, b): v &= (1 << b) - 1; return v - (1 << b) if v >> (b - 1) else v


def rows():
    r = random.Random('numeric'); out = []
    for i in range(N):
        if i % 4 == 0: a = r.choice(S32); b = r.choice(S32)
        else:
            x = r.uniform(-1e4, 1e4) * 10 ** r.uniform(-6, 2); a = uf(f32(x)); b = uf(f32(x * (1 + r.choice([1, -1]) * 10 ** r.uniform(-9, -1))))
        c = ud(r.uniform(-1e6, 1e6)) if i % 5 else r.choice([0, 1 << 63, 0x7FF0000000000000, 0x7FF8000000000000, ud(1.0), ud(1e300)])
        d = ud(dw(c) * (1 + r.choice([1, -1]) * 10 ** r.uniform(-12, -2))) if i % 5 and i % 3 else (r.getrandbits(64) if i % 7 == 0 else c)
        tol = r.randrange(1001) | r.randrange(1 << 16) << 32 | r.randrange(1 << 16) << 48
        out.append((a, b, c, d, r.getrandbits(64), tol))
    return out


def close(a, b, rel, ab, rnd):
    if a == b: return 1
    if not (math.isfinite(a) and math.isfinite(b)): return 0
    diff = abs(rnd(a - b)); rv = rnd(rel * max(abs(a), abs(b)))
    return int(diff <= max(ab, rv))


def exact(xa, xb, xc, xd, v, tol):
    a, b, c, d = fw(xa), fw(xb), dw(xc), dw(xd)
    rel = f32(f32(tol % 1000) / 1000.0); fab = f32(f32(tol >> 32 & 0xFFFF) * f32(1e-6)); dab = float(tol >> 48) * 1e-9
    r5, r9 = f32(1.0 / 100000.0), f32(1.0 / 1e9); ident = lambda x: x
    w = [close(a, b, r5, 0.0, f32), close(a, b, rel, 0.0, f32), close(a, b, rel, fab, f32), close(c, d, r9, 0.0, ident), close(c, d, rel, 0.0, ident), close(c, d, rel, dab, ident), None, None]
    v32 = sx(v, 32)
    w += [sx(v32, 8) & M64, v & 0xFFFF, int(f32(f32(float(v32 >> 8)) + 0.75)) & M64, (uf(f32(c)) if c == c else 0), sx(v, 16) & M64, uf(float(v32 >> 8))]
    return w


def complex_close(xa, xb, rel, ab):
    a, b = fw(xa), fw(xb); w = (f32(b * f32(1.0000001)), a)
    if a == w[0] and b == w[1]: return 1, False
    if not all(math.isfinite(t) for t in (a, b, w[0], w[1])): return 0, False
    diff = math.hypot(f32(a - w[0]), f32(b - w[1])); bound = max(ab, rel * max(math.hypot(a, b), math.hypot(*w)))
    return int(diff <= bound), abs(diff - bound) <= 1e-6 * max(bound, 1e-30)


def packed(rs): return b''.join(struct.pack('<6Q', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = []
    for i, x in enumerate(X):
        e = exact(*x); tol = x[5]; rel = f32(f32(tol % 1000) / 1000.0); fab = f32(f32(tol >> 32 & 0xFFFF) * f32(1e-6))
        for j, (rr, aa) in ((6, (f32(1.0 / 100000.0), 0.0)), (7, (rel, fab))):
            want, edge = complex_close(x[0], x[1], rr, aa); e[j] = got[i][j] if edge else want
        if list(got[i]) != e: bad.append((i, [j for j in range(K) if got[i][j] != e[j]]))
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad: print(len(bad), 'rows not as libcu++ says; the first', X[bad[0][0]], 'words', bad[0][1], [got[bad[0][0]][j] for j in bad[0][1]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 4,096 answers of 14 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as libcu++ says'); sys.exit(bool(miss or bad))
