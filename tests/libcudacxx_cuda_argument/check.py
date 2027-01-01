# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of argument.cu to gb10.txt, and every word to what libcu++
documents: bounds keep the ends they are given, a runtime_bounds without them has the lowest and largest value of its type, and the
deduction guides give the documented types. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 10
M64 = (1 << 64) - 1
F = [0x00000000, 0x80000000, 0x00000001, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x40490FDB]


def sx(v): return v - (1 << 64) if v >> 63 else v
def fl(u): return struct.unpack('<f', struct.pack('<I', u))[0]


def rows():
    r = random.Random('argument'); out = []
    for i in range(N):
        a = r.getrandbits(64) if i % 3 else r.choice([0, 1, M64, 1 << 63, (1 << 63) - 1, 1 << 32, (1 << 32) - 1])
        b = r.getrandbits(64) if i % 5 else a
        f = r.choice(F) if i % 2 else struct.unpack('<I', struct.pack('<f', r.uniform(-1e6, 1e6)))[0]
        g = r.choice(F) if i % 7 == 0 else struct.unpack('<I', struct.pack('<f', r.uniform(-10, 10)))[0]
        out.append((a, b, f, g))
    return out


def exact(a, b, f, g):
    sa, sb = sx(a), sx(b); lo, hi = min(sa, sb), max(sa, sb)
    l32, h32 = (lo >> 32) & 0xFFFFFFFF, (hi >> 32) & 0xFFFFFFFF
    first, second = (f, g) if fl(f) < fl(g) else (g, f)
    return [lo & M64, hi & M64, l32 | h32 << 32, 0x8000 | 0x7FFF << 16 | 0 << 32 | 255 << 40, 0xFF7FFFFF | 0x7F7FFFFF << 32, first | second << 32,
            (-5 & M64) ^ 255 << 32, 0x3FF, 16 | 1 << 8 | 2 << 16, 3]


def packed(rs): return b''.join(struct.pack('<4Q', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        e = exact(*X[bad[0]]); print(len(bad), 'rows not as libcu++ says; the first', bad[0], 'words', [(j, hex(got[bad[0]][j]), hex(e[j])) for j in range(K) if got[bad[0]][j] != e[j]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 10 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as libcu++ says'); sys.exit(bool(miss or bad))
