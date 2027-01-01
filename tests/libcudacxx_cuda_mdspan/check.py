# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of mdspan.cu to gb10.txt, and every word to what libcu++ 3.5.0
writes: a layout_stride_relaxed mapping is offset + i * stride(0) + j * stride(1); its required_span_size is offset + 1 plus (extent - 1) *
stride over the strides that are not negative; it never says unique or exhaustive, and strided only with offset 0. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 2048, 8
DATA = [k * 37 % 101 - 50 for k in range(64)]


def rows():
    r = random.Random('mdspan'); return [(r.getrandbits(16), r.getrandbits(16), r.getrandbits(24), i) for i in range(N)]


def exact(a, b, c, d):
    R, C = a % 8 + 1, b % 8 + 1; i, j, kind = c % R, (c >> 8) % C, d % 4
    s0, s1, off = [(-C, 1, (R - 1) * C), (1, 0, 0), (1, R, 0), (C, 1, 0)][kind]
    at = off + i * s0 + j * s1; span = off + 1 + sum((e - 1) * s for e, s in ((R, s0), (C, s1)) if s >= 0)
    return [DATA[at], at, span, int(off == 0) << 2 | off << 8, s0 * 1000 + s1, DATA[i * C + j], DATA[(R - 1 - i) * C + (C - 1 - j)], DATA[((i + 8) * 16 + j + 8) % 64] * 3 + i + 8]


def host():
    h = 0
    for v in DATA: h = (h * 31 + v) % (1 << 64)
    return h


def packed(rs): return b''.join(struct.pack('<4q', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == (N * K + 1) * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}q', data[:N * K * 8])); last = struct.unpack('<Q', data[-8:])[0]
    bad = [i for i, x in enumerate(X) if list(got[i]) != exact(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad:
        e = exact(*X[bad[0]]); print(len(bad), 'rows not as libcu++ says; the first', X[bad[0]], 'words', [(j, got[bad[0]][j], e[j]) for j in range(K) if got[bad[0]][j] != e[j]])
    if last != host(): print('host_mdspan', last, 'not', host())
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 2,048 answers of 8 words and the host word, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} rows: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as libcu++ says'); sys.exit(bool(miss or bad or last != host()))
