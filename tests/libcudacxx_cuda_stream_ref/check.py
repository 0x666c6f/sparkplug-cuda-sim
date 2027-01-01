# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the rows. check.py FILE holds the answers of stream_ref.cu to gb10.txt, and every word to what CUDA
documents: a priority outside the range of the device is clamped to its nearest end (a GB10's range is 0 to -5, which the answers hold
too), the comparisons and the id of a copy hold, and the work on the stream is done after sync. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 64, 10
M64 = (1 << 64) - 1
LEAST, GREATEST = 0, -5


def rows():
    r = random.Random('stream_ref'); return [(p, r.randint(0, 1 << 30)) for p in [*range(-8, 4)] + [r.randint(-100, 100) for _ in range(N - 12)]]


def exact(p, k):
    prio = min(max(p, GREATEST), LEAST)
    return [prio & M64, 0, 0x7F, 3, 3, 256 * k + 8064, 0, 0, prio & M64, 1]


def packed(rs): return b''.join(struct.pack('<2q', *x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == (N * K + 2) * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data[:N * K * 8])); rng = struct.unpack('<2q', data[N * K * 8:])
    bad = [i for i, x in enumerate(X) if list(got[i]) != exact(*x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if rng != (LEAST, GREATEST): print('priority range', rng, 'not', (LEAST, GREATEST))
    if bad:
        e = exact(*X[bad[0]]); print(len(bad), 'rows not as CUDA says; the first', X[bad[0]], 'words', [(j, got[bad[0]][j], e[j]) for j in range(K) if got[bad[0]][j] != e[j]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 64 answers of 10 words and the priority range, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} streams: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as CUDA says'); sys.exit(bool(miss or bad or rng != (LEAST, GREATEST)))
