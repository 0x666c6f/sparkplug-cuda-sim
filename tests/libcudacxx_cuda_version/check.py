# SPDX-License-Identifier: Apache-2.0
"""check.py --inputs FILE writes the numbers. check.py FILE holds the answers of version.cu to gb10.txt, and every word to <cuda/version> of
CCCL 3.5.0 for C++17: version 3005000 (3, 5, 0), 69 of the 82 feature macros defined, and the hash of the values that
tests/libcudacxx_version/macros.txt lists, in the kernel and on the host. check.py FILE --digests writes gb10.txt from the answers of a GB10."""
import hashlib, pathlib, random, struct, sys
N, K = 256, 12
HASH, DEFINED = 344082250636588984, 69


def rows():
    r = random.Random('cuda version'); return [r.getrandbits(64) for _ in range(N)]


def exact(x): w = [3005000, 3, 5, 0, DEFINED, HASH ^ x]; return w + w


def packed(rs): return b''.join(struct.pack('<Q', x) for x in rs)


if __name__ == '__main__':
    if sys.argv[1] == '--inputs':
        pathlib.Path(sys.argv[2]).write_bytes(packed(rows())); sys.exit()
    data = pathlib.Path(sys.argv[1]).read_bytes(); assert len(data) == N * K * 8, len(data)
    g = pathlib.Path(__file__).with_name('gb10.txt'); gold = g.read_text().split()[-2:] if g.exists() else None
    X = rows(); got = list(struct.iter_unpack(f'<{K}Q', data)); bad = [i for i, x in enumerate(X) if list(got[i]) != exact(x)]
    digest, given = hashlib.sha256(data).hexdigest(), hashlib.sha256(packed(X)).hexdigest(); assert not gold or gold[1] == given, 'other inputs than those of the GB10'
    if bad: print(len(bad), 'not as CCCL 3.5.0 says; the first', [hex(v) for v in got[bad[0]]])
    if sys.argv[2:] == ['--digests']:
        g.write_text(f'# GB10, CUDA 13.5 (V13.5.79): SHA-256 of the 256 answers of 12 words, and of the inputs\n{digest} {given}\n')
    miss = bool(gold) and digest != gold[0]
    print(f'{N} numbers: {"NOT the GB10" if miss else "the GB10" if gold else "?"}, {len(bad)} not as CCCL 3.5.0 says'); sys.exit(bool(miss or bad))
