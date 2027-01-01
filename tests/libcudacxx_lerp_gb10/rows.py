# SPDX-License-Identifier: Apache-2.0
"""The rows of gb10.cu and check.cpp: triples "a b t" of hex words for lerp of float (0), double (1), __half (2) and __nv_bfloat16 (3). Every pair of ends
from a list of values and special words (signed zeros, subnormals, the largest, infinities, quiet and signalling NaNs with payloads and signs) with
every t of a list inside [0, 1], at its ends and outside, then 40000 random rows, half of them any words and half numbers near those of use.

    python3 -IB rows.py FOLDER     writes rows-0.txt to rows-3.txt there; gb10.txt holds the SHA-256 of each"""
import pathlib, random, struct, sys


def f32(x): return struct.unpack('<I', struct.pack('<f', x))[0]
def f64(x): return struct.unpack('<Q', struct.pack('<d', x))[0]
def f16(x): return struct.unpack('<H', struct.pack('<e', x))[0]
def bf16(x): return f32(x) >> 16


TYPES = [
    (f32, 32, [0, 0x80000000, 1, 0x807FFFFF, 0x00800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x7F800001, 0x7FFFFFFF]),
    (f64, 64, [0, 1 << 63, 1, 0x000FFFFFFFFFFFFF, 0x0010000000000000, 0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF, 0x7FF0000000000000, 0xFFF0000000000000,
               0x7FF8000000000000, 0xFFF8000000000001, 0x7FF0000000000001]),
    (f16, 16, [0, 0x8000, 1, 0x83FF, 0x0400, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0xFE01, 0x7C01, 0x7FFF]),
    (bf16, 16, [0, 0x8000, 1, 0x807F, 0x0080, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x7F81, 0x7FFF]),
]


def write(folder):
    random.seed(11)  # one generator for the four files, in this order
    for kind, (conv, width, special) in enumerate(TYPES):
        ends = [conv(x) for x in (0.0, 1.0, -1.0, 0.5, 2.0, -2.0, 3.0, 0.1, 1e-3, 1000.0, -1000.0, 65504.0 if kind == 2 else 1e30, 1.5, 0.75, 0.25, -0.5)] + special
        ts = [conv(x) for x in (0.0, -0.0, 1.0, 0.5, 0.25, 0.75, 0.1, 0.9, 0.999, 1.001, 2.0, -1.0, -0.5, 1.5, 10.0, -10.0, 1e-4, 0.3333, 0.6667)] + special
        rows = [(a, b, t) for a in ends for b in ends for t in ts]
        for _ in range(40000):
            if random.random() < 0.5:
                rows.append(tuple(random.getrandbits(width) for _ in range(3)))
            else:
                a, b = random.uniform(-100, 100), random.uniform(-100, 100)
                rows.append((conv(a), conv(b), conv(random.choice((random.random(), random.uniform(-3, 4), 1 - random.random() * 1e-3)))))
        with open(pathlib.Path(folder, f"rows-{kind}.txt"), "w") as f:
            for row in rows:
                f.write(" ".join(f"{x:0{width // 4}X}" for x in row) + "\n")


if __name__ == "__main__":
    write(sys.argv[1])
