# SPDX-License-Identifier: Apache-2.0
"""The records of generic.cu from PTX's rules alone: a load moves its element bytes from its space into each
register, sign-extending signed elements and zero-extending the others to the register's width; a store writes the
low bytes of each register into its space's slot, whose other bytes stay as the space had them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forms  # noqa: E402
import generate as g  # noqa: E402

WIDTH = {'h': 2, 'r': 4, 'l': 8, 'f': 4, 'd': 8}
MASKS = (0x00, 0x5a, 0xc3)


def input_bytes():
    z, m, out = 0x243f6a8885a308d3, (1 << 64) - 1, bytearray()
    for _ in range(8192):
        z ^= (z << 13) & m
        z ^= z >> 7
        z ^= (z << 17) & m
        out.append((z >> 24) & 0xff)
    return bytes(out)


def records():
    data = input_bytes()
    spellings = forms.scope()
    spaces = [bytes(b ^ mask for b in data[:4096]) for mask in MASKS]
    out = bytearray(b'\xa5' * (g.RECORD * 3 * len(spellings)))
    for r in range(3 * len(spellings)):
        j, space = divmod(r, 3)
        s = spellings[j]
        n, letter, width = forms.shape(s)
        element, reg = width // 8, WIDTH[forms.kind(s, r)]
        at = g.RECORD * r
        if s.startswith('ld.'):
            o = g.offset(j)
            for q in range(n):
                value = int.from_bytes(spaces[space][o + q * element:o + (q + 1) * element], 'little',
                                       signed=letter == 's')
                out[at + 8 * q:at + 8 * q + reg] = (value % (1 << 8 * reg)).to_bytes(reg, 'little')
        else:
            slot = bytearray(spaces[space][g.slot(r):g.slot(r) + 16])
            for q in range(n):
                src = 4096 + (16 * r + 8 * q) % 4000
                slot[q * element:(q + 1) * element] = data[src:src + element]
            out[at:at + 16] = slot
    return bytes(out)
