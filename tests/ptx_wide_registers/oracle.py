# SPDX-License-Identifier: Apache-2.0
"""The records of wide.cu from PTX's rules alone: a 32-bit element loaded into a 64-bit register is sign-extended
for .s32 and zero-extended for .b32 and .u32; a store from a 64-bit register writes its low 4 bytes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forms  # noqa: E402
import generate  # noqa: E402


def input_bytes():
    z, m, out = 0x243f6a8885a308d3, (1 << 64) - 1, bytearray()
    for _ in range(generate.INPUT):
        z ^= (z << 13) & m
        z ^= z >> 7
        z ^= (z << 17) & m
        out.append((z >> 24) & 0xff)
    for w in range(generate.INPUT // 4):
        out[4 * w + 3] = (out[4 * w + 3] & 0x7f) | ((w & 1) << 7)
    return bytes(out)


def records(spellings):
    data, R = input_bytes(), generate.RECORD
    out = bytearray(b'\xa5' * (R * len(spellings)))
    for j, s in enumerate(spellings):
        n = forms.lanes(s)
        base = (j * 7 * 4 * n) % 4000 // 32 * 32
        if s.startswith('ld.'):
            slots = [(base, 0), (base + 4, 1)] if n == 1 else [(base + 4 * q, q) for q in range(n)]
            for at, slot in slots:
                v = int.from_bytes(data[at:at + 4], 'little', signed=forms.signed(s)) % (1 << 64)
                out[R * j + 8 * slot:R * j + 8 * slot + 8] = v.to_bytes(8, 'little')
        else:
            for q in range(n):
                v = int.from_bytes(data[base + 8 * q:base + 8 * q + 8], 'little') ^ 0x8000000100000000
                out[R * j + 4 * q:R * j + 4 * q + 4] = v.to_bytes(8, 'little')[:4]
    return bytes(out)
