# SPDX-License-Identifier: Apache-2.0
"""The 261 cache-operator spellings on a generic address, written out apart from the translator:
ld.{ca,cg,cs,lu,cv} and st.{wb,cg,cs,wt} of b16, b32 and the s/u/f types, scalars, .v2 and .v4 of at most 16 bytes
(no vectors of b types), as tools/inline_ptx.py's CACHE table has them since #248."""
import re

FIELDS = ('b16', 'b32', 's8', 's16', 's32', 's64', 'u8', 'u16', 'u32', 'u64', 'f32', 'f64')
SPACES = ('global', 'shared', 'local')


def scope():
    out = []
    for head, ops in (('ld', ('ca', 'cg', 'cs', 'lu', 'cv')), ('st', ('wb', 'cg', 'cs', 'wt'))):
        for op in ops:
            for field in FIELDS:
                width = int(field[1:]) // 8
                for n, vec in ((1, ''), (2, 'v2.'), (4, 'v4.')):
                    if (field[0] == 'b' and n > 1) or n * width > 16:
                        continue
                    out.append(f'{head}.{op}.{vec}{field}')
    return out


def shape(spelling):
    m = re.search(r'\.(?:v(\d)\.)?([bsuf])(\d+)$', spelling)
    return int(m[1] or 1), m[2], int(m[3])


def kind(spelling, j):
    """The inline-asm register of statement j: 8/16-bit elements take 16-, 32- and 64-bit registers in turn, FP32 an
    FP or 32-bit one, FP64 an FP or 64-bit one."""
    n, letter, width = shape(spelling)
    if letter == 'f':
        return ('fr' if width == 32 else 'dl')[j % 2]
    options = {8: 'hrl', 16: 'hrl', 32: 'r', 64: 'l'}[width]
    return options[j % len(options)]
