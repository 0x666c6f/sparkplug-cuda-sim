# SPDX-License-Identifier: Apache-2.0
"""The 144 memory-ordered 8-bit ld/st forms (b8, u8, s8 at cta, cluster, gpu and sys scope in global, shared and shared::cta memory), each with a data
register of 16, 32 and 64 bits: 432 cases, and one case of C++ for each (cases.inc)."""
from pathlib import Path
import sys

TYPES = ('b8', 'u8', 's8')
REGS = (('h', 'uint16_t', 2), ('r', 'uint32_t', 4), ('l', 'uint64_t', 8))
SCOPES = ('cta', 'cluster', 'gpu', 'sys')
SPACES = ('global', 'shared', 'shared::cta')


def forms():
    """(opcode, is a load, space, type): the 144 forms"""
    return [(f'{d}.{sem}.{scope}.{sp}.{t}', d == 'ld', sp, t)
            for d, sems in (('ld', ('relaxed', 'acquire')), ('st', ('relaxed', 'release'))) for sem in sems
            for scope in SCOPES for sp in SPACES for t in TYPES]


def cases():
    """(opcode, is a load, space, type, constraint, C type, register bytes): each form with each register"""
    return [(op, load, sp, t, k, c, w) for op, load, sp, t in forms() for k, c, w in REGS]


def generate(path):
    lines = []
    for n, (op, load, sp, t, k, c, w) in enumerate(cases()):
        addr = ('"l"(gsrc)' if load else '"l"(gdst)') if sp == 'global' else ('"r"(ssrc)' if load else '"r"(sdst)')
        if load:
            lines.append(f'case {n}: {{ {c} r; asm volatile("{op} %0, [%1];" : "={k}"(r) : {addr} : "memory"); memcpy(o, &r, {w}); }} break;')
        else:
            lines.append(f'case {n}: {{ {c} v = {c}(wide); asm volatile("{op} [%0], %1;" :: {addr}, "{k}"(v) : "memory"); }} break;')
    kinds = ', '.join('0' if load else ('1' if sp == 'global' else '2') for _, load, sp, *_ in cases())
    path.write_text('\n'.join(lines) + '\n')
    path.with_name('kinds.inc').write_text(f'constexpr unsigned kCases = {len(cases())};\n__device__ const unsigned char kKind[kCases] = {{{kinds}}};\n')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
