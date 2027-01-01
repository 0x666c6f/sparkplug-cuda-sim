# SPDX-License-Identifier: Apache-2.0
"""The 1,284 spellings of ATOM_ORDER_SPELLINGS (tools/inline_ptx.py): integer scalar atom and red in global, shared and shared::cta memory with
.cluster scope, with .sem and no scope, or with a scope and no .sem. One case of C++ for each (cases.inc)."""
import re
import sys
from pathlib import Path

OPS = {'add': ('u32', 's32', 'u64'), 'min': ('u32', 's32', 'u64', 's64'), 'max': ('u32', 's32', 'u64', 's64'), 'inc': ('u32',), 'dec': ('u32',),
       'and': ('b32', 'b64'), 'or': ('b32', 'b64'), 'xor': ('b32', 'b64'), 'exch': ('b32', 'b64'), 'cas': ('b32', 'b64')}
SPACES = ('global', 'shared', 'shared::cta')


def forms():
    """(opcode, is red, space, operation, type): in the order of the table's rule, each spelling once"""
    out = []
    for kind in ('atom', 'red'):
        for sem in ('', 'relaxed', 'acquire', 'release', 'acq_rel'):
            if kind == 'red' and sem in ('acquire', 'acq_rel'):
                continue
            for sc in ('', 'cta', 'cluster', 'gpu', 'sys'):
                if sem and sc in ('cta', 'gpu', 'sys') or not sem and not sc:
                    continue
                for sp in SPACES:
                    for op, tys in OPS.items():
                        if kind == 'red' and op in ('exch', 'cas'):
                            continue
                        for t in tys:
                            out.append(('.'.join(x for x in (kind, sem, sc, sp, op, t) if x), kind == 'red', sp, op, t))
    return out


def generate(path):
    lines = []
    for n, (name, red, sp, op, t) in enumerate(forms()):
        k, c, w = ('r', 'uint32_t', 4) if t.endswith('32') else ('l', 'uint64_t', 8)
        addr = '"l"(gw)' if sp == 'global' else '"r"(sw)'
        if red:
            lines.append(f'case {n}: asm volatile("{name} [%0], %1;" :: {addr}, "{k}"(({c})b) : "memory"); break;')
        elif op == 'cas':
            lines.append(f'case {n}: {{ {c} r; asm volatile("{name} %0, [%1], %2, %3;" : "={k}"(r) : {addr}, "{k}"(({c})b), "{k}"(({c})c) : "memory"); memcpy(o, &r, {w}); }} break;')
        else:
            lines.append(f'case {n}: {{ {c} r; asm volatile("{name} %0, [%1], %2;" : "={k}"(r) : {addr}, "{k}"(({c})b) : "memory"); memcpy(o, &r, {w}); }} break;')
    kinds = ', '.join('1' if sp == 'global' else '2' for _, _, sp, *_ in forms())
    wide = ', '.join('1' if t.endswith('64') else '0' for *_, t in forms())
    path.write_text('\n'.join(lines) + '\n')
    path.with_name('kinds.inc').write_text(f'constexpr unsigned kForms = {len(forms())};\n__device__ const unsigned char kKind[kForms] = {{{kinds}}};\n'
                                           f'static const unsigned char kWide[kForms] = {{{wide}}};\n')


if __name__ == '__main__':
    generate(Path(sys.argv[1]))
