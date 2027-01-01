# SPDX-License-Identifier: Apache-2.0
"""matrix.py OUT: suld.b and sust.b spellings for ptxas 13.5 and an sm_121a: each combination with each cache operator, every order
of the modifiers for some, and their neighbours that ptxas refuses. A line: + or -, the SASS of the surface instruction (or the error), the spelling."""
import concurrent.futures as cf, itertools, os, re, subprocess, sys, tempfile
BIN = '/usr/local/cuda-13.5/bin/'
GEOM = {'1d': 1, '2d': 2, '3d': 4, 'a1d': 2, 'a2d': 4}


def spellings():
    out = []
    for op, caches in (('suld.b', ('ca', 'cg', 'cs', 'cv', 'wb', 'wt', 'lu')), ('sust.b', ('wb', 'cg', 'cs', 'wt', 'ca', 'cv'))):
        for g, v, t, m, c in itertools.product(GEOM, ('', 'v2', 'v4'), ('b8', 'b16', 'b32', 'b64'), ('trap', 'clamp', 'zero'), ('',) + caches):
            out.append((op, [x for x in (g, c, v, t, m) if x]))
        for g, v, t, m, c in (('2d', 'v2', 'b32', 'clamp', 'cg'), ('3d', 'v4', 'b16', 'zero', caches[0]), ('a1d', '', 'b64', 'trap', caches[3]), ('1d', 'v2', 'b8', 'clamp', '')):
            for order in itertools.permutations([x for x in (g, c, v, t, m) if x]):
                out.append((op, list(order)))
        out += [(op, ['2d', 'b32']), (op, ['2d', '2d', 'b32', 'trap']), (op, ['2d', 'b32', 'trap', 'clamp']), (op, ['2d', 'cg', 'cg', 'b32', 'trap']),
                (op, ['2d', 'v2', 'v2', 'b32', 'trap']), (op, ['2d', 'b32', 'b32', 'trap']), (op, ['2d', 'v8', 'b32', 'trap']), (op, ['2d', 'b128', 'trap'])]
    seen, unique = set(), []
    for op, mods in out:
        key = op + '.' + '.'.join(mods)
        if key not in seen:
            seen.add(key), unique.append((op, mods))
    return unique


def statement(op, mods):
    n = int(next((x[1:] for x in mods if x in ('v2', 'v4', 'v8')), 1))
    g = next((x for x in mods if x in GEOM), '2d')
    vals = '{' + ', '.join(f'%v{i}' for i in range(n)) + '}'
    at = '{' + ', '.join(f'%c{i}' for i in range(GEOM[g])) + '}'
    name = op + '.' + '.'.join(mods)
    return name, (f'{name} {vals}, [%s, {at}];' if op == 'suld.b' else f'{name} [%s, {at}], {vals};'), n


def one(item):
    op, mods = item
    name, text, n = statement(op, mods)
    t = next((x for x in mods if re.fullmatch(r'b\d+', x)), 'b32')
    reg = {'b8': 'b16', 'b16': 'b16'}.get(t, t)
    ptx = (f'.version 9.0\n.target sm_121a\n.address_size 64\n.visible .entry k(.param .u64 p)\n{{\n.reg .{reg} %v<8>;\n.reg .b32 %c<4>;\n.reg .b64 %s, %a;\n'
           'ld.param.u64 %a, [p];\nld.global.u64 %s, [%a];\nld.global.v4.u32 {%c0, %c1, %c2, %c3}, [%a+16];\n')
    if op == 'suld.b':
        ptx += text + '\n' + ''.join(f'st.global.{reg} [%a+{32 + 16 * i}], %v{i};\n' for i in range(n))
    else:
        ptx += ''.join(f'ld.global.{reg} %v{i}, [%a+{32 + 16 * i}];\n' for i in range(n)) + text + '\n'
    with tempfile.TemporaryDirectory() as d:
        open(f'{d}/s.ptx', 'w').write(ptx + 'ret;\n}\n')
        r = subprocess.run([BIN + 'ptxas', '-arch=sm_121a', f'{d}/s.ptx', '-o', f'{d}/s.cubin'], capture_output=True, text=True)
        if r.returncode:
            return '-', re.sub(r'.*error *: *', '', (r.stderr.strip().splitlines() or [''])[0])[:90].replace(' ', '_'), name
        sass = subprocess.run([BIN + 'cuobjdump', '-sass', f'{d}/s.cubin'], capture_output=True, text=True).stdout
        inst = re.search(r'\b(SU(?:LD|ST)[^;]*);', sass)
        return '+', re.sub(r'\s+', '_', inst[1]) if inst else '?', name


if __name__ == '__main__':
    with cf.ThreadPoolExecutor(32) as pool, open(sys.argv[1], 'w') as f:
        for mark, sass, name in pool.map(one, spellings()):
            f.write(f'{mark} {sass} {name}\n')
