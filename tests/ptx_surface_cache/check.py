# SPDX-License-Identifier: Apache-2.0
"""suld.b and sust.b with a cache operator and their modifiers in any order, as ptxas 13.5 takes them for an sm_121a, against a GB10.
README.md says what each part holds.

check.py replay|gb10|statements|orders|faults CXX OPT LIBRARY"""
import collections
import re
import resource
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SURFACE = ROOT / 'tests/ptx_surface'
# Each build gives every suld.b and sust.b of tests/ptx_surface one cache operator, and its modifiers one order
WAYS = [('ca', 'wb', lambda g, c, v, t, m: [m, t, v, c, g]), ('cg', 'cg', lambda g, c, v, t, m: [c, g, v, t, m]),
        ('cs', 'cs', lambda g, c, v, t, m: [g, v, t, m, c]), ('cv', 'wt', lambda g, c, v, t, m: [t, m, g, c, v])]
FAULTS = {  # changes of tools/inline_ptx.py, and the part that must then fail
    'every mode read as .clamp': ("        load, geometry, cache, mode = m[1] == 'ld', found['geometry'], found.get('cache'), found['mode']\n",
                                              "        load, geometry, cache, mode = m[1] == 'ld', found['geometry'], found.get('cache'), 'clamp'\n", 'replay'),
    'every mode read as .zero': ("        load, geometry, cache, mode = m[1] == 'ld', found['geometry'], found.get('cache'), found['mode']\n",
                                 "        load, geometry, cache, mode = m[1] == 'ld', found['geometry'], found.get('cache'), 'zero'\n", 'gb10'),
    'a store operator on a load': ("        require(not cache or cache in (('ca', 'cg', 'cs', 'cv') if load else ('wb', 'cg', 'cs', 'wt')), f'.{cache} is no cache operator of su{m[1]}')\n", '', 'statements'),
    'one kind twice': ("            require(kind not in found, f'two {kind} modifiers')\n", '', 'statements'),
}


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=600, **more)


def spelling(m, way):
    """suld.b.2d.v2.b32.clamp in the cache operator and order of a way"""
    load_op, store_op, order = WAYS[way]
    op, rest = m[1], m[2]
    parts = rest.split('.')
    g, t, mode = parts[0], parts[-2], parts[-1]
    v = parts[1] if len(parts) == 4 else ''
    return op + '.' + '.'.join(x for x in order(g, load_op if op == 'suld.b' else store_op, v, t, mode) if x)


def build(work, way, tool=ROOT / 'tools/inline_ptx.py'):
    surface = runpy.run_path(str(SURFACE / 'check.py'), run_name='ptx_surface')
    cxx, opt, library = sys.argv[2:]
    folder = work / f'way{way}'
    folder.mkdir(exist_ok=True)
    (folder / 'access.cu').write_text(surface['make'].source())
    (folder / 'run.cpp').write_text((ROOT / 'tests/surface/run.cpp').read_text())
    raw, low = folder / 'raw.ii', folder / 'low.ii'
    flags = surface['FLAGS']
    run(cxx, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', folder / 'run.cpp', '-o', raw, check=True)
    text, n = re.subn(r'\b(su(?:ld|st)\.b)\.((?:1d|2d|3d|a1d|a2d)(?:\.v[24])?\.b(?:8|16|32|64)\.(?:trap|clamp|zero))\b', lambda m: spelling(m, way), raw.read_text())
    assert n > 100, n
    raw.write_text(text)
    run(sys.executable, '-IB', tool, raw, '-o', low, '--strict', check=True)
    run(cxx, *flags, f'-O{opt}', '-c', low, '-o', folder / 'low.o', check=True)
    run(cxx, '-pthread', folder / 'low.o', Path(library).resolve(), '-ldl', '-o', folder / 'program', check=True)
    return folder / 'program', surface, n


def replay(work, tool=ROOT / 'tools/inline_ptx.py'):
    """The reads and writes of tests/ptx_surface, each with a cache operator and in another order of its modifiers, give the GB10's digests"""
    wrong = []
    for way in range(len(WAYS)):
        program, surface, n = build(work, way, tool)
        for shape in surface['SHAPES']:
            data = run(program, surface['SHAPES'].index(shape), stdout=subprocess.PIPE).stdout
            wrong += [name for name, stream in surface['CPP']['split'](data, shape).items() if not surface['CPP']['matches'](stream, surface['WANT'][name])]
        if tool == ROOT / 'tools/inline_ptx.py':
            assert not wrong, (way, wrong)
            print(f'.{WAYS[way][0]} loads and .{WAYS[way][1]} stores, {n} statements in another order: the digests of the GB10')
    return wrong


# The accesses whose forms the texture engine of main takes on 16-byte texels: an access of one texel. Emu Surface's EMU-SURF-ACCESS-WIDTHS-01
# makes it take 1 to 16 bytes on any texel; then this is (1, 2, 4, 8, 16), and every row of gb10/expected.txt counts.
SIZES = (16,)


def gb10(work, tool=ROOT / 'tools/inline_ptx.py'):
    """The forms of Emu Surface's GB10 evidence (gb10/, gpuq 3063 and 3077, byte-identical), as they are, through the translator: each row that
    the engine can run is the GB10's, and each cache operator gives the bytes of its plain form"""
    evidence = HERE / 'gb10'
    assert all(line.split()[0] == __import__('hashlib').sha256((evidence / line.split()[1]).read_bytes()).hexdigest()
               for line in (evidence / 'SHA256SUMS').read_text().splitlines()), 'gb10/ is not the sealed bundle'
    generator, compare = runpy.run_path(str(evidence / 'gen.py'), run_name='gen'), runpy.run_path(str(evidence / 'compare.py'), run_name='compare')
    folder = work / 'gb10'
    folder.mkdir(exist_ok=True)
    forms = list(generator['forms']())
    (folder / 'cases.inc').write_text('\n'.join(generator['case'](i, *f) for i, f in enumerate(forms)) + '\n')
    surface = runpy.run_path(str(SURFACE / 'check.py'), run_name='ptx_surface')
    cxx, opt, library = sys.argv[2:]
    raw, low, program = folder / 'raw.ii', folder / 'low.ii', folder / 'replay'
    flags = surface['FLAGS'] + [f'-I{evidence}', f'-I{folder}']
    run(cxx, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'replay.cpp', '-o', raw, check=True)
    run(sys.executable, '-IB', tool, raw, '-o', low, '--strict', check=True)
    run(cxx, *flags, f'-O{opt}', '-c', low, '-o', folder / 'low.o', check=True)
    run(cxx, '-pthread', folder / 'low.o', Path(library).resolve(), '-ldl', '-o', program, check=True)
    log = ''.join(run(program, size, stdout=subprocess.PIPE, text=True, check=True).stdout for size in SIZES).splitlines()
    table = {s: row for s, row in compare['expected'](evidence / 'expected.txt').items()
             if next(f[3] * f[4] // 8 for f in forms if f[6] == s) in SIZES}
    bad = compare['check'](table, compare['rows'](log))
    if tool != ROOT / 'tools/inline_ptx.py':
        return bad
    assert not bad, bad[:5]
    cached = sum(1 for s, (base, _) in table.items() if base != s)
    print(f'{len(table)} rows of the GB10 evidence ({cached} with a cache operator, each the bytes of its plain form), of accesses of {SIZES} bytes')
    return bad


def statements(_, tool=ROOT / 'tools/inline_ptx.py'):
    """The translator takes exactly what ptxas takes of the 3,284 spellings of ptxas.txt"""
    t = runpy.run_path(str(tool))
    count, wrong = collections.Counter(), []
    for line in (HERE / 'ptxas.txt').read_text().splitlines():
        mark, _, name = line.split(' ')
        op, mods = name[:6], name[7:].split('.')
        n = int(next((x[1:] for x in mods if x in ('v2', 'v4', 'v8')), 1))
        width = next((x for x in mods if re.fullmatch(r'b\d+', x)), 'b32')
        kind = {'b8': 'h', 'b16': 'h', 'b32': 'r', 'b64': 'l'}.get(width, 'r')
        dims = {'1d': 1, '2d': 2, '3d': 4, 'a1d': 2, 'a2d': 4}[next((x for x in mods if x in ('1d', '2d', '3d', 'a1d', 'a2d')), '2d')]
        values = '{' + ', '.join(f'%{i}' for i in range(n)) + '}'
        if op == 'suld.b':
            text = f'{name} {values}, [%{n}, {{{", ".join(f"%{n + 1 + i}" for i in range(dims))}}}];'
            ends = ', '.join(f'"={kind}"(v{i})' for i in range(n)), ', '.join(['"l"(s)'] + [f'"r"(x{i})' for i in range(dims)])
        else:
            text = f'{name} [%0, {{{", ".join(f"%{1 + i}" for i in range(dims))}}}], {{{", ".join(f"%{1 + dims + i}" for i in range(n))}}};'
            ends = '', ', '.join(['"l"(s)'] + [f'"r"(x{i})' for i in range(dims)] + [f'"{kind}"(v{i})' for i in range(n)])
        try:
            t['translate'](f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{text}" : {ends[0]} : {ends[1]});', True)
            taken = '+'
        except t['Refuse']:
            taken = '-'
        count[mark, taken] += 1
        if taken != mark:
            wrong.append(name)
    if tool != ROOT / 'tools/inline_ptx.py':
        return wrong
    assert not wrong, wrong[:10]
    print(f'{sum(count.values())} spellings: the translator takes the {count["+", "+"]} that ptxas takes, and refuses the {count["-", "-"]} that it refuses')


def orders(_):
    """ptxas gives every order of the modifiers the same SASS, so an order changes nothing on a GB10"""
    by = collections.defaultdict(set)
    for line in (HERE / 'ptxas.txt').read_text().splitlines():
        mark, sass, name = line.split(' ')
        if mark == '+':
            by[(name[:6], frozenset(name[7:].split('.')))].add(sass)
    several = {k: v for k, v in by.items() if len(v) > 1}
    assert not several, list(several)[:3]
    print(f'{len(by)} sets of modifiers: each order of one set has the same SASS')


def faults(work):
    source = (ROOT / 'tools/inline_ptx.py').read_text()
    for i, (what, (old, new, part)) in enumerate(FAULTS.items()):
        assert source.count(old) == 1, what
        tool = work / f'inline_ptx{i}.py'
        tool.write_text(source.replace(old, new))
        found = {'replay': replay, 'gb10': gb10, 'statements': statements}[part](work, tool)
        assert found, what
        print(f'{what}: {part} fail ({len(found)})')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='ptx-surface-cache-') as folder:
        {'replay': replay, 'gb10': gb10, 'statements': statements, 'orders': orders, 'faults': faults}[sys.argv[1]](Path(folder))
