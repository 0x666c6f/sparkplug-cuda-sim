"""The coverage table of README.md, measured from the tree.

    python3 tools/coverage.py --write     regenerate coverage/evidence.tsv and the table
    python3 tools/coverage.py --check     fail if either is not what the tree gives

coverage/README.md says what each count means and what to do in a pull request. It needs g++ and no CUDA toolkit: the
declarations of CUDA were read once by tools/coverage_inventory.py. After a merge with conflicts in the table or in
evidence.tsv, --write alone resolves both: it reads neither side as an answer."""
import argparse, concurrent.futures, functools, glob, hashlib, json, os, re, subprocess, sys, tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEGIN, END = '<!-- coverage:begin, written by tools/coverage.py -->', '<!-- coverage:end -->'
# family: title, counted by name or by declaration, whether a name in the code of a test is a use of it
FAMILIES = {
    'runtime': ('Runtime API, `cuda_runtime_api.h`', 'names', True),
    'driver': ('Driver API, `cuda.h`', 'names', True),
    'scalar': ('Scalar functions: integers, conversions, rounding modes, FP32 and FP64', 'names', True),
    'fast-math': ('Fast math and debugging: `__sinf`, `__powf`, `__brkpt`', 'names', True),
    'math-fp32': ('Device math of `<math.h>`, FP32', 'names', True),
    'math-fp64': ('Device math of `<math.h>`, FP64', 'names', True),
    'fp16-bf16': ('FP16 and BF16 functions', 'names', True),
    'simt': ('Warps, votes, barriers, atomics, fences, address spaces', 'names', True),
    'clusters': ('Clusters', 'names', True),
    'textures': ('Texture functions', 'names', True),
    'surfaces': ('Surface functions', 'names', True),
    'small-floats': ('FP4, FP6 and FP8 conversions', 'names', True),
    'small-float-classes': ('FP4, FP6 and FP8 classes: constructors, conversions, assignments', 'declarations', False),
    'fp16-bf16-classes': ('FP16 and BF16 classes and operators', 'declarations', False),
    'vectors': ('Vector types and `make_` functions', 'declarations', True),
    'wmma': ('WMMA, `nvcuda::wmma` of `mma.h`', 'declarations', False),
    'groups': ('Cooperative Groups', 'declarations', False),
    'pipelines': ('Pipelines and barriers, `cuda_pipeline.h` and `cuda_awbarrier.h`', 'declarations', False),
}
STATEMENTS = {  # lists of statements that ptxas takes for sm_121a: + if the translator takes it
    'tests/cuda_ptx/statements.txt': 'PTX `sm_121a`: statements of `<cuda/ptx>`',
    'tests/ptx_texture/statements.txt': 'PTX `sm_121a`: `tex`, `tld4` and `txq`',
}
APART = {'cuda_tile.h', 'ptx_traps.h', 'shared_races.h', 'channel_descriptor.h', 'fp16_family.h', 'texture_indirect_functions.h'}  # not to be included, not alone, or C++20 only
NO_SWITCH = {'CUDA_EMU_SHARED_RACES', 'CUDA_EMU_NO_KERNEL', 'CUDA_EMU_NVCC', 'CUDA_EMU_BALLOT_INT', 'CUDA_EMU_CORE_TYPES_ONLY'}
ONE_GPU = re.compile(r'Peer|Multicast|MultiDevice|P2P')
HOST = 'cuda_emu_'  # device_math.h puts this in front of a name that the C library has too
HELP = ('#include <type_traits>\n#include <utility>\n'
        'template <class A> struct only { template <class U, class = std::enable_if_t<std::is_same<U, A>::value>> operator U() const; };\n'
        'template <class T> T some();\nstruct nothing { __device__ void operator()(int) const {} }; struct next { __device__ int operator()(int x) const { return x + 1; } };\n')
CONTROL = ('scalar', 'nothing_has_this_name', '', '', 'int(int)')


class Wrong(Exception):
    pass


def rows_of(path, width):
    rows = [tuple(l.split('\t')) for l in path.read_text().splitlines()]
    if bad := [r for r in rows if len(r) != width]: raise Wrong(f'{path.name}: not {width} columns: {bad[0]}')
    return rows


def line(number, name, probe, macros):
    """The line of C++ that compiles if the emulator has the declaration."""
    if re.match(r'static_assert|namespace|inline', probe): return probe.replace('@', str(number))
    if '(' not in probe: return f'namespace n{number} {{ using ::{name}; }}'
    result, args = re.match(r'(.*?)\((.*)\)$', probe).groups()
    if name not in macros: return f'static_assert(sizeof(static_cast<{result} (*)({args})>(&::{name})));'
    call = ', '.join(f'some<{a.strip()}>()' for a in args.split(',') if a.strip())  # a macro has no type to compare
    return f'template <int> void m{number}() {{ {name}({call}); }} template void m{number}<0>();'


def compiler(root, source, *more):
    emu = root / 'emu'
    return subprocess.run(['g++', '-std=c++17', '-w', '-fmax-errors=0', f'-I{emu}', f'-I{emu / "include"}', *more, '-x', 'c++', '-'],
                          input=source, text=True, capture_output=True, env={**os.environ, 'LC_ALL': 'C'})


def declared(root, inventory):
    """The rows that compile against the emulator with every header and switch of it."""
    emu = root / 'emu'
    names = sorted(p.name for p in [*emu.glob('*.h'), *(emu / 'include').glob('*.h')] if p.name not in APART)
    first = ['nvcc.h', 'cuda_runtime.h', 'cuda_fp16.h']
    names = first + [n for n in names if n not in first and n != 'device_math.h'] + ['cooperative_groups/reduce.h', 'cooperative_groups/scan.h', 'device_math.h']
    text = '\n'.join(p.read_text() for p in sorted(emu.rglob('*.h')))
    own = set(re.findall(r'^\s*#\s*undef\s+(CUDA_EMU_\w+)', text, re.M))
    switches = set(re.findall(r'(?:ifdef|if|elif|defined\s*\(?|\|\||&&)\s*!?\s*(?:defined\s*\(?\s*)?(CUDA_EMU_\w+)', text)) - own - NO_SWITCH
    head = ''.join(f'#define {s}\n' for s in sorted(switches) if not s.endswith('_H')) + '#define __NV_NO_VECTOR_DEPRECATION_DIAG\n'
    include = lambda names: ''.join(f'#include "{n}"\n' for n in names)
    r = compiler(root, head + include(names), '-E', '-dM')
    if r.returncode:  # a header that is a fragment
        with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
            alone = list(pool.map(lambda n: compiler(root, head + include([n]), '-fsyntax-only').returncode == 0, names))
        raise Wrong(f'these headers do not compile alone, list them in APART of tools/coverage.py: {[n for n, ok in zip(names, alone) if not ok]}\n{r.stderr[:600]}')
    macros = dict(re.findall(r'#define (\w+)(?:\([^)]*\))? ?(.*)', r.stdout))
    rows, source = [*inventory, CONTROL], head + include(names) + HELP
    start = source.count('\n') + 1
    for i, (family, name, _, _, probe) in enumerate(rows):
        if family == 'math-fp64': source += 'static_assert(false);\n'  # the C library's, on every host
        elif family == 'math-fp32' and name in macros: source += f'static_assert({"true" if macros[name] == HOST + name else "false"});\n'
        elif family == 'math-fp32' and not re.fullmatch(r'r?normf', name): source += 'static_assert(false);\n'
        else: source += line(i, name, probe, {n for n in macros if n == name}) + '\n'
    bad, last, other = set(), None, []
    for l in compiler(root, source, '-fsyntax-only').stderr.splitlines():
        if q := re.match(r'<stdin>:(\d+):\d+:\s+required from here', l): last = int(q[1])
        elif q := re.match(r'(.*?):(\d+):(?:\d+:)? (?:fatal )?error: ', l):
            at = int(q[2]) if q[1] == '<stdin>' else last
            if at is None or at < start: other.append(l)
            else: bad.add(at - start)
            last = None
    if other: raise Wrong(f'the headers of the emulator do not compile together: {other[:3]}')
    if len(rows) - 1 not in bad: raise Wrong('a name that nothing has was found: the measurement is void')
    return {r[:3] for i, r in enumerate(inventory) if i not in bad}


def code(path):
    t = path.read_text(errors='replace')
    if path.suffix == '.py': return re.sub(r'#[^\n]*', '', t)
    return re.sub(r'//[^\n]*', '', re.sub(r'/\*.*?\*/', ' ', t, flags=re.S))


def plain(name):
    """A name of the C APIs without its version and stream suffix."""
    return re.sub(r'(_v\d+)?(_ptsz|_ptds)?$', '', name) if re.match(r'cu(da)?[A-Z]', name) else name


@functools.lru_cache(None)
def facts(path, size, changed):
    """Of one file of a test: the names in its code, those that it compares with a GB10, and the headers of libcu++ that it includes."""
    path, used, gb10, headers = Path(path), set(), set(), set()
    if path.suffix in ('.cpp', '.cu', '.cuh', '.h', '.py', '.inc'):
        t = code(path)
        used, headers = set(re.findall(r'\w+', t)), set(re.findall(r'<(cuda/[\w./]+)>', t))
        if path.name.startswith('gb10_parity_') and path.suffix in ('.cu', '.cpp'): gb10 = {w for w in used if re.match(r'cu(da)?[A-Z]', w)}  # its whole output is held to a GB10's
    elif re.match(r'(golden|gb10).*\.txt$', path.name):  # a line with a name and a digest of a GB10's answers
        for l in path.read_text(errors='replace').splitlines():
            words = re.findall(r'\w+', l)
            if any(re.fullmatch(r'[0-9a-f]{16}|[0-9a-f]{64}', w) for w in words): gb10.update(words)
    return used | {plain(w) for w in used}, gb10 | {plain(w) for w in gb10}, headers


def cmake_inputs(root):
    """A digest of every CMakeLists.txt and *.cmake of the tree: what decides which tests CTest has."""
    h = hashlib.sha256()
    for d, dirs, files in os.walk(root, followlinks=True):
        dirs[:] = sorted(x for x in dirs if x not in ('.git', 'build'))
        for f in sorted(files):
            if f == 'CMakeLists.txt' or f.endswith('.cmake'):
                p = os.path.join(d, f); h.update(os.path.relpath(p, root).encode() + b'\0' + Path(p).read_bytes() + b'\0')
    return h.hexdigest()


@functools.lru_cache(None)
def _registered(digest, root):
    """The tests CTest has in this tree (configured as CI does, with fixtures), and what each one runs: the folders of tests/
    that its command, its working folder or the sources of the executable it starts lie in. A word in a CMake file is not a test."""
    bases = {os.path.abspath(root), os.path.realpath(root)}
    def rel(x):
        for base in bases:
            r = os.path.relpath(os.path.normpath(x), base)
            if not r.startswith('..'): return r
        return ''
    with tempfile.TemporaryDirectory(prefix='coverage-ctest-') as b:
        q = Path(b, '.cmake/api/v1/query'); q.mkdir(parents=True); (q / 'codemodel-v2').touch()
        c = subprocess.run(['cmake', '-S', root, '-B', b, '-DCMAKE_BUILD_TYPE=Release', '-DCUDA_EMULATOR_FIXTURES=ON'], capture_output=True, text=True, timeout=600)
        if c.returncode:
            err = next((l for l in (c.stdout + c.stderr).splitlines() if 'Error' in l), 'configure failed')
            raise Wrong(f'CMake does not configure this tree, so no test can count: {err[:200]}')
        s = subprocess.run(['ctest', '--test-dir', b, '--show-only=json-v1'], capture_output=True, text=True, timeout=300)
        if s.returncode: raise Wrong('ctest cannot list the tests of this tree')
        tests = json.loads(s.stdout)['tests']
        rep = Path(b, '.cmake/api/v1/reply'); idx = json.loads(sorted(rep.glob('index-*.json'))[-1].read_text())
        cm = json.loads((rep / next(o['jsonFile'] for o in idx['objects'] if o['kind'] == 'codemodel')).read_text())
        sources = {}
        for cfg in cm['configurations']:
            for t in cfg['targets']:
                tj = json.loads((rep / t['jsonFile']).read_text())
                for a in tj.get('artifacts', []):
                    sources[os.path.normpath(os.path.join(b, a['path']))] = [x['path'] for x in tj.get('sources', [])]
        written = {}   # CTest leaves the command out of its list while the executable is not built: read it where CMake wrote it
        for f in Path(b).rglob('CTestTestfile.cmake'):
            for l in f.read_text(errors='replace').splitlines():
                if m := re.match(r'add_test\((\[(=*)\[.*?\]\2\]|\S+) (.*)\)$', l):
                    name = re.sub(r'^\[(=*)\[(.*)\]\1\]$', r'\2', m[1])
                    written[name] = [re.sub(r'\\(.)', r'\1', x) for x in re.findall(r'"((?:[^"\\]|\\.)*)"', m[3])]
        for t in tests:
            if not t.get('command'): t['command'] = written.get(t['name'], [])
        names = [t['name'] for t in tests]
        if len(names) != len(set(names)): raise Wrong('CTest has a test name twice')
        folders, ran = {}, set()
        for t in tests:
            out = set()
            for v in list(t.get('command') or []) + [p['value'] for p in t.get('properties') or [] if p['name'] == 'WORKING_DIRECTORY']:
                if not isinstance(v, str): continue
                rv = os.path.normpath(v)
                for x in [rv] + [y if os.path.isabs(y) else os.path.join(root, y) for y in sources.get(rv, [])]:
                    r = rel(x)
                    if r.startswith('tests/') and '/' in r[6:]: out.add('/'.join(r.split('/')[:2]))
                    if r.startswith('tests/'): ran.add(r)
            folders[t['name']] = frozenset(out)
    return folders, frozenset(ran)


def registered(root):
    """Configured once for each content of the CMake files: the answer holds paths relative to the tree only."""
    return _registered(cmake_inputs(root), str(root))


def bindings(root, folders):
    """coverage/bindings.tsv: FILE<TAB>TESTS. A file of GB10 answers counts only through registered tests that were seen to
    fail when the file was changed (tools/coverage_bindings.py measures it) and that still run its folder."""
    out, f = {}, root / 'coverage/bindings.tsv'
    for l in (f.read_text().splitlines() if f.exists() else []):
        path, names = l.split('\t')
        fixture = '/'.join(path.split('/')[:2])
        names = names.split(',')
        if names != ['-'] and all(fixture in folders.get(n, ()) for n in names): out[path] = names
    return out


ANSWERS = re.compile(r'(golden|gb10).*\.(txt|json)$')


class Tests:
    """What the tests of this tree use, and what they compare with a GB10."""
    def __init__(self, root):
        self.root = root
        self.folders, self.ran = registered(root)
        self.run_by = defaultdict(set)
        for n, fs in self.folders.items():
            for x in fs: self.run_by[x].add(n)
        self.bound = bindings(root, self.folders)
        self.used, self.gb10, self.headers = defaultdict(set), defaultdict(set), set()
        for d in sorted(p for p in (root / 'tests').iterdir() if p.is_dir()):
            if f'tests/{d.name}' not in self.run_by: continue  # no registered test runs it
            for f in sorted(p for p in d.resolve().rglob('*') if p.is_file()):
                used, gb10, headers = facts(str(f), f.stat().st_size, f.stat().st_mtime_ns)
                rel = f'tests/{d.name}/{f.relative_to(d.resolve())}'
                if gb10 and ANSWERS.match(f.name) and rel not in self.bound: gb10 = set()        # answers no registered test compares
                if gb10 and f.name.startswith('gb10_parity_') and rel not in self.ran: gb10 = set()  # a source that no registered test runs
                for n in used: self.used[n].add(f'tests/{d.name}')
                for n in gb10: self.gb10[n].add(f'tests/{d.name}')
                self.headers |= headers

    def has(self, fixture, name, parts=3):
        """The code of a fixture has a name, whole or put together by ## of up to three parts of four letters and more."""
        return fixture in self.used[name] or parts > 1 and any(
            fixture in self.used[name[:i]] and self.has(fixture, name[i:], parts - 1) for i in range(4, len(name) - 3))

    def runs(self, fixture):
        return (self.root / fixture).is_dir() and fixture in self.run_by


def claims(root, tests, by_family):
    """coverage/claims/*.txt: what a digest over a whole launch holds, which no line names."""
    used, gb10 = defaultdict(set), defaultdict(set)
    for f in sorted((root / 'coverage/claims').glob('*.txt')):
        head, body = {}, []
        for l in f.read_text().splitlines():
            if m := re.match(r'(fixture|answers|family|state): (.+)$', l): head[m[1]] = m[2]
            elif l and l[0] != '#': body.append(l)
        where = f'coverage/claims/{f.name}'
        if set(head) - {'answers'} != {'fixture', 'family', 'state'} or head['state'] not in ('gb10', 'tested') or head['family'] not in by_family:
            raise Wrong(f'{where}: needs fixture, family and state, which is gb10 or tested')
        fixture, entries = head['fixture'], by_family[head['family']]
        if not tests.runs(fixture): raise Wrong(f'{where}: CTest does not run {fixture}')
        if head['state'] == 'gb10' and not ('answers' in head and (root / fixture / head['answers']).is_file() and (root / fixture / head['answers']).stat().st_size):
            raise Wrong(f'{where}: {fixture} has no file {head.get("answers")} with the answers of a GB10')
        compared = head['state'] == 'gb10' and f'{fixture}/{head["answers"]}' in tests.bound   # else no GB10 credit: nothing registered compares
        for l in body:
            hits = [e for e in entries if re.fullmatch(re.escape(l).replace(r'\*', '.*'), e)] if '*' in l else [l] * (l in entries)
            if not hits: raise Wrong(f'{where}: {l} is not in the inventory of {head["family"]}')
            for e in hits:
                if '*' not in l and FAMILIES[head['family']][2] and not tests.has(fixture, e): raise Wrong(f'{where}: no code of {fixture} has {e}')
                used[head['family'], e].add(fixture)
                if compared: gb10[head['family'], e].add(fixture)
    return used, gb10


def measure(root, has=None):
    """(lines of evidence.tsv, lines of the table and the notes under it). has: the rows that compile, if known."""
    folder = root / 'coverage'
    inventory = rows_of(folder / 'inventory.tsv', 5)
    if inventory != sorted(set(inventory)) or {r[0] for r in inventory} != set(FAMILIES): raise Wrong('inventory.tsv: not sorted, twice the same, or a family is unknown or empty')
    has = declared(root, inventory) if has is None else has
    limits = {r[0]: r[1] for r in rows_of(folder / 'limits.tsv', 3)}
    entries = defaultdict(lambda: defaultdict(list))
    for r in inventory: entries[r[0]][r[1] if FAMILIES[r[0]][1] == 'names' else r[2]].append(r)
    if wrong := [n for n in limits if n not in entries['runtime'] and n not in entries['driver']]: raise Wrong(f'limits.tsv: not in the inventory: {wrong}')
    tests = Tests(root)
    used, gb10 = claims(root, tests, entries)
    old = {}  # a fixture that was named and still holds stays named, so a new test changes no line that was right
    if (folder / 'evidence.tsv').exists():
        for l in (folder / 'evidence.tsv').read_text().splitlines():
            if len(q := l.split('\t')) == 5: old.setdefault((q[0], q[1]), set()).update(q[3:])
    ledger, count, table = [], defaultdict(lambda: defaultdict(int)), []
    for family in sorted(FAMILIES):
        for e, rows in sorted(entries[family].items()):
            here, by_name, name = sum(r[:3] in has for r in rows), FAMILIES[family][2], rows[0][1]
            G = (gb10[family, e] | (tests.gb10[name] if by_name else set())) if here and e not in limits else set()
            E = (used[family, e] | (tests.used[name] if by_name else set()) | G) if here else set()
            pick = lambda s: min(s & old.get((family, e), set()) or s, default='-')
            ledger.append(f'{family}\t{e}\t{here}/{len(rows)}\t{pick(E)}\t{limits[e] if here and e in limits else pick(G)}')
            for k, v in (('all', 1), ('declared', here > 0), ('used', bool(E)), ('gb10', bool(G)), ('limited', bool(here) and e in limits), ('rows', len(rows)), ('exact', here)): count[family][k] += v
    part = lambda n, of: f'{n:,} / {of:,} ({n * 1000 // of / 10}%)'  # rounded down: 100% is all of them
    table = ['| Family | Counted | Compiles | Exercised | Equal to a GB10 | Gaps |', '|---|---|---:|---:|---:|---|']
    for family, (title, unit, _) in FAMILIES.items():
        c = count[family]
        gaps = [f'{n:,} {what}' for n, what in ((c['all'] - c['declared'], 'absent'), (c['declared'] - c['used'], 'not exercised'), (c['used'] - c['gb10'] - c['limited'], 'without GB10 answers'), (c['limited'], 'that the driver of the test machine lacks')) if n]
        if c['exact'] != c['rows'] and c['rows'] != c['all']: gaps.insert(0, f'{c["exact"]:,} of {c["rows"]:,} overloads')
        table.append(f'| {title} | {unit} | {part(c["declared"], c["all"])} | {part(c["used"], c["all"])} | {part(c["gb10"], c["all"])} | {", ".join(gaps) or "none"} |')
    for name, title in STATEMENTS.items():
        s = [l[0] for l in (root / name).read_text().splitlines() if l]
        if set(s) - {'+', '-'}: raise Wrong(f'{name}: a line without + or -')
        table.append(f'| {title} | statements | {part(s.count("+"), len(s))} | not counted | not counted | {s.count("-"):,} refused |')
    table.append('| PTX `sm_121a`: the whole instruction set | forms | unknown | unknown | unknown | no list of all forms |')
    libs = rows_of(folder / 'libcudacxx.tsv', 2)
    included = {n for s, n in libs if s == '+' and n in tests.headers}
    table.append(f'| libcu++, `<cuda/...>` and `<cuda/std/...>` | headers | {part(sum(s == "+" for s, _ in libs), len(libs))} | {part(len(included), len(libs))} | not counted | {sum(s == "-" for s, _ in libs):,} do not compile, their functions are not counted |')
    alone = [l for l in ledger if l.startswith(('runtime\t', 'driver\t')) and ONE_GPU.search(l.split('\t')[1]) and l.split('\t')[4].startswith('tests/')]
    lacks = [l for l in ledger if l.split('\t')[4] in set(limits.values())]
    return ledger, table + ['', f'The hardware is one GB10 with a driver of CUDA 13.0. It lacks {len(lacks)} functions that 13.5 declares: they are tested on the CPU only and are not counted as equal. '
                            f'There is no second GPU: the {len(alone)} functions for peers, multicast and several devices that count as equal are known by their answers on one device alone. '
                            'The rows count different things and have no total. cuBLAS, cuDNN and cuFFT are outside of the scope.']


def block(root, table):
    v = json.loads((root / 'coverage/toolkit.json').read_text())
    return '\n'.join([BEGIN, f'Measured against the headers of CUDA {v["cuda"]} for `sm_121a`. [What each column means, and the evidence for each entry](coverage/README.md).', '', *table, END])


def split(readme):
    """The parts of README.md before and behind the table."""
    if readme.count(BEGIN) != 1 or readme.count(END) != 1 or readme.index(BEGIN) > readme.index(END): raise Wrong('README.md: the marks of the coverage table are gone or there twice')
    return readme[:readme.index(BEGIN)], readme[readme.index(END) + len(END):]


def write(root, has=None):
    ledger, table = measure(root, has)
    before, behind = split((root / 'README.md').read_text())
    if re.search(r'^(<{7}|={7}|>{7})', before + behind, re.M): raise Wrong('README.md: a conflict outside of the coverage table is still open')
    (root / 'coverage/evidence.tsv').write_text('\n'.join(ledger) + '\n')
    (root / 'README.md').write_text(before + block(root, table) + behind)


def check(root, has=None):
    """What is wrong, as a list."""
    try:
        ledger, table = measure(root, has)
        readme = (root / 'README.md').read_text()
        before, behind = split(readme)
        wrong = []
        now = (root / 'coverage/evidence.tsv').read_text().split('\n')
        if now != ledger + ['']:
            extra = [f'- {l}' for l in now if l and l not in set(ledger)][:5] + [f'+ {l}' for l in ledger if l not in set(now)][:5]
            wrong.append('coverage/evidence.tsv is not what this tree gives:\n' + '\n'.join(extra or ['the order of the lines']))
        if readme != before + block(root, table) + behind:
            have = readme[len(before):].split('\n')
            wrong.append('the coverage table of README.md is not what this tree gives:\n' + '\n'.join(f'+ {l}' for l in table if l not in have))
        return wrong
    except (Wrong, OSError) as e:
        return [str(e)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--write', action='store_true')
    g.add_argument('--check', action='store_true')
    p.add_argument('--root', type=Path, default=ROOT)
    a = p.parse_args()
    if a.write:
        try: write(a.root)
        except Wrong as e: return print(e, file=sys.stderr) or 1
        return 0
    wrong = check(a.root)
    print('\n'.join(wrong + ['Run: python3 tools/coverage.py --write']) if wrong else 'coverage: the table and its evidence are what this tree gives')
    return bool(wrong)


if __name__ == '__main__':
    sys.exit(main())
