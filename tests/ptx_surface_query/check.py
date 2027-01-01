"""suq.width, suq.height and suq.depth, as inline PTX through
tools/inline_ptx.py, against what a GB10 gave for probe.cu (gb10_results.txt). README.md says what each part holds.

check.py PART CXX OPT LIBRARY, with PART one of suq_width suq_height suq_depth."""
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread',
         f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']
SHAPES = ('1d', '1d16', '2d', '2d16', '3d', 'a1d', 'a2d', 'cube', 'acube')
# Which result of the probe each part checks, and one change of the PTX that must show in it.
PARTS = {
    'suq_width': (('query', 'width'), ('suq.width.b32 %0', 'suq.height.b32 %0')),
    'suq_height': (('query', 'height'), ('suq.height.b32 %0', 'suq.depth.b32 %0')),
    'suq_depth': (('query', 'depth'), ('suq.depth.b32 %0', 'suq.width.b32 %0')),
}
REFUSED = ('suq.array_size.b32', 'suq.channel_order.b32', 'suq.channel_data_type.b32', 'suq.memory_layout.b32')


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=300, **more)


def parse(text):
    """{shape: {width, height, depth}}, the four loads and the twelve words of the array."""
    query, loads, array = {}, None, None
    for line in text.splitlines():
        kv = dict(t.split('=', 1) for t in line.split() if '=' in t)
        if 'shape' in kv:
            query[kv['shape']] = {k: int(kv[k]) for k in ('width', 'height', 'depth')}
        elif line.startswith('cache '):
            loads = [int(x, 16) for x in kv['loads'].split(',')]
            array = [int(x, 16) for x in kv['array'].split(',')]
    if set(query) != set(SHAPES) or (loads is not None and (len(loads) != 4 or len(array) != 12)):
        raise SystemExit(f'incomplete output:\n{text}')
    return query, loads, array


def pick(results, what):
    query, loads, array = results
    kind, which = what
    if kind == 'query':
        return {s: query[s][which] for s in SHAPES}
    if kind == 'loads':
        return [loads[i] for i in which]
    return array[which]


def build(work, change=None):
    cxx, opt, library = sys.argv[2:]
    work.mkdir(exist_ok=True)
    raw, low = work / 'raw.ii', work / 'low.ii'
    run(cxx, *FLAGS, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', '-DPTX_SURFACE_QUERIES_ONLY', HERE / 'probe.cu', '-o', raw, check=True)
    if change:
        text = raw.read_text()
        assert text.count(change[0]) == 1, change
        raw.write_text(text.replace(change[0], change[1]))
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', raw, '-o', low, '--strict', check=True)
    run(cxx, *FLAGS, f'-O{opt}', '-c', low, '-o', work / 'low.o', check=True)
    run(cxx, '-pthread', work / 'low.o', Path(library).resolve(), '-ldl', '-o', work / 'program', check=True)
    done = run(work / 'program', stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if done.returncode:
        if change:
            return None  # the change stopped the program: that shows it too
        raise SystemExit(f'the probe stopped (rc={done.returncode}): {done.stderr.strip()}')
    return parse(done.stdout)


def main(work):
    part = sys.argv[1]
    what, change = PARTS[part]
    gb10 = parse((HERE / 'gb10_results.txt').read_text())
    got = build(work / 'probe')
    if pick(got, what) != pick(gb10, what):
        raise SystemExit(f'{part}: emulator {pick(got, what)} differs from GB10 {pick(gb10, what)}')
    mutated = build(work / 'mutated', change)
    if mutated is not None and pick(mutated, what) == pick(gb10, what):
        raise SystemExit(f'{part}: the changed PTX {change[1]!r} was not detected')
    if part == 'suq_width':
        tool = {}
        exec(compile((ROOT / 'tools/inline_ptx.py').read_text(), str(ROOT / 'tools/inline_ptx.py'), 'exec'), tool)
        for op in REFUSED:  # a GB10 does not load a kernel with them: the translator must refuse them too
            try:
                tool['translate'](f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{op} %0, [%1];" : "=r"(x) : "l"(y));', True)
            except tool['Refuse']:
                continue
            raise SystemExit(f'{op} was translated, but a GB10 does not load a kernel with it')
    how = 'stopped the program' if mutated is None else f'gave {pick(mutated, what)}'
    print(f'PASS: {part}: {pick(got, what)} equal to GB10 gate job 2502; the change {change[0]!r} -> {change[1]!r} {how}')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='ptx-surface-query-') as folder:
        main(Path(folder))
