"""suld.b and sust.b as inline PTX against the digests that a GB10 gave for the C++ functions, and with these kernels. README.md says what each part holds.

check.py replay|faults|stops|statements CXX OPT LIBRARY"""
import os
import resource
import runpy
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import make  # noqa: E402

FLAGS = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']
CPP = runpy.run_path(str(HERE.parent / 'surface/check.py'), run_name='surface')
SHAPES = CPP['SHAPES'][:5]  # emu::Surface has the two with faces as types of their own, and PTX has one name for them and for layers
WANT = {name: digest for digest, name in (x.split() for x in CPP['GOLDEN'].read_text().splitlines())}
FAULTS = {
    'layers and rows the other way round': ('suld.b.a2d.b32.clamp {%0}, [%1, {%4, %2, %3, %3}]', 'suld.b.a2d.b32.clamp {%0}, [%1, {%3, %2, %4, %4}]', '2DLayeredread'),
    'the last texel for 0': ('suld.b.1d.v2.b8.zero', 'suld.b.1d.v2.b8.clamp', '1Dread'),
    'two bytes the other way round': ('sust.b.3d.v4.b8.trap [%0, {%1, %2, %3, %3}], {%4, %5, %6, %7}', 'sust.b.3d.v4.b8.trap [%0, {%1, %2, %3, %3}], {%5, %4, %6, %7}', '3Dwrite'),
    'a write outside that lands': ('sust.b.a1d.b16.zero', 'sust.b.a1d.b16.clamp', '1DLayeredwrite'),
}


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=300, **more)


def build(work, change=None, more=''):
    cxx, opt, library = sys.argv[2:]
    work.mkdir(exist_ok=True)
    (work / 'access.cu').write_text(make.source())
    program = (HERE.parent / 'surface/run.cpp').read_text()
    (work / 'run.cpp').write_text(program.replace('int main(', '[[maybe_unused]] static int replay_main(').replace('exercise<uint4>(shape, nullptr);\n}', 'exercise<uint4>(shape, nullptr);\n  return 0;\n}') + more if more else program)
    raw, low = work / 'raw.ii', work / 'low.ii'
    run(cxx, *FLAGS, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', work / 'run.cpp', '-o', raw, check=True)
    text = raw.read_text()
    if change:
        assert change[0] in text, change
        text = text.replace(change[0], change[1])
    raw.write_text(text)
    run(sys.executable, '-IB', ROOT / 'tools/inline_ptx.py', raw, '-o', low, '--strict', check=True)
    run(cxx, *FLAGS, f'-O{opt}', '-c', low, '-o', work / 'low.o', check=True)
    run(cxx, '-pthread', work / 'low.o', Path(library).resolve(), '-ldl', '-o', work / 'program', check=True)
    return work / 'program'


def differ(program, shape):
    """Which of the digests of a shape are others, and how many bytes there are."""
    data = run(program, SHAPES.index(shape), stdout=subprocess.PIPE, check=True).stdout
    return [name for name, stream in CPP['split'](data, shape).items() if not CPP['matches'](stream, WANT[name])], len(data)


def replay(work):
    program, total = build(work), 0
    for shape in SHAPES:
        wrong, size = differ(program, shape)
        assert not wrong, wrong
        total += size
        for axis in shape[1]:
            for op in 'rw':
                done = run(program, SHAPES.index(shape), op + axis, capture_output=True)
                assert done.returncode == -signal.SIGABRT and b'surface boundary trap' in done.stderr, done
    print(f'{total} bytes, as on a GB10, and {2 * sum(len(s[1]) for s in SHAPES)} traps')


def faults(work):
    for i, (what, (old, new, name)) in enumerate(FAULTS.items()):
        shape = next(s for s in SHAPES if name[:-4 if name.endswith('read') else -5] == s[0])
        wrong, _ = differ(build(work / str(i), (old, new)), shape)
        assert 'surf' + name in wrong, (what, wrong)
        print(f'{what}: shows in {", ".join(wrong)}')


# A call by its text, the byte x, the bytes of a texel, and the words of its stop ('' for none)
STOPS = [('suld.b.2d.b32.trap {%0}, [%1, {%2, %2}]', 0, 4, 'surface geometry mismatch'),
         ('suld.b.1d.b64.trap {%0}, [%1, {%2}]', 4, 4, 'misaligned surface byte offset'),  # 8 bytes at byte 4: not measured on a GB10
         ('suld.b.1d.v4.b32.trap {%0, %1, %2, %3}, [%4, {%5}]', 0, 1, 'surface access of 16 bytes on 1-byte texels'),  # the GB10 faults (gpuq 2855)
         ('suld.b.1d.b32.trap {%0}, [%1, {%2}]', 16, 4, 'surface boundary trap'),  # past the row: the GB10 faults with 700 (gpuq 2855)
         ('suld.b.1d.b32.trap {%0}, [%1, {%2}]', 0, 4, '')]
# Reads of another size than a texel: the bytes at byte x of the row, as a GB10 reads them (gpuq 2855); the texels hold byte i = 7 i + 3
READS = [('suld.b.1d.b64.trap {%0}, [%1, {%2}]', 0, 8), ('suld.b.1d.b64.trap {%0}, [%1, {%2}]', 8, 8), ('suld.b.1d.b8.trap {%0}, [%1, {%2}]', 5, 1),
         ('suld.b.1d.b16.trap {%0}, [%1, {%2}]', 6, 2), ('suld.b.1d.b64.clamp {%0}, [%1, {%2}]', 16, 8)]


def stops(work):
    """Calls that stop, and reads of 1 to 8 bytes on 4-byte texels, whose bytes must be those at byte x of the row"""
    calls = [(t, x, e) for t, x, e, _ in STOPS] + [(t, x, 4) for t, x, _ in READS]
    more = lambda text: ', "=r"(w[0]), "=r"(w[1]), "=r"(w[2])' if '.v4' in text else ''  # %1 to %3 of a .v4
    kind = lambda text: ('unsigned long long', 'l') if '.b64' in text else ('unsigned short', 'h') if '.b16' in text else ('unsigned', 'r')
    kernels = ''.join(f'void stop{i}(cudaSurfaceObject_t s, unsigned long long* out) {{ {kind(text)[0]} v = 0; unsigned w[3]; (void)w; '
                      f'asm volatile("{text};" : "={kind(text)[1]}"(v){more(text)} : "l"(s), "r"({x})); if (!threadIdx.x) *out = v; }}\n'
                      for i, (text, x, _) in enumerate(calls))
    names = ', '.join(f'stop{i}' for i in range(len(calls)))
    elements = ', '.join(str(e) for _, _, e in calls)
    program = build(work, more='\n' + kernels + '''int main(int argc, char** argv) {
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  unsigned char data[16];
  for (int i = 0; i < 16; ++i) data[i] = (unsigned char)(i * 7 + 3);
  const int n = atoi(argv[1]), element[] = {''' + elements + '''};
  emu::Surface surface(cudaSurfaceType1D, data, sizeof data, element[n], 16 / element[n]);
  void (*const kernels[])(cudaSurfaceObject_t, unsigned long long*) = {''' + names + '''};
  const cudaSurfaceObject_t s = surface.object() + (argc > 2);
  unsigned long long out = 0;
  emu::run_grid(1, 32, 0, [&] { kernels[n](s, &out); });
  printf("%016llx\\n", out);
}
''')
    for i, (_, _, _, words) in enumerate(STOPS):
        done = run(program, i, capture_output=True, text=True)
        assert bool(done.returncode) == bool(words) and words in done.stderr, (i, done)
    done = run(program, len(STOPS) - 1, 'gone', capture_output=True, text=True)
    assert done.returncode and 'invalid or expired surface object' in done.stderr, done
    row = bytes((7 * i + 3) % 256 for i in range(16))
    for i, (text, x, size) in enumerate(READS, len(STOPS)):
        done = run(program, i, capture_output=True, text=True, check=True)
        at = min(x, len(row) - size) if '.clamp' in text else x
        assert int(done.stdout, 16) == int.from_bytes(row[at:at + size], 'little'), (text, x, done.stdout)
    print(f'{len(STOPS) - 1} calls stop, one does not, and {len(READS)} reads of another size than a texel give the bytes of the GB10')


def statements(_):
    """Every spelling of suld, sust, sured and suq that ptxas takes for an sm_121a, and which of them the translator has."""
    tool = runpy.run_path(str(ROOT / 'tools/inline_ptx.py'))
    count = {'+': 0, '-': 0}
    for line in (HERE / 'statements.txt').read_text().splitlines():
        mark, kinds, text = line.split(' ', 2)
        ends = [', '.join(f'"{"=" * k.isupper()}{k.lower()}"(x)' for k in kinds if k.isupper() == out) for out in (True, False)]
        try:
            tool['translate'](f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{text}" : {ends[0]} : {ends[1]});', True)
            said = '+'
        except tool['Refuse']:
            said = '-'
        assert said == mark, line
        count[mark] += 1
    print(f'{sum(count.values())} statements that an sm_121a has: {count["+"]} taken, {count["-"]} refused')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='ptx-surface-') as folder:
        {'replay': replay, 'faults': faults, 'stops': stops, 'statements': statements}[sys.argv[1]](Path(folder))
