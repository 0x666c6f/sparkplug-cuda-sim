"""CUDA Tile C++ on the emulator against a GB10. README.md says what each part holds.

check.py real|whole|casts|shapes|sums|products|atomics|views|functions|small|layouts|types|stops|faults|refused CXX OPT LIBRARY
check.py digests FOLDER    the lines of gb10.txt from what tiles wrote there"""
import hashlib
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARTS = ['real', 'whole', 'casts', 'shapes', 'sums', 'products', 'atomics', 'views', 'functions', 'small', 'layouts']
# char has no sign on the host of a GB10, and types.txt says so.
FLAGS = ['-std=c++20', '-funsigned-char', '-DCUDA_EMU_ENABLE_HALF_CLASSES', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-ffp-contract=off', '-pthread', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu/include"}']


def run(*cmd, **more):
    return subprocess.run([str(c) for c in cmd], timeout=400, **more)


def build(work, name, changes=(), part=None, opt=None):
    cxx, given, library = sys.argv[2:]
    text = (HERE / name).read_text()
    for change in changes:
        assert change[0] in text, change
        text = text.replace(*change)
    work.mkdir(exist_ok=True)
    (work / 'program.cpp').write_text(text)
    run(cxx, *FLAGS, *([f'-DPART={PARTS.index(part)}'] if part else []), f'-O{given if opt is None else opt}', work / 'program.cpp', Path(library).resolve(), '-ldl', '-o', work / 'program', check=True)
    return work / 'program'


def digests(part, data):
    """One line for each group of a file: a name and a length in 64 bytes, then the bytes."""
    out, at = [], 0
    while at < len(data):
        name, length = data[at:at + 64].rstrip(b'\0').decode().rsplit(' ', 1)
        at += 64 + int(length)
        out.append(f'{hashlib.sha256(data[at - int(length):at]).hexdigest()[:16]} {part} {name}')
    return out


def recorded(part):
    return [x for x in (HERE / 'gb10.txt').read_text().splitlines() if x.split()[1] == part]


def wrong(program, part, order='ascending'):
    out = program.parent / 'out'
    run(program, part, out, env={**os.environ, 'CUDA_EMU_BLOCK_ORDER': order}, check=True)
    data, want = out.read_bytes(), recorded(part)
    got = digests(part, data)
    assert [x.split(' ', 1)[1] for x in got] == [x.split(' ', 1)[1] for x in want]
    return [a.split(' ', 2)[2] for a, b in zip(want, got) if a != b], len(want), len(data) - 64 * len(want)


def replay(work, part):
    # Most parts take the compiler longer than they run, and -O1 doubles that.
    program = build(work, 'tiles.cu', part=part, opt=None if part in ('products', 'functions', 'small') else 0)
    for order in ('ascending', 'descending', 'seeded:3'):
        bad, groups, size = wrong(program, part, order)
        assert not bad, (order, bad)
        print(f'{order}: {groups} groups, {size} bytes, as on a GB10')


def types(work, _):
    got = run(build(work, 'types.cu'), stdout=subprocess.PIPE, text=True, check=True).stdout
    assert got == (HERE / 'types.txt').read_text()
    print(f'{len(got.splitlines())} lines, as with the header of CUDA 13.5')


STOPS = {0: None, 1: 'not wholly in its tensor: use load_masked', 2: 'not wholly in its tensor: use store_masked', 3: 'divided by a whole number 0', 4: 'divided by a whole number 0', 5: 'shifted by its width', 6: 'shifted by its width',
         7: 'not aligned to its elements', 8: 'null address', 9: 'a part that the tile does not have', 10: 'not wholly in its tensor', 11: 'outside of the bounds', 12: 'not a multiple', 13: 'a block with different numbers', 14: 'go up by an element', 15: 'a step that is not above 0', 16: 'use the function with _masked',
         17: 'needs an aligned word', 18: 'neither 0 nor 1'}


def stops(work, _):
    program = build(work, 'stops.cpp')
    for number, words in STOPS.items():
        done = run(program, number, capture_output=True, text=True)
        assert 'done' in done.stdout if words is None else done.returncode == -signal.SIGABRT and words in done.stderr, (number, done)
    print(f'{len(STOPS) - 1} cases stop, and one does not')


FAULTS = {  # a change of the source, and the groups that must show it
    'the other rounding': ('real', ('ct::round_toward_negative_t>(name + "/rd"', 'ct::round_toward_positive_t>(name + "/rd"'), {'f32/rd/add', 'f64/rd/mul', 'f16/rd/div', 'bf16/rd/fma'}),
    'subnormal numbers kept': ('real', ('using Z = ct::round_subnormals_to_zero_t;', 'using Z = ct::preserve_subnormals_t;'), {'f32/ftz_rn/mul', 'f32/ftz_ru/div'}),
    'a NaN that is not passed on': ('real', ('F_(LargerNan, ct::max(a, b, ct::propagate_nan_t{}))', 'F_(LargerNan, ct::max(a, b, ct::suppress_nan_t{}))'), {'f32/max_nan', 'f64/max_nan'}),
    'the quotient rounded the other way': ('whole', ('F_(Down, ct::floordiv(a, b))', 'F_(Down, ct::ceildiv(a, b))'), {'int8_t/floordiv', 'int64_t/floordiv'}),
    'eight bits at once': ('casts', ('F_(Cast, ct::element_cast<T>(a));', 'F_(Cast, ct::element_cast<T>(ct::element_cast<int>(a)));'), {'float to int64_t', 'double to float'}),
    'another dimension': ('shapes', ('ct::cat<1>(x, x + 1)', 'ct::cat<1>(x + 1, x)'), {'shapes'}),
    'a sum in the order of a scan': ('sums', ('A_(Sum, false, ct::sum<0>(a));', 'A_(Sum, false, ct::extract(ct::partial_sum<0>(a), ct::shape<1>{}, ct::tile_size_v<A> - 1));'), {'f32/sum/16', 'f16/sum/1024', 'bf16/sum/128'}),
    'a product, and then a sum': ('products', ('ct::mma(x, y, load(c, D{}, All{}))', 'ct::matmul(x, y) + load(c, D{}, All{})'), {'f64/16x16x16/mma', 'f16 to f32/8x8x16/mma', 'bf16/32x32x32/mma', 's8/32x32x64/mma'}),
    'a difference that adds': ('atomics', ('TWO(Taken, sub)', 'TWO(Taken, add)'), {'f32/sub after', 'bf16/sub_masked after'}),
    'another step': ('views', ('ct::strides<unsigned, 3, 2>{});\n  keep', 'ct::strides<unsigned, 3, 1>{});\n  keep'), {'s32/looked', 'f16/looked'}),
    'the quotient of another unit': ('functions', ('RootBy<Full>::Over', 'RootBy<Fast>::Over'), {'f32/div_full0'}),
    'ties the other way': ('small', ('shorter<float, __nv_tf32, Away>', 'shorter<float, __nv_tf32>'), {'float to tf32 rna 1'}),
    'a scaled product, and then a sum': ('small', ('load(y, g{}, n{}), load(c, m{}, n{}))', 'load(y, g{}, n{}), ct::zeros<ct::tile<float, ct::shape<B, M, N>>>()) + load(c, m{}, n{})'), {'e4m3 by e8m0/32x32x64', 'e2m1 by e4m3/32x32x64'}),
    'longer lines': ('layouts', ('ct::layout_left_padded_mapping(E{}, 8_ic)', 'ct::layout_left_padded_mapping(E{}, 16_ic)'), {'layout 2'}),
    'a scan from the other end': ('sums', ('ct::partial_prod(a, ct::integral_constant<0>{}, ct::scan_backward_t{})', 'ct::partial_prod<0>(a)'), {'f64/prods_back/16', 's32/prods_back/1024'}),
}


def faults(work, _):
    """The faults of one part go into one program, and each has groups of its own to show in."""
    parts = list(dict.fromkeys(part for part, _, _ in FAULTS.values()))
    def shown(part):
        return set(wrong(build(work / part, 'tiles.cu', [change for of, change, _ in FAULTS.values() if of == part], part, opt=0), part)[0])
    for part in parts:
        groups = [g for of, _, g in FAULTS.values() if of == part]
        assert sum(map(len, groups)) == len(set().union(*groups))
    with ThreadPoolExecutor(3) as pool:
        bad = dict(zip(parts, pool.map(shown, parts)))
    for what, (part, _, groups) in FAULTS.items():
        assert groups <= bad[part], (what, bad[part])
        print(f'{what}: shows in {", ".join(sorted(groups))}')


REFUSED = ['ct::tile<__nv_fp8_e4m3, ct::shape<4>> a{}; auto b = a + a;', 'ct::tile<__nv_fp8_e4m3, ct::shape<4>> a{}; ct::tile<__nv_fp8_e8m0, ct::shape<4>> b = a;',
           'ct::tile<__nv_fp4_e2m1, ct::shape<4, 4>> a{}; auto b = ct::matmul(a, a);', 'ct::tile<__nv_fp8_e4m3, ct::shape<4, 32>> a{}; ct::tile<__nv_fp8_e4m3, ct::shape<32, 4>> b{}; auto c = ct::mma(a, b, ct::tile<double, ct::shape<4, 4>>{});',
           'ct::tile<__nv_fp8_e4m3, ct::shape<4, 32>> a{}; ct::tile<__nv_fp8_e8m0, ct::shape<4, 2>> x{}; ct::tile<__nv_fp8_e4m3, ct::shape<32, 4>> b{}; ct::tile<__nv_fp8_e8m0, ct::shape<2, 4>> y{}; auto c = ct::scaled_mma(a, x, b, y, ct::tile<float, ct::shape<4, 4>>{});',
           'ct::tile<double, ct::shape<4>> a{}; auto b = ct::exp(a, ct::round_approximate_t{});',
           'ct::gather_scatter_view v(ct::tensor_span((int*)nullptr, ct::extents<unsigned, 8>{}), ct::shape<4>{}, ct::integral_constant<0>{}); v.atomic_add(ct::tile<int, ct::shape<4>>{}, ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{}, ct::tile<unsigned, ct::shape<4>>{});',
           'ct::tile<float*, ct::shape<4>> a{}; ct::atomic_max(a, ct::tile<float, ct::shape<4>>{}, ct::memory_order_relaxed_t{});',
           'ct::tile<float, ct::shape<4, 8>> a{}; auto b = ct::matmul(a, a);', 'ct::tile<double, ct::shape<4, 4>> a{}; ct::tile<float, ct::shape<4, 4>> b{}; auto c = ct::mma(a, a, b);',
           'ct::tile<float, ct::shape<3>> t;', 'ct::tile<int, ct::shape<4>> a{}; ct::tile<float, ct::shape<4>> b = a + ct::tile<int, ct::shape<8>>{};', 'ct::tile<__half, ct::shape<4>> a{}; ct::tile<__nv_bfloat16, ct::shape<4>> b{}; auto c = a + b;',
           'ct::tile<int, ct::shape<4>> a{}; auto b = a + 1u;', 'ct::tile<double, ct::shape<4>> a{}; ct::tile<float, ct::shape<4>> b = a;', 'ct::tile<float, ct::shape<4>> a{}; auto b = a % a;', 'ct::tile<float, ct::shape<4>> a{}; auto b = ct::reduce_bitor<0>(a);',
           'ct::tile<double, ct::shape<4>> a{}; auto b = ct::add(a, a, ct::round_ties_to_even_t{}, ct::round_subnormals_to_zero_t{});']


# What CUDA's header takes and the emulator does not have.
MISSING = ['ct::tile<__nv_fp8_e5m2, ct::shape<4>> a;', 'ct::tile<__nv_fp8_ue5m3, ct::shape<4>> a;', 'ct::tile<double, ct::shape<4>> a{}; auto b = ct::sin(a);']


def refused(work, _):
    head = '#include <cuda_builtins.h>\n#include <cuda_fp4.h>\n#include <cuda_fp8.h>\n#include <cuda_tile.h>\nnamespace ct = cuda::tiles;\n'
    def errors(bodies):
        (work / 'uses.cpp').write_text(head + ''.join(f'#line 1 "use{i}"\nvoid f{i}() {{ {body} }}\n' for i, body in bodies.items()))
        done = run(sys.argv[2], *FLAGS, '-w', '-fmax-errors=0', '-fsyntax-only', work / 'uses.cpp', capture_output=True, text=True)
        assert bool(done.returncode) == (' error: ' in done.stderr)
        return {int(i) for i in re.findall(r'\buse(\d+):1:', done.stderr)} if done.returncode else set()
    bodies = dict(enumerate(['ct::tile<int, ct::shape<4>> a{}; auto b = a + 1;', *REFUSED, *MISSING]))
    seen = errors(bodies)
    assert 0 not in seen and not errors({0: bodies[0]})
    # The compiler says only once what is wrong with a type, so the others are asked alone.
    for i in bodies.keys() - seen - {0}:
        assert errors({i: bodies[i]}), bodies[i]
    print(f'{len(REFUSED)} uses do not compile, as with CUDA, and {len(MISSING)} are missing. {len(seen)} were seen at once')


if __name__ == '__main__':
    if sys.argv[1] == 'digests':
        print('\n'.join(x for part in PARTS for x in digests(part, (Path(sys.argv[2]) / part).read_bytes())))
    else:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        with tempfile.TemporaryDirectory(prefix='tile-cxx-') as folder:
            {'types': types, 'stops': stops, 'faults': faults, 'refused': refused}.get(sys.argv[1], replay)(Path(folder), sys.argv[1])
