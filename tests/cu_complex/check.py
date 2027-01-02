"""cuComplex.h against a GB10. README.md says what is compared.

check.py replay|faults CXX OPT LIBRARY
check.py digests FUSED APART     the lines of gb10.txt from what functions wrote, with and without -fmad"""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ['-std=c++17', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-ffp-contract=off', '-pthread']
WAYS = {'fused': [], 'apart': ['-DCUDA_EMU_NO_FMAD']}


def digests(way, data):
    """One line for each function: 64 bytes with its name and a length, then the bytes."""
    out, at = {}, 0
    while at < len(data):
        name, length = data[at:at + 64].rstrip(b'\0').decode().rsplit(' ', 1)
        at += 64 + int(length)
        out[f'{way} {name}'] = hashlib.sha256(data[at - int(length):at]).hexdigest()[:32]
    return out


def wrong(work, way, headers=()):
    cxx, opt, library = sys.argv[2:]
    program, words = work / 'program', work / 'words'
    include = [f'-I{x}' for x in (*headers, ROOT / 'emu', ROOT / 'emu/include')]
    subprocess.run([cxx, *FLAGS, *WAYS[way], *include, f'-O{opt}', '-x', 'c++', str(HERE / 'functions.cu'), '-x', 'none', str(Path(library).resolve()), '-ldl', '-o', str(program)], check=True, timeout=400)
    subprocess.run([str(program), 'all', '1', '16', str(words)], check=True, timeout=400)
    got = digests(way, words.read_bytes())
    want = {name: value for value, name in (x.split(' ', 1) for x in (HERE / 'gb10.txt').read_text().splitlines()) if name.startswith(way)}
    assert got.keys() == want.keys()
    return {x.split()[1] for x in want if got[x] != want[x]}, len(want), words.stat().st_size - 64 * len(want)


def replay(work):
    for way in WAYS:
        bad, count, size = wrong(work, way)
        assert not bad, (way, bad)
        print(f'{way}: {count} functions, {size} bytes, as on a GB10')


FAULTS = {  # a change of cuComplex.h, and functions that must show it
    'the other product fused in a difference': ('made(fused(a, c, -(b * d)), fused(b, c, a * d))', 'made(fused(-b, d, a * c), fused(b, c, a * d))', {'cuCmul', 'cuCmulf'}),
    'the other product fused in a quotient': ('fused(b, c, -(a * d)) * over', 'fused(-a, d, b * c) * over', {'cuCdiv', 'cuCdivf'}),
    'a NaN that changes its sign': ('return v != v ? Real{rounding::passed<F>(v, v, v)} : Real{-v};', 'return {-v};', {'cuConj', 'cuConjf', 'cuCmul'}),
    'no way for infinity': (' || v.v == __builtin_inf() || w.v == __builtin_inf()', '', {'cuCabs', 'cuCabsf'}),
}


def faults(work):
    text = (ROOT / 'emu/include/cuComplex.h').read_text().replace('"../rounding.h"', '"rounding.h"')
    for what, (old, new, must) in FAULTS.items():
        assert text.count(old) == 1, old
        (work / 'cuComplex.h').write_text(text.replace(old, new))
        bad = wrong(work, 'fused', [work])[0]
        assert must <= bad, (what, must - bad)
        print(f'{what}: shows in {len(bad)} functions')


if __name__ == '__main__':
    if sys.argv[1] == 'digests':
        for way, path in zip(WAYS, sys.argv[2:]):
            print('\n'.join(f'{value} {name}' for name, value in digests(way, Path(path).read_bytes()).items()))
    else:
        with tempfile.TemporaryDirectory(prefix='cu-complex-') as folder:
            {'replay': replay, 'faults': faults}[sys.argv[1]](Path(folder))
