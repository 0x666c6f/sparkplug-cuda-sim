"""Writes the denominators of the coverage table from the headers of one CUDA toolkit. Only this needs a toolkit.

    python3 tools/coverage_inventory.py /usr/local/cuda-13.5 [--nvcc]

coverage/inventory.tsv   one line per public declaration: family, name, declaration, header, probe
coverage/toolkit.json    the version, and the SHA-256 of each header that was read
coverage/libcudacxx.tsv  each public header of <cuda/...> and <cuda/std/...>: + if a source that includes only it compiles
                         behind nvcc.h with CUDA_EMU_ENABLE_HALF_CLASSES, - if not. A program in continuous integration has no toolkit, so this is a record

A probe is a type `R(arguments)` for a function, a bare name for the C APIs and <math.h>, or a line of C++ in which @ is
a number. tools/coverage.py compiles them against the emulator. Rows of the families in KEPT were read from the headers
by hand and are kept as they are. With --nvcc every line of C++ also has to compile against CUDA's own headers, or
the line is wrong and not the emulator."""
import argparse, concurrent.futures, hashlib, json, os, re, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEPT = ('groups', 'pipelines')
KEPT_HEADERS = ['cooperative_groups.h', 'cooperative_groups/memcpy_async.h', 'cooperative_groups/reduce.h', 'cooperative_groups/scan.h',
                'cuda_awbarrier.h', 'cuda_awbarrier_primitives.h', 'cuda_pipeline.h', 'cuda_pipeline_primitives.h']
DEVICE = ['crt/device_functions.h', 'crt/device_double_functions.h', 'crt/sm_70_rt.h', 'crt/sm_80_rt.h', 'crt/sm_90_rt.h', 'crt/sm_100_rt.h',
          'device_atomic_functions.h', 'cuda_fp16.h', 'cuda_bf16.h', 'cuda_fp8.h', 'cuda_fp6.h', 'cuda_fp4.h',
          'texture_indirect_functions.h', 'surface_indirect_functions.h']
SMALL = ['cuda_fp8.h', 'cuda_fp6.h', 'cuda_fp4.h']
HALF = ['cuda_fp16.h', 'cuda_bf16.h']
SIMT = (r'(__u128)?[aA]tomic.*|__u128Atomic.*|__(ld|st)(g|ca|cg|cs|cv|lu|wb|wt)|__(shfl|match|reduce|any|all|ballot|uni|barrier)_.*sync.*|_*sync(threads|warp).*|__threadfence.*'
        r'|__activemask|__nanosleep|clock.*|__cvta_.*|__is(Shared|Global|Local|Constant|GridConstant)|__nv_(memcpy_async|associate).*')
FAST = r'__(sinf|cosf|tanf|sincosf|expf|exp10f|logf|log2f|log10f|powf|tanhf|brkpt|prof_trigger|pm[0-3]|cudaPushCallConfiguration)'
QUALIFIERS = (r'\b(?:extern|static|inline|explicit|constexpr|typename|_NODISCARD|__noinline__|__\w*DECL__|__device__|__host__|__device_builtin__|__cudart_builtin__|__forceinline__|__inline__'
              r'|__CUDA_\w+__|__NV_\w+__|__CUDA_FP\w+|__CUDA_BF16\w+)\b|"C"')
WORDS = ('int', 'char', 'short', 'long', 'float', 'double', 'unsigned', 'const', 'half')


def family(header, name):
    """The one family of a device function: the first rule that fits."""
    if header == 'texture_indirect_functions.h': return 'textures'
    if header == 'surface_indirect_functions.h': return 'surfaces'
    if header in SMALL: return 'small-floats'
    if header == 'crt/sm_90_rt.h' and re.fullmatch(r'__cluster.*|__is(Cta|Cluster)Shared|__threadfence_cluster', name): return 'clusters'
    if re.fullmatch(SIMT, name): return 'simt'
    if header == 'crt/device_functions.h' and re.fullmatch(FAST, name): return 'fast-math'
    return 'fp16-bf16' if header in HALF else 'scalar'


class Headers:
    def __init__(self, include):
        self.include, self.read = include, {}

    def bytes(self, name):
        data = (self.include / name).read_bytes()
        self.read[name] = hashlib.sha256(data).hexdigest()
        return data.decode(errors='replace')

    def text(self, name):
        """Without comments and preprocessor lines."""
        t = re.sub(r'//[^\n]*', '', re.sub(r'/\*.*?\*/', ' ', self.bytes(name), flags=re.S))
        t = '\n'.join(l for l in re.sub(r'\\\n', ' ', t).split('\n') if not l.lstrip().startswith('#'))
        return re.sub(r'__DEF_IF_HOST\b|__DEF_IF_HOST_RET\w*', ';', t)


def types(params):
    """The types of a parameter list, without the names and default values."""
    out = []
    for a in re.split(r',(?![^<(]*[>)])', params):
        a = ' '.join(re.sub(r'=.*', '', a).split())
        if a not in ('', 'void'):
            out.append(re.sub(r'(?<=[\s*&])([A-Za-z_]\w*)$', lambda q: q[0] if q[1] in WORDS or q[1].startswith('__') else '', a).strip())
    return out


def functions(h, rows):
    """Each declaration of a device function that is no template, with its exact types."""
    seen, lane = set(), {}  # a name belongs to the family of the first header that has it
    half = lambda x: re.sub(r'\b__half(2?)\b', r'half\1', x)
    clz = lambda x: re.sub(r'__CLZ_(RETURN|PARAMETER)_TYPE', 'unsigned int', x).replace('__CLZLL_PARAMETER_TYPE', 'unsigned long')  # on Arm
    for f in DEVICE + sorted(p.name for p in h.include.glob('sm_*_*.h')):
        for s in re.split(r'[;{}]', h.text(f)):
            if not re.search(r'__device__|_DECL__|__device_builtin__|__CUDA_\w*DECL', s): continue
            s = ' '.join(re.sub(r'__(?:attribute__|declspec|NV_\w+)\s*\(\(?.*?\)\)?', ' ', s).split())
            s = re.sub(r'\b(?:noexcept|__THROW|__asm__\s*\(.*)$', '', s).strip()
            m = re.search(r'\b([A-Za-z_]\w*)\s*\((.*)\)\s*(?:const)?$', s)
            if not m or re.search(r'\boperator\b', s) or m[1].isupper() or m[1] in ('defined', 'decltype', 'sizeof') or 'template' in s: continue
            args = types(m[2])
            key = m[1], ' '.join(re.sub(r'\bconst\b(?!.*\*)', '', ' , '.join(args)).split())
            if key in seen: continue
            seen.add(key)
            ret, args = clz(half(re.sub(QUALIFIERS, ' ', s[:m.start()]).strip())), clz(half(', '.join(args)))
            rows.append((lane.setdefault(m[1], family(f, m[1])), m[1], f'{ret} {m[1]}({args})', f, f'{ret}({args})'))


def templates(h, rows):
    for f in DEVICE:
        for s in re.split(r'[;{}]', h.text(f)):
            if 'template' not in s or not re.search(r'__device__|_DECL__', s): continue
            s = re.sub(r'__NV_ATOMIC_RET_TYPE\((\w+)\)', r'\1', re.sub(r'__NV_ATOMIC_REQUIRES\(\w+\)', '', ' '.join(s.split()))).strip()
            m = re.match(r'template\s*<\s*(?:typename|class)\s+(\w+)\s*>\s*(.*?)\b(\w+)\s*\((.*)\)$', s)
            if not m: sys.exit(f'not read in {f}: {s[:160]}')
            T = 'unsigned __int128' if 'atomic' in m[3] else 'float4'
            put = lambda x: re.sub(rf'\b{m[1]}\b', T, x)
            r = re.sub(QUALIFIERS, ' ', m[2]).strip()
            r, a = 'void' if 'trait' in r else put(r), ', '.join(put(x) for x in types(m[4]))
            rows.append((family(f, m[3]), m[3], f'{r} {m[3]}<{T}>({a})', f, f'static_assert(sizeof(static_cast<{r} (*)({a})>(&::{m[3]}<{T}>)));'))


def vectors(h, rows, work):
    names = list(dict.fromkeys(re.findall(r'typedef __device_builtin__ struct (\w+)', h.text('vector_types.h'))))
    (work / 'facts.cpp').write_text('#define __NV_NO_VECTOR_DEPRECATION_DIAG\n#include <vector_types.h>\n#include <cstdio>\nint main() {\n'
                                   + ''.join(f'std::printf("{n} %zu %zu\\n", sizeof({n}), alignof({n}));\n' for n in names) + '}\n')
    subprocess.run(['g++', '-std=c++17', '-w', f'-I{h.include}', str(work / 'facts.cpp'), '-o', str(work / 'facts')], check=True)
    facts = {l.split()[0]: l.split()[1:] for l in subprocess.run([str(work / 'facts')], capture_output=True, text=True, check=True).stdout.splitlines()}
    make = dict(re.findall(r'\b(\w+)\s+make_\w+\(([^)]*)\)', h.text('vector_functions.hpp')))
    f = 'vector_types.h'
    for n in names:
        members = ' && '.join(f'std::is_same<decltype(::{n}::{m}), {t}>::value' for m, t in zip('xyzw', types(make[n]) if n in make else ['unsigned int'] * 3))
        rows.append(('vectors', n, f'struct {n}', f, f'static_assert(sizeof(::{n}) == {facts[n][0]} && alignof(::{n}) == {facts[n][1]} && {members});'))
    rows += [('vectors', 'dim3', 'dim3(unsigned, unsigned, unsigned)', f, 'static_assert(std::is_convertible<unsigned, ::dim3>::value && std::is_constructible<::dim3, unsigned, unsigned, unsigned>::value);'),
             ('vectors', 'dim3', 'dim3(uint3)', f, 'static_assert(std::is_convertible<::uint3, ::dim3>::value);'),
             ('vectors', 'dim3', 'dim3::operator uint3', f, 'static_assert(std::is_same<decltype(&::dim3::operator uint3), ::uint3 (::dim3::*)() const>::value);')]
    rows += [('vectors', f'make_{n}', f'{n} make_{n}({", ".join(types(a))})', 'vector_functions.h', f'static_assert(std::is_same<decltype(&::make_{n}), ::{n} (*)({", ".join(types(a))})>::value);') for n, a in make.items()]


def classes(h, rows):
    """Each constructor, conversion, assignment and operator of the 16-bit and smaller types."""
    for f in HALF + SMALL:
        fam = 'fp16-bf16-classes' if f in HALF else 'small-float-classes'
        t = h.text(f) + (h.text(f + 'pp') if (h.include / (f + 'pp')).exists() else '')
        t = re.sub(r'\b(?:__CUDA_ALIGN__|alignas|__attribute__)\s*\(+[^)]*\)+', ' ', t)
        add = lambda name, what, code: rows.append((fam, name, ' '.join(what.split()), f, code))
        for m in re.finditer(r'\bstruct\s+(?:__\w+__\s+)*(__(?:half2?|nv_\w+))\s*\{', t):
            S, i, depth, body = m[1], m.end(), 1, ''
            while depth:  # what stands at the first level only
                c = t[i]
                depth += (c == '{') - (c == '}')
                body += ';' if c == '}' and depth == 1 else c if depth == 1 and c != '{' else ''
                i += 1
            if S.endswith('_raw'): continue
            for d in re.sub(r'\b(public|protected|private)\s*:(?!:)', ';', body).split(';'):
                d = re.sub(r'\)\s*:\s*.*$', ')', ' '.join(d.split()))
                if q := re.search(r'\boperator\s+([\w\s]+?)\s*\(\s*\)\s*(const(?: volatile)?)$', d):
                    to = f'{q[1]} (::{S}::*)() {q[2]}'
                    add(S, f'{S}::operator {q[1]}() {q[2]}', f'static_assert(std::is_same<decltype(static_cast<{to}>(&::{S}::operator {q[1]})), {to}>::value);')
                elif q := re.search(r'operator\s*=\s*\((.*)\)\s*(volatile)?$', d):
                    a, v = types(q[1])[0], q[2] or ''
                    add(S, f'{S}::operator=({a}) {v}', f'static_assert(sizeof(static_cast<{v} ::{S}& (::{S}::*)({a}) {v}>(&::{S}::operator=)));')
                elif q := re.search(rf'(?:^|\s){S}\s*\(([^()]*)\)(?:\s*=\s*default)?$', d):
                    a = [x.replace('&', '').strip() if 'volatile' in x else re.sub(r'\bconst\b|&', '', x).strip() for x in types(q[1])]
                    if not a:
                        add(S, f'{S}()', f'static_assert(std::is_default_constructible<::{S}>::value);')
                        continue
                    one = f' && std::is_convertible<{a[0]}, ::{S}>::value == {"false" if "explicit" in d else "true"}' if len(a) == 1 and a[0] != S else ''
                    add(S, f'{"explicit " if "explicit" in d else ""}{S}({", ".join(a)})', f'static_assert(std::is_constructible<::{S}, {", ".join(f"only<{x}>" for x in a)}>::value{one});')
        for q in re.finditer(r'([\w\s&]+?)\b(operator\s*(?:\+\+|--|[-+*/!=<>]=|[-+*/<>]))\s*\(([^()]*)\)\s*;', re.sub(r'[{}]', ';', t)):
            a, r, o = types(q[3]), ' '.join(re.sub(QUALIFIERS, ' ', q[1].replace('&', ' & ')).split()), q[2].replace(' ', '')
            if a and re.search(r'__(?:half|nv_)', q[3]) and o != 'operator=':
                add(o, f'{r} {o}({", ".join(a)})', f'static_assert(sizeof(static_cast<{r} (*)({", ".join(a)})>(&::{o})));')


def matrices(h, rows):
    """Each function of nvcuda::wmma. bmma_sync, fill_fragment and __float_to_tf32 have one declaration each."""
    t = h.text('crt/mma.h')
    for m in re.finditer(r'__CUDA_MMA_DEVICE_DECL__\s+void\s+(\w+)\s*\(([^;{]*)\)\s*;', t):
        a = types(m[2])
        if m[1] in ('load_matrix_sync', 'store_matrix_sync', 'mma_sync'):
            call = ', '.join(f'std::declval<{x if x.endswith("&") else x}>()' for x in a)
            rows.append(('wmma', m[1], f'void {m[1]}({", ".join(a)})', 'crt/mma.h', f'namespace w@ {{ using namespace nvcuda::wmma; static_assert(std::is_same<decltype({m[1]}({call})), void>::value); }}'))
    P = 'experimental::precision::b1'
    f = lambda use, layout='': f'std::declval<{"" if use == "accumulator" else "const "}fragment<{use}, 8, 8, 128, {"int" if use == "accumulator" else P}{layout}>&>()'
    rows += [('wmma', 'bmma_sync', 'void bmma_sync(accumulator&, const matrix_a&, const matrix_b&, const accumulator&, bmmaBitOp, bmmaAccumulateOp)', 'crt/mma.h',
              f'namespace w@ {{ using namespace nvcuda::wmma; static_assert(std::is_same<decltype(bmma_sync({f("accumulator")}, {f("matrix_a", ", row_major")}, {f("matrix_b", ", col_major")}, {f("accumulator")}, experimental::bmmaBitOpXOR)), void>::value); }}'),
             ('wmma', 'fill_fragment', 'void fill_fragment(fragment&, value)', 'crt/mma.h',
              'namespace w@ { using namespace nvcuda::wmma; static_assert(std::is_same<decltype(fill_fragment(std::declval<fragment<accumulator, 16, 16, 16, float>&>(), 0.0f)), void>::value); }'),
             ('wmma', '__float_to_tf32', 'float __float_to_tf32(float)', 'crt/mma.h', 'namespace w@ { using namespace nvcuda::wmma; static_assert(std::is_same<decltype(__float_to_tf32(0.0f)), float>::value); }')]


def host(h, rows):
    names = set(re.findall(r'\bCUDARTAPI\s+(\w+)\s*\(', h.text('cuda_runtime_api.h')))
    rows += [('runtime', n, n, 'cuda_runtime_api.h', n) for n in names]
    h.text('cuda.h')
    t = re.sub(r'//[^\n]*', '', re.sub(r'/\*.*?\*/', ' ', (h.include / 'cuda.h').read_text(errors='replace'), flags=re.S))
    names = {re.sub(r'(_v\d+)?(_ptsz|_ptds)?$', '', n) for n in re.findall(r'\bCUDAAPI\s+(\w+)\s*\(', t)}
    names |= {n for n in re.findall(r'^\s*#\s*define\s+(cu\w+)\s+(?:__CUDA_API_PT(?:SZ|DS)\()?cu\w+\)?', t, re.M)}
    rows += [('driver', n, n, 'cuda.h', n) for n in names]


def mathematics(h, rows):
    names = {m[1] for m in re.finditer(r'__device_builtin__[^;]*?\b(\w+)\s*\(', h.text('crt/math_functions.h'))}
    single = {n for n in names if n.endswith('f') and (n[:-1] in names or re.fullmatch(r'r?norm[34]df|r?normf', n))}
    double = {n for n in names if n + 'f' in single}
    rows += [('math-fp32' if n in single else 'math-fp64', n, n, 'crt/math_functions.h', n) for n in single | double]


def libcudacxx(h, root):
    base = h.include / 'cccl'
    names = sorted(str(p.relative_to(base)) for d in ('cuda', 'cuda/std') for p in (base / d).iterdir() if p.is_file() and not p.name.startswith('__'))
    def one(n):
        h.bytes('cccl/' + n)
        emu = root / 'emu'
        c = ['g++', '-std=c++17', '-fsyntax-only', '-w', '-ffp-contract=off', '-DCUDA_EMU_ENABLE_HALF_CLASSES', f'-I{emu}', f'-I{emu / "include"}', f'-I{base}', '-include', 'nvcc.h', '-x', 'c++', '-']
        return n, subprocess.run(c, input=f'#include <{n}>\n', text=True, capture_output=True).returncode == 0
    with concurrent.futures.ThreadPoolExecutor(min(16, os.cpu_count())) as pool:
        return list(pool.map(one, names))


def against_cuda(cuda, rows, work):
    """The rows whose line does not compile with nvcc and CUDA's own headers."""
    sys.path.insert(0, str(ROOT / 'tools'))
    import coverage
    lines = [r for r in rows if r[0] not in ('runtime', 'driver', 'math-fp32', 'math-fp64')]
    head = ''.join(f'#include <{x}>\n' for x in ['cuda_runtime.h', *HALF, *SMALL, 'mma.h', 'cuda_pipeline.h', *KEPT_HEADERS[:4], 'cuda/atomic']) + coverage.HELP
    source = work / 'cuda.cu'
    source.write_text(head + '\n'.join(coverage.line(i, r[1], r[4], set()) for i, r in enumerate(lines)) + '\n')
    r = subprocess.run([str(cuda / 'bin/nvcc'), '-std=c++17', '-arch=sm_121a', '-w', '-Xcudafe', '--error_limit=99999', '-ptx', str(source), '-o', os.devnull], capture_output=True, text=True)
    n = head.count('\n')
    said = r.stdout + r.stderr
    return [(lines[int(m[1]) - n - 1][:3], m[2]) for m in re.finditer(r'cuda\.cu\((\d+)\): error[^:]*: (.*)', said) if int(m[1]) > n], r.returncode, said


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cuda', type=Path)
    p.add_argument('--nvcc', action='store_true')
    p.add_argument('--root', type=Path, default=ROOT)
    a = p.parse_args()
    h, rows, out = Headers(a.cuda / 'include'), [], a.root / 'coverage'
    with tempfile.TemporaryDirectory() as d:
        for part in (host, functions, templates, classes, matrices, mathematics): part(h, rows)
        vectors(h, rows, Path(d))
        [h.bytes(f) for f in KEPT_HEADERS]
        rows += [r for l in (out / 'inventory.tsv').read_text().splitlines() if (r := tuple(l.split('\t')))[0] in KEPT]
        rows = sorted(set(rows))
        if a.nvcc:
            wrong, code, said = against_cuda(a.cuda, rows, Path(d))
            print(f'against CUDA itself: exit {code}, {len(wrong)} errors', *wrong[:40], sep='\n  ')
            if code != 0 or wrong:   # an exit the parser does not explain (a fatal error of nvcc or of a header) fails too
                if not wrong: print('nvcc failed with no error in the probes; its output:', *said.splitlines()[-40:], sep='\n  ')
                return 1
    keys = [r[:3] for r in rows]
    if len(set(keys)) != len(keys): sys.exit(f'twice: {[k for k in keys if keys.count(k) > 1][:5]}')
    (out / 'inventory.tsv').write_text(''.join('\t'.join(r) + '\n' for r in rows))
    (out / 'libcudacxx.tsv').write_text(''.join(f'{"+" if ok else "-"}\t{n}\n' for n, ok in libcudacxx(h, a.root)))
    v = json.loads((a.cuda / 'version.json').read_text())
    (out / 'toolkit.json').write_text(json.dumps({'cuda': v['cuda']['version'], 'nvcc': v['cuda_nvcc']['version'], 'headers': dict(sorted(h.read.items()))}, indent=1) + '\n')
    print(len(rows), 'declarations')


if __name__ == '__main__':
    sys.exit(main())
