# SPDX-License-Identifier: Apache-2.0
"""The 1,284 spellings of ATOM_ORDER_SPELLINGS (forms.py) and a release/acquire handoff through them, against a GB10 and a rule, and faults that
each must be caught. README.md says what each part holds.

check.py replay|handoff|faults CXX LIBRARY OPT
check.py digests FORMS HANDOFF     writes gb10.txt from what a GB10 printed"""
import hashlib, os, resource, shutil, signal, struct, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE)]
import forms  # noqa: E402
LANES, M, GUARD = 32, (1 << 64) - 1, 0xA5A5A5A5A5A5A5A5
ORDERS = [('legacy', 'ascending'), ('descending', 'descending'), ('interleaved:3', 'seeded:7')]   # (warps, blocks)
CPU, FAULT_CPU = 120, 5   # seconds of a processor: a run that ends takes a small part of it; a wait that never ends is stopped
SPELL = "                table['.'.join(x for x in (kind, s, sc, rest) if x)] = shape\n"
POLL = '  if (rmw_result<T, O, Signed>(old, arg) == old) ::emu::polled(addr, uint64_t(old));\n'
FAULTS = {   # (file, old, new, what must happen)
    'no spellings in the translator': ('tools/inline_ptx.py', 'ATOM_ORDER_SPELLINGS = atom_order_spellings()\n', 'ATOM_ORDER_SPELLINGS = {}\n', 'refused'),
    'signed min and max compare unsigned': ('tools/inline_ptx.py', SPELL, SPELL.replace('= shape', '= shape[:3] + (False,) + shape[4:]'), 'unsigned'),
    'ordered atom add gives the new value': ('emu/ptx_atom_order.h', '    return __atomic_fetch_add(ptr, arg, kOrd);\n',
                                             '    return T(__atomic_fetch_add(ptr, arg, kOrd) + arg);\n', 'new'),
    'ordered atoms give no turn': ('emu/ptx_atom_order.h', POLL, '', 'spin'),
}


def value(n, t, k):
    x = ((n * 32 + t) * 3 + k + 1) * 0x9E3779B97F4A7C15 & M; x ^= x >> 29
    return {1: 0, 2: M, 3: 1 << 63, 4: 0x7FFFFFFF, 5: 0x80000000, 6: 1}.get((t + k) % 8, x)


def signed(v, w): return v - (1 << w) if v >> (w - 1) & 1 else v


def rule_forms(unsigned_minmax=False):
    """Each lane's old value (the guard for a red) and its word after the operation, as PTX ISA 9.5 Section 9.7.12 defines them."""
    out = bytearray()
    for n, (name, red, sp, op, t) in enumerate(forms.forms()):
        w = 64 if t.endswith('64') else 32; mask = (1 << w) - 1
        for lane in range(LANES):
            m = value(n, lane, 0); b = m if lane % 4 == 3 else value(n, lane, 1); c = value(n, lane, 2)
            word = m if w == 64 else 0xA5A5A5A5 << 32 | m & 0xFFFFFFFF
            x, bb, cc = word & mask, b & mask, c & mask
            if op == 'add': y = (x + bb) & mask
            elif op in ('min', 'max'):
                a1, a2 = (signed(x, w), signed(bb, w)) if t[0] == 's' and not unsigned_minmax else (x, bb)
                y = x if (a1 <= a2) == (op == 'min') else bb
            elif op == 'inc': y = 0 if x >= bb else x + 1
            elif op == 'dec': y = bb if x == 0 or x > bb else x - 1
            elif op == 'and': y = x & bb
            elif op == 'or': y = x | bb
            elif op == 'xor': y = x ^ bb
            elif op == 'exch': y = bb
            else: y = cc if x == bb else x
            old = GUARD if red else (0xA5A5A5A5 << 32 | x if w == 32 else x)
            out += struct.pack('<QQ', old, word & ~mask | y)
    return bytes(out)


def rule_handoff(): return struct.pack('<4Q', 1, 0x8000000000000001, 0x80000000, 0x7FF0000000000001)


def digests(f, h):
    d = {name: hashlib.sha256(f[i * LANES * 16:(i + 1) * LANES * 16]).hexdigest() for i, (name, *_) in enumerate(forms.forms())}
    d['handoff'] = hashlib.sha256(h).hexdigest()
    return d


def limit(cpu):
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def build(work, root):
    cxx, library, opt = sys.argv[2:5]
    work.mkdir(parents=True)
    subprocess.run([sys.executable, '-IB', HERE / 'forms.py', work / 'cases.inc'], check=True)
    flags = ['-std=c++17', '-w', '-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', f'-I{root / "emu"}', f'-I{root / "emu/include"}', f'-I{work}', '-include', 'nvcc.h']
    subprocess.run([cxx, *flags, '-x', 'c++', '-E', '-P', '-DCUDA_EMULATOR_TRANSLATE_PTX', HERE / 'replay.cu', '-o', work / 'in.ii'], check=True)
    t = subprocess.run([sys.executable, '-IB', root / 'tools/inline_ptx.py', work / 'in.ii', '-o', work / 'out.ii', '--strict'], capture_output=True, text=True)
    if t.returncode: return None, t.stdout + t.stderr
    subprocess.run([cxx, *flags, f'-O{opt}', '-c', work / 'out.ii', '-o', work / 'one.o'], check=True)
    names = subprocess.run([sys.executable, '-IB', root / 'tools/shared_memory.py', work / 'one.o'], capture_output=True, text=True, check=True).stdout.split()
    subprocess.run([cxx, '-pthread', work / 'one.o', *names, Path(library).resolve(), '-o', work / 'replay'], check=True)
    return work / 'replay', ''


def run(program, work, mode, warps='legacy', blocks='ascending', cpu=CPU):
    """The bytes a mode wrote, or None when the processor-time limit stopped it."""
    env = {**os.environ, 'CUDA_EMU_WARP_ORDER': warps, 'CUDA_EMU_BLOCK_ORDER': blocks}
    p = subprocess.run([program, mode, work / f'{mode}.bin'], capture_output=True, text=True, env=env, timeout=900, preexec_fn=lambda: limit(cpu))
    if p.returncode in (-signal.SIGXCPU, -signal.SIGKILL): return None
    assert p.returncode == 0, (mode, p.returncode, p.stderr[-300:])
    return (work / f'{mode}.bin').read_bytes()


def hinted_refused(root):
    """Whether the translator of this tree refuses every spelling, each alone in an asm statement."""
    sys.path.insert(0, str(root / 'tools'))
    import importlib; ptx = importlib.import_module('inline_ptx'); importlib.reload(ptx)
    sys.path.remove(str(root / 'tools'))
    return all(name not in ptx.ATOM_ORDER_SPELLINGS and name not in ptx.ATOM_ORDER for name, *_ in forms.forms())


def main(work):
    mode = sys.argv[1]
    if mode == 'digests':
        f, h = Path(sys.argv[2]).read_bytes(), Path(sys.argv[3]).read_bytes()
        assert (f, h) == (rule_forms(), rule_handoff()), 'the GB10 is not the rule'
        (HERE / 'gb10.txt').write_text('# GB10, CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job 2794, three equal runs: SHA-256 of the 32 lanes of each spelling, and of the handoff\n'
                                       + ''.join(f'{k} {v}\n' for k, v in digests(f, h).items()))
        return
    gb10 = dict(l.split() for l in (HERE / 'gb10.txt').read_text().splitlines() if not l.startswith('#'))
    assert gb10 == digests(rule_forms(), rule_handoff()), 'gb10.txt is not the rule'
    spellings = [k for k in gb10 if k != 'handoff']
    if mode in ('replay', 'handoff'):
        program, why = build(work / 'plain', ROOT); assert program, why
        for warps, blocks in ORDERS:
            if mode == 'replay':
                got = digests(run(program, work, 'forms', warps, blocks), rule_handoff())
                wrong = [k for k in spellings if got[k] != gb10[k]]
            else:
                h = run(program, work, 'handoff', warps, blocks)
                wrong = [] if h is not None and hashlib.sha256(h).hexdigest() == gb10['handoff'] else ['handoff']
            assert not wrong, (warps, blocks, wrong[:5])
        print(f'{len(spellings)} spellings, 32 lanes each' if mode == 'replay' else 'a release/acquire handoff through the spellings, in global and shared memory,',
              f'in {len(ORDERS)} orders: the bytes of the GB10')
    elif mode == 'faults':
        for n, (name, (file, old, new, what)) in enumerate(FAULTS.items()):
            root = work / f'f{n}'
            for part in ('emu', 'tools'): shutil.copytree(ROOT / part, root / part)
            text = (root / file).read_text(); assert text.count(old) == 1, (name, text.count(old)); (root / file).write_text(text.replace(old, new))
            program, why = build(root / 'build', root)
            if what == 'refused':
                assert program is None and 'atom' in why and hinted_refused(root), (name, why[-200:])
                print(f'{name}: the program and each of the {len(spellings)} spellings are refused')
                continue
            if what == 'spin':
                assert run(program, root, 'handoff', cpu=FAULT_CPU) is None, name
                got = digests(run(program, root, 'forms'), rule_handoff())
                assert all(got[k] == gb10[k] for k in spellings), name
                print(f'{name}: the handoff does not end (stopped after {FAULT_CPU} s of a processor), all {len(spellings)} spellings are the GB10')
                continue
            got = digests(run(program, root, 'forms'), rule_handoff())
            missed = {k for k in spellings if got[k] != gb10[k]}
            if what == 'unsigned':
                other = digests(rule_forms(unsigned_minmax=True), rule_handoff())
                want = {k for k in spellings if other[k] != gb10[k]}
            else:
                want = {nm for nm, red, sp, op, t in forms.forms() if op == 'add' and not red}
            assert want and missed == want, (name, len(missed), len(want))
            print(f'{name}: the {len(want)} spellings it changes are not the GB10, all others are')
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
