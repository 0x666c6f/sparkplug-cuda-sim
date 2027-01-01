# SPDX-License-Identifier: Apache-2.0
"""Memory-ordered 8-bit ld/st (b8, u8, s8): the 432 cases of forms.py and two loops that wait for a byte, against a GB10 and a rule, the 1,392 hinted
spellings of their 48 global bases, and faults that each must be caught. README.md says what each part holds.

check.py replay|spin|hinted|faults CXX LIBRARY OPT
check.py digests CASES SPIN     writes gb10.txt from what a GB10 printed"""
import hashlib, os, resource, shutil, signal, struct, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE)]
import forms  # noqa: E402
LANES, M = 32, (1 << 64) - 1
ORDERS = [('legacy', 'ascending'), ('descending', 'descending'), ('interleaved:3', 'seeded:7')]   # (warps, blocks)
CPU, FAULT_CPU = 60, 5   # seconds of a processor: a run that ends takes a small part of it; a wait that never ends is stopped
STORE = "self.code.append(f'{ns}store<::uint8_t, ::uint8_t, {str(shared).lower()}, {order}>({addr_expr}, static_cast<::uint8_t>({self.read(data, reg.kind)}));')"
FAULTS = {   # (file, old, new, what must happen)
    'no 8-bit forms in the translator': ('tools/inline_ptx.py', "        ('b8', 'B', '::uint8_t'), ('u8', 'B', '::uint8_t'), ('s8', 'S', '::uint8_t'),\n", '', 'refused'),
    's8 loads zero-extend': ('tools/inline_ptx.py', "if vk == 'S' else f'static_cast<{ty}>({byte})'", "if vk == 'X' else f'static_cast<{ty}>({byte})'", 's8 loads'),
    'stores write the second byte': ('tools/inline_ptx.py', STORE, STORE.replace('{self.read(data, reg.kind)})', '{self.read(data, reg.kind)} >> 8)'), 'stores'),
    'ordered loads give no turn': ('emu/ptx_mem_order.h', '  polled_value(ptr, bits_val);', '', 'spin'),
}


def byte(n, t):
    if 1 <= t % 8 <= 5: return (0, 0x80, 0xFF, 0x7F, 0x00, 0x01)[t % 8]
    x = (n * 32 + t + 1) * 0x9E3779B97F4A7C15 & M; x ^= x >> 29
    return x >> 56 & 0xFF


def rule_cases():
    """A load extends the byte into its register, by its sign for s8 and by zeros for b8 and u8; a store writes the low byte and nothing behind it."""
    out = bytearray()
    for n, (op, load, sp, t, k, c, w) in enumerate(forms.cases()):
        for lane in range(LANES):
            b = byte(n, lane)
            if load:
                v = (b - 256 if t == 's8' and b >= 0x80 else b) & (1 << 8 * w) - 1
                out += v.to_bytes(w, 'little') + b'\xA5' * (8 - w)
            else:
                out += bytes([b]) + b'\xA5' * 7
    return bytes(out)


def rule_spin():
    return struct.pack('<4Q', 0x81, M ^ 0xF, 0xFF82, 0x9C)   # u8 flag; s8 payload 0xF0 in 64 bits; s8 flag 0x82 in 16 bits; b8 payload 0x9C


def digests(c, s):
    d = {f'{op}/{k}': hashlib.sha256(c[i * LANES * 8:(i + 1) * LANES * 8]).hexdigest() for i, (op, load, sp, t, k, *_) in enumerate(forms.cases())}
    d['spin'] = hashlib.sha256(s).hexdigest()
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
    p = subprocess.run([program, mode, work / f'{mode}.bin'], capture_output=True, text=True, env=env, timeout=600, preexec_fn=lambda: limit(cpu))
    if p.returncode in (-signal.SIGXCPU, -signal.SIGKILL): return None
    assert p.returncode == 0, (mode, p.returncode, p.stderr[-300:])
    return (work / f'{mode}.bin').read_bytes()


def hinted(root):
    """Each hinted spelling, alone in an asm statement, is lowered to the code of its 8-bit base; a .L2::cache_hint spelling also checks its policy
    operand. Loads into a 32-bit register, stores from a 16-bit one."""
    sys.path.insert(0, str(root / 'tools'))
    import importlib; ptx = importlib.import_module('inline_ptx'); importlib.reload(ptx)
    sys.path.remove(str(root / 'tools'))
    spellings = (HERE / 'hinted.txt').read_text().split()
    bases = {op for op, load, sp, t in forms.forms() if sp == 'global'}
    wrong = []

    def program(s, pol, load, use):
        k, c = ('r', 'unsigned') if load else ('h', 'unsigned short')
        extra, more = (', %2' if use else '', ', "l"(q)') if pol else ('', '')
        body = f'{s} %0, [%1]{extra};' if load else f'{s} [%0], %1{extra};'
        ops = f': "={k}"(r) : "l"(p){more}' if load else f': : "l"(p), "{k}"(r){more}'
        return f'void f(unsigned long p, unsigned long q) {{ {c} r = 0; {ptx.MARKER} ("{body}" {ops} : "memory"); }}'
    for s in spellings:
        base = ptx.hinted_base(s)
        load, pol = s.startswith('ld.'), '.L2::cache_hint' in s
        try:
            code = ptx.translate(program(s, pol, load, True), strict=True)[0]
            want = ptx.translate(program(base, pol, load, False), strict=True)[0]
        except ptx.Refuse as e:
            wrong.append(f'{s}: {e}'); continue
        if base not in bases: wrong.append(f'{s}: base {base}')
        elif code.replace('::emu::ptx::policy(cuda_emu_ptx_2); ', '') != want: wrong.append(f'{s}: not the code of {base}')
        elif pol != ('::emu::ptx::policy(cuda_emu_ptx_2);' in code): wrong.append(f'{s}: policy operand')
    return len(spellings), wrong


def main(work):
    mode = sys.argv[1]
    if mode == 'digests':
        c, s = Path(sys.argv[2]).read_bytes(), Path(sys.argv[3]).read_bytes()
        assert (c, s) == (rule_cases(), rule_spin()), 'the GB10 is not the rule'
        (HERE / 'gb10.txt').write_text('# GB10, CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job 2611, two equal runs: SHA-256 of the 32 lanes of each case, and of the waits\n'
                                       + ''.join(f'{k} {v}\n' for k, v in digests(c, s).items()))
        return
    gb10 = dict(l.split() for l in (HERE / 'gb10.txt').read_text().splitlines() if not l.startswith('#'))
    assert gb10 == digests(rule_cases(), rule_spin()), 'gb10.txt is not the rule'
    cases = [k for k in gb10 if k != 'spin']
    if mode in ('replay', 'spin'):
        program, why = build(work / 'plain', ROOT); assert program, why
        for warps, blocks in ORDERS:
            if mode == 'replay':
                got = digests(run(program, work, 'cases', warps, blocks), rule_spin())
                wrong = [k for k in cases if got[k] != gb10[k]]
            else:
                s = run(program, work, 'spin', warps, blocks)
                wrong = [] if s is not None and hashlib.sha256(s).hexdigest() == gb10['spin'] else ['spin']
            assert not wrong, (warps, blocks, wrong[:5])
        print(f'{len(cases)} cases of the 144 8-bit forms, 32 lanes each' if mode == 'replay' else 'two loops that wait for a byte set by the other warp',
              f'in {len(ORDERS)} orders: the bytes of the GB10')
    elif mode == 'hinted':
        n, wrong = hinted(ROOT)
        assert n == 1392 and not wrong, (n, wrong[:5])
        print(f'{n} hinted spellings of the 48 global 8-bit bases: each lowered to the code of its base')
    elif mode == 'faults':
        for name, (file, old, new, what) in FAULTS.items():
            root = work / f'f{len(os.listdir(work))}'
            for part in ('emu', 'tools'): shutil.copytree(ROOT / part, root / part)
            text = (root / file).read_text(); assert text.count(old) == 1, (name, text.count(old)); (root / file).write_text(text.replace(old, new))
            program, why = build(root / 'build', root)
            if what == 'refused':
                n, wrong = hinted(root)
                assert program is None and why and len(wrong) == n, (name, why[-200:], len(wrong))
                print(f'{name}: the program and all {n} hinted spellings are refused')
                continue
            if what == 'spin':
                assert run(program, root, 'spin', cpu=FAULT_CPU) is None, name
                got = digests(run(program, root, 'cases'), rule_spin())
                assert all(got[k] == gb10[k] for k in cases), name
                print(f'{name}: the waits do not end (stopped after {FAULT_CPU} s of a processor), all {len(cases)} cases are the GB10')
                continue
            got = digests(run(program, root, 'cases'), rule_spin())
            missed = {k for k in cases if got[k] != gb10[k]}
            want = {f'{op}/{k}' for op, load, sp, t, k, *_ in forms.cases() if (load and t == 's8' if what == 's8 loads' else not load)}
            assert missed == want, (name, len(missed), len(want))
            print(f'{name}: the {len(want)} cases of {what} are not the GB10, all others are')
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
