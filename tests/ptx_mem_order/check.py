# SPDX-License-Identifier: Apache-2.0
"""Per-form GB10 parity + provenance + fail-closed + planted-fault checker for all 396 sm_121a memory-ordered ld/st forms."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import inline_ptx as ptx

GOLD = json.loads((HERE / 'gb10.json').read_text())
THREADS = 32
SLOTS_PER_THREAD = 204
REC_BYTES = 8
GOLDEN_BYTES = THREADS * SLOTS_PER_THREAD * REC_BYTES  # 52,224

CXX, LIB, OPT = sys.argv[1:4]
FLAGS = [CXX, '-std=c++17', '-O' + OPT, '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
         '-fno-strict-aliasing', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY',
         '-pthread', '-Wall', '-Wextra', '-Werror']
FAULT_FLAGS = [CXX, '-std=c++17', '-O1', '-U_FORTIFY_SOURCE', '-fno-extern-tls-init',
               '-fno-strict-aliasing', '-ffp-contract=off', '-DCUDA_EMU_CORE_TYPES_ONLY',
               '-pthread', '-Wall', '-Wextra', '-Werror']

FAULTS = [
    ('cta shared release/acquire peer to self',
     'asm volatile("ld.acquire.cta.shared.u64 %0, [%1];" : "=l"(r) : "r"(peer_sh) : "memory");',
     'asm volatile("ld.acquire.cta.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory");'),
    ('gpu shared::cta release/acquire payload swapped',
     'const uint64_t payload3 = seed ^ 0xcafebabe00000004ULL;',
     'const uint64_t payload3 = seed ^ 0xcafebabe00000000ULL;'),
    ('sys shared release/acquire peer to self',
     'asm volatile("ld.acquire.sys.shared.u64 %0, [%1];" : "=l"(r) : "r"(peer_sh) : "memory");',
     'asm volatile("ld.acquire.sys.shared.u64 %0, [%1];" : "=l"(r) : "r"(sh_addr) : "memory");'),
    ('global f32 sNaN payload corrupted',
     '0x7f800001u | ((uint32_t(seed) & 0x3fffffu) ^ 6u)',
     '0x7fc00001u | ((uint32_t(seed) & 0x3fffffu) ^ 6u)'),
    ('shared::cta f64 sNaN payload corrupted',
     '0x7ff0000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 65ULL)',
     '0x7ff8000000000001ULL | ((seed & 0x0007ffffffffffffULL) ^ 65ULL)'),
    ('sys global s16 value shifted',
     'uint16_t(seed + 134u)',
     'uint16_t(seed + 135u)'),
]

TYPES = [
    ('b16', 'h'), ('u16', 'h'), ('s16', 'h'),
    ('b32', 'r'), ('u32', 'r'), ('s32', 'r'), ('f32', 'f'),
    ('b64', 'l'), ('u64', 'l'), ('s64', 'l'), ('f64', 'd'),
]


def need(cond, msg):
    if not cond:
        raise SystemExit(str(msg))


def build(work, tag, raw_src, replace=None, flags=None):
    src = raw_src
    if replace is not None:
        old, new = replace
        need(src.count(old) == 1, f'expected exactly one occurrence of {old!r}, got {src.count(old)}')
        src = src.replace(old, new, 1)
    lowered, report = ptx.translate(src, strict=True)
    need(not report['refused'], f'refused opcodes: {report["refused"]}')
    low = work / f'{tag}.ii'
    exe = work / f'{tag}.exe'
    low.write_text(lowered)
    subprocess.run([*(flags or FLAGS), '-Wno-type-limits', str(low), LIB, '-o', str(exe)], check=True, timeout=220)
    return exe, report


def verify_per_form_map():
    pmap = json.loads((HERE / 'per_form_map.json').read_text(encoding='utf-8'))
    need(pmap['summary']['ptxas_sm121a_accepted'] == 396, pmap['summary'])
    need(pmap['summary']['ptxas_sm121a_rejected'] == 198, pmap['summary'])
    need(pmap['summary']['translated_by_inline_ptx'] == 396, pmap['summary'])
    need(pmap['summary']['executed_in_gb10_kernel'] == 396, pmap['summary'])
    need(pmap['summary']['gb10_per_form_value_oracle'] == 396, pmap['summary'])
    need(pmap['golden']['sha256'] == GOLD['sha256'], 'per_form_map sha256 mismatch')
    need(pmap['golden']['bytes'] == GOLDEN_BYTES, 'per_form_map bytes mismatch')
    names = {row['form'] for row in pmap['accepted_forms']}
    need(names == {n for n in ptx.MEM_ORDER if '.cluster.' not in n and not n.endswith('8')}, 'per_form_map does not match inline_ptx.MEM_ORDER')  # .cluster: tests/ptx_mem_order_cluster; 8-bit: tests/ptx_mem_order_8bit
    return {row['slot_index']: row['form'] for row in pmap['accepted_forms'] if row['form'].startswith('ld.')}


def check_rejected_198():
    count = 0
    for dirm, bad_sem in [('ld', 'release'), ('st', 'acquire')]:
        for scope in ('cta', 'gpu', 'sys'):
            for sp, ak in [('global', 'l'), ('shared', 'r'), ('shared::cta', 'r')]:
                for t, vk in TYPES:
                    count += 1
                    op = f'{dirm}.{bad_sem}.{scope}.{sp}.{t}'
                    if dirm == 'ld':
                        stmt = f'cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile("{op} %0, [%1];" : "={vk}"(v) : "{ak}"(a));'
                    else:
                        stmt = f'cuda_emu_ptx_translation_required\ncuda_emu_ptx_asm volatile("{op} [%0], %1;" :: "{ak}"(a), "{vk}"(v));'
                    code, report = ptx.translate(stmt)
                    need(not report['lowered'] and report['refused'] == {op: 1}, (op, report))
                    try:
                        ptx.translate(stmt, strict=True)
                    except ptx.Refuse:
                        pass
                    else:
                        need(False, f'strict mode failed to reject invalid {op}')
    need(count == 198, f'expected 198 invalid ordering forms, checked {count}')


def diff_per_form(got, golden, slot_to_form, order):
    if got == golden:
        return
    for t in range(THREADS):
        for s in range(SLOTS_PER_THREAD):
            off = (t * SLOTS_PER_THREAD + s) * REC_BYTES
            if got[off:off + REC_BYTES] != golden[off:off + REC_BYTES]:
                label = slot_to_form.get(s, f'handoff_slot_{s}')
                need(False, f'GB10 per-form mismatch order={order} thread={t} slot={s} ({label}): '
                            f'got={got[off:off+REC_BYTES].hex()} expected={golden[off:off+REC_BYTES].hex()}')


def main():
    slot_to_form = verify_per_form_map()
    check_rejected_198()

    golden = (HERE / 'gb10_golden.bin').read_bytes()
    need(len(golden) == GOLDEN_BYTES, f'golden size {len(golden)} != {GOLDEN_BYTES}')
    need(hashlib.sha256(golden).hexdigest() == GOLD['sha256'], 'golden sha256 mismatch')

    with tempfile.TemporaryDirectory(prefix='ptx_mem_order_') as td:
        work = Path(td)
        raw_ii = work / 'raw.ii'
        subprocess.run([
            CXX, '-E', '-P', '-x', 'c++', '-std=c++17', '-DCUDA_EMULATOR_TRANSLATE_PTX',
            '-DCUDA_EMU_CORE_TYPES_ONLY', f'-I{ROOT / "emu"}', f'-I{ROOT / "emu" / "include"}',
            str(HERE / 'replay.cu'), '-o', str(raw_ii),
        ], check=True)
        raw_src = raw_ii.read_text()

        exe, report = build(work, 'clean', raw_src)
        covered = set(report['lowered']) & set(ptx.MEM_ORDER)
        need(len(covered) == 396, f'expected 396 MEM_ORDER opcodes lowered, got {len(covered)}')

        for order in ('forward', 'reverse', 'interleaved'):
            out_bin = work / f'emu_{order}.bin'
            env = dict(os.environ, CUDA_EMU_ORDER=order)
            subprocess.run([str(exe), str(out_bin)], check=True, env=env)
            diff_per_form(out_bin.read_bytes(), golden, slot_to_form, order)

        # Runtime fail-closed traps
        def disable_core():
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

        for flag in ('--null-global', '--misaligned'):
            p = subprocess.run([str(exe), flag], preexec_fn=disable_core, capture_output=True)
            need(p.returncode == -signal.SIGABRT, f'{flag} expected SIGABRT, got {p.returncode}')

        # Six planted negative controls
        for idx, (desc, old, new) in enumerate(FAULTS):
            f_exe, _ = build(work, f'fault_{idx}', raw_src, replace=(old, new), flags=FAULT_FLAGS)
            f_out = work / f'fault_{idx}.out'
            subprocess.run([str(f_exe), str(f_out)], check=True)
            need(f_out.read_bytes() != golden, f'planted fault not caught: {desc}')

    print(f'PASS: 396/396 sm_121a memory-ordered ld/st verified per-form vs GB10 '
          f'(52,224 B non-aliased, sha256={GOLD["sha256"]}, 3 orders, 198/198 invalid rejected, 2/2 traps, 6/6 faults)')


if __name__ == '__main__':
    main()
