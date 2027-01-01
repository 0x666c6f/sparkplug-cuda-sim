import copy, datetime, io, json, os, shutil, subprocess, sys, tempfile, unittest
from contextlib import redirect_stdout
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import check_core, coverage, proof_manifest as pm, removed_tests  # noqa: E402


class Core(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name) / 'tree'
        shutil.copytree(ROOT, self.root, ignore=shutil.ignore_patterns('.git', 'build'))

    def wrong(self):
        return '\n'.join(check_core.includes(self.root) + check_core.roster(self.root))

    def edit(self, name, old, new):
        t = (self.root / name).read_text()
        self.assertIn(old, t)
        (self.root / name).write_text(t.replace(old, new, 1))

    def test_as_it_is(self):
        self.assertEqual(self.wrong(), '')

    def test_header_missing_from_both_source_and_package(self):
        import subprocess

        prefix = self.root.parent / 'package'
        include = prefix / 'include/cuda-emulator'
        licenses = prefix / 'share/licenses/cuda-emulator'
        licenses.mkdir(parents=True)
        for header in (self.root / 'emu').rglob('*'):
            if not (header.is_file() and (header.suffix == '.h' or header.name in ('target', 'ptx'))):
                continue
            dest = include / header.relative_to(self.root / 'emu')
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(header, dest)
        for name in ('LICENSE', 'NOTICE', 'LICENSES/BSD-3-Clause-CUTLASS.txt'):
            shutil.copy(self.root / name, licenses)

        cmd = [sys.executable, '-B', ROOT / 'tools/check_core.py', '--root', self.root, '--package', prefix]
        subprocess.run(cmd, check=True, capture_output=True)
        for header_name in ('fdiv_rn.h', 'fsub_rn.h', 'mma_exact.h', 'mma_gb10.h', 'mma_s8.h', 'tensor_inputs.h', 'tensor_sum.h'):
            (self.root / 'emu' / header_name).unlink()
            (include / header_name).unlink()
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn('emu/fdiv_rn.h is missing', result.stdout)
        self.assertIn('emu/fsub_rn.h is missing', result.stdout)
        self.assertIn('emu/mma_exact.h is missing', result.stdout)
        self.assertIn('emu/mma_gb10.h is missing', result.stdout)
        self.assertIn('emu/mma_s8.h is missing', result.stdout)
        self.assertIn('emu/tensor_inputs.h is missing', result.stdout)
        self.assertIn('emu/tensor_sum.h is missing', result.stdout)

    def test_includes_of_a_consumer(self):
        for line in ('#include "common.cuh"', '#include "../adapters/consumer/cuda_emu.h"', '#include <cublas_v2.h>', '#  include <consumer_cuda.h> // x'):
            with self.subTest(line):
                before = (self.root / 'emu/cuda_emu.h').read_text()
                (self.root / 'emu/cuda_emu.h').write_text(line + '\n' + before)
                self.assertIn('not of the core', self.wrong())
                (self.root / 'emu/cuda_emu.h').write_text(before)

    def test_a_build_with_the_adapter(self):
        self.edit('CMakeLists.txt', 'emu/api.cpp', 'emu/api.cpp adapters/consumer/runtime.cpp')
        self.assertIn('names adapters', self.wrong())

    def test_roster_and_licenses(self):
        (self.root / 'emu/new.h').write_text('')
        (self.root / 'emu/arith.h').unlink()
        (self.root / 'LICENSE').unlink()
        (self.root / 'LICENSES/BSD-3-Clause-CUTLASS.txt').unlink()
        self.edit('NOTICE', 'CUTLASS (', 'x (')
        self.edit('NOTICE', 'BSD-3-Clause-CUTLASS', 'BSD-3-Clause')
        for what in ('emu/new.h is not listed', 'emu/arith.h is missing', 'LICENSE is missing', 'NOTICE is missing or lacks',
                     'LICENSES/BSD-3-Clause-CUTLASS.txt is missing'):
            self.assertIn(what, self.wrong())


TRACE, CPU, DEVICE, CPU_ROUTE, CUDA_ROUTE, COVERAGE = pm.LABELS
ID, OTHER = 'a::one', 'b::two'


class Coverage(unittest.TestCase):
    """The table of README.md is what the tree gives. The emulator is compiled once, for all of these tests."""
    @classmethod
    def setUpClass(cls):
        cls.inventory = coverage.rows_of(ROOT / 'coverage/inventory.tsv', 5)
        cls.has = coverage.declared(ROOT, cls.inventory)

    def tree(self):
        """This tree with files that can be changed; what is only read is linked (CMake configures it, so all of it is there)."""
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        root = Path(d.name)
        shutil.copytree(ROOT / 'coverage', root / 'coverage')
        for f in ('README.md', 'CMakeLists.txt'):
            shutil.copy(ROOT / f, root / f)
        (root / 'tests').mkdir()
        for f in (ROOT / 'tests').iterdir():
            if f.name in ('wmma',): shutil.copytree(f, root / 'tests' / f.name)   # changed by the tests below
            elif f.name in ('fixtures.cmake',) or f.suffix == '.cmake' or f.is_file(): shutil.copy(f, root / 'tests' / f.name)
            else: (root / 'tests' / f.name).symlink_to(f)
        for f in ROOT.iterdir():
            if not (root / f.name).exists() and f.name not in ('.git', 'build'):
                (root / f.name).symlink_to(f)
        return root

    def gb10_rows(self, root, fixture):
        ledger, _ = coverage.measure(root, self.has)
        return [l for l in ledger if l.split('\t')[4] == fixture]

    def says(self, root, *words, has=None):
        wrong = '\n'.join(coverage.check(root, self.has if has is None else has))
        for w in words:
            self.assertIn(w, wrong)
        self.assertTrue(wrong)

    def edit(self, f, old, new):
        t = f.read_text()
        self.assertIn(old, t)
        f.write_text(t.replace(old, new, 1))

    def picked(self):
        """A function of the Runtime API and one of the Driver API that count as equal to a GB10."""
        rows = [l.split('\t') for l in (ROOT / 'coverage/evidence.tsv').read_text().splitlines()]
        return [next(r[1] for r in rows if r[0] == f and r[2] == '1/1' and r[4].startswith('tests/')) for f in ('runtime', 'driver')]

    def without(self, *names):
        return {r for r in self.has if r[1] not in names}

    def test_this_tree(self):
        self.assertEqual(coverage.check(ROOT, self.has), [], 'run python3 tools/coverage.py --write')

    def test_written_again(self):
        root = self.tree()
        files = [root / 'README.md', root / 'coverage/evidence.tsv']
        before = [f.read_bytes() for f in files]
        coverage.write(root, self.has)
        self.assertEqual([f.read_bytes() for f in files], before)
        files[1].unlink()  # from nothing: the same counts, perhaps by another test that holds the same
        coverage.write(root, self.has)
        self.assertEqual(files[0].read_bytes(), before[0])
        self.assertEqual(coverage.check(root, self.has), [])

    def test_stale(self):
        a, _ = self.picked()
        root = self.tree()
        coverage.write(root, self.without(a))
        self.assertEqual(coverage.check(root, self.without(a)), [])
        self.says(root, 'evidence.tsv is not', f'runtime\t{a}\t1/1', 'table of README.md is not')  # the emulator now has it
        coverage.write(root, self.has)
        self.assertEqual(coverage.check(root, self.has), [])
        self.says(root, f'runtime\t{a}\t0/1', has=self.without(a))                                  # and lost it again
        (root / 'tests/runtime_api').unlink()                                                        # the evidence is gone
        self.says(root, 'evidence.tsv is not', 'table of README.md is not')

    def test_edited_by_hand(self):
        row = next(l for l in (ROOT / 'README.md').read_text().splitlines() if l.startswith('| Cooperative Groups |'))
        root = self.tree()
        self.edit(root / 'README.md', row, row.replace(row.split(' | ')[2], '144 / 144 (100.0%)'))
        self.says(root, 'table of README.md is not', row)
        root = self.tree()
        self.edit(root / 'README.md', coverage.END, '')
        self.says(root, 'marks of the coverage table')
        ledger = (ROOT / 'coverage/evidence.tsv').read_text().splitlines()
        gap = next(l for l in ledger if l.endswith('\t-\t-'))
        for new in (gap[:-1] + 'tests/api', gap[:-3] + 'tests/wmma\ttests/wmma'):
            root = self.tree()
            self.edit(root / 'coverage/evidence.tsv', gap + '\n', new + '\n')
            self.says(root, 'evidence.tsv is not', gap)
        root = self.tree()
        self.edit(root / 'coverage/evidence.tsv', ledger[0] + '\n', '')
        self.says(root, 'evidence.tsv is not', ledger[0])

    def test_claims(self):
        for old, new, why in (('fixture: tests/wmma', 'fixture: tests/wmma_of_nobody', 'CTest does not run'), ('gb10.txt', 'gb10-lost.txt', 'has no file'),
                              ('\n*', '\nno_such_overload', 'not in the inventory'), ('state: gb10', 'state: certain', 'needs fixture')):
            root = self.tree()
            self.edit(root / 'coverage/claims/wmma.txt', old, new)
            self.says(root, why)
        root = self.tree()
        self.edit(root / 'coverage/claims/device_math.txt', 'fabsf', 'normcdfinvf')
        self.says(root, 'no code of tests/device_math has normcdfinvf')

    def test_a_removed_registration_loses_its_credits(self):
        """Review 5108263963: without the test wmma_device, which compares with gb10.txt, the 185 declarations are not equal to a
        GB10, although check.py, gb10.txt and the executable stay, and the folder is still named in CMakeLists.txt."""
        root = self.tree()
        before = self.gb10_rows(root, 'tests/wmma')
        self.assertEqual(len(before), 185)
        self.edit(root / 'CMakeLists.txt', 'foreach(part device stops)', 'foreach(part stops)')
        self.assertNotIn('wmma_device', coverage.registered(root)[0])
        self.says(root, 'evidence.tsv is not', 'table of README.md is not')
        self.assertEqual(self.gb10_rows(root, 'tests/wmma'), [])
        coverage.write(root, self.has)
        self.assertEqual(coverage.check(root, self.has), [])

    def test_a_word_in_cmake_is_not_a_test(self):
        """A folder whose name is only written in CMakeLists.txt, or which builds an executable that no test runs, counts nothing;
        the same folder with a registered test counts."""
        root = self.tree()
        new = root / 'tests/aaa_new_test'; new.mkdir()
        (new / 'check.cpp').write_text('int main() { return cudaFuncGetName(nullptr, nullptr) == cudaSuccess ? 0 : 1; }\n')
        self.edit(root / 'CMakeLists.txt', 'project(', '# tests/aaa_new_test\nproject(')
        with (root / 'CMakeLists.txt').open('a') as f:
            f.write('add_executable(aaa_new_test tests/aaa_new_test/check.cpp)\n')
        self.assertNotIn('tests/aaa_new_test', {x for v in coverage.registered(root)[0].values() for x in v})
        self.assertEqual([l for l in coverage.measure(root, self.has)[0] if 'tests/aaa_new_test' in l], [])
        with (root / 'CMakeLists.txt').open('a') as f:
            f.write('add_test(NAME aaa_new_test COMMAND aaa_new_test)\n')
        self.assertEqual(coverage.registered(root)[0]['aaa_new_test'], frozenset({'tests/aaa_new_test'}))

    def test_answers_count_only_through_a_bound_registered_test(self):
        """A file of GB10 answers without a measured binding, or bound to a test that is not registered, gives no GB10 credit."""
        rows = (ROOT / 'coverage/bindings.tsv').read_text().splitlines()
        line = next(l for l in rows if l.startswith('tests/wmma/gb10.txt\t'))
        for new in ('', 'tests/wmma/gb10.txt\twmma_of_nobody', 'tests/wmma/gb10.txt\t-', 'tests/wmma/gb10.txt\twmma_device,wmma_of_nobody'):
            root = self.tree()
            self.edit(root / 'coverage/bindings.tsv', line + '\n', new + '\n' if new else '')
            self.assertEqual(self.gb10_rows(root, 'tests/wmma'), [], new)
            self.says(root, 'evidence.tsv is not')

    def test_a_change_without_coverage(self):
        root = self.tree()
        self.edit(root / 'README.md', '## License', 'Another sentence.\n\n## License')
        self.edit(root / 'CMakeLists.txt', 'project(', '# aaa_new_test\nproject(')
        new = root / 'tests/aaa_new_test'  # it uses what other tests already hold, and stands before them
        new.mkdir()
        (new / 'check.cpp').write_text('int main() { return __popc(3) + cudaFree(0); }\n')
        with (root / 'CMakeLists.txt').open('a') as f:
            f.write('add_executable(aaa_new_test tests/aaa_new_test/check.cpp)\n')
        self.assertEqual(coverage.check(root, self.has), [])

    def test_two_changes_at_once(self):
        """Two branches bring one function each and both write the table. Neither side is right after the merge."""
        a, b = self.picked()
        root = self.tree()
        git = lambda *c, ok=True: subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', '-c', 'commit.gpgsign=false', *c], cwd=root, check=ok, capture_output=True, text=True)
        rest = self.without(a, b)
        coverage.write(root, rest)
        git('init', '-q', '-b', 'main')
        git('add', 'README.md', 'CMakeLists.txt', 'coverage')
        git('commit', '-q', '-m', 'base')
        for branch, name in (('one', a), ('two', b)):
            git('checkout', '-q', '-b', branch, 'main')
            coverage.write(root, self.without({a: b, b: a}[name]))
            git('commit', '-q', '-a', '-m', branch)
        git('checkout', '-q', 'main')
        git('merge', '-q', '--squash', 'one')
        git('commit', '-q', '-m', 'one is in main')
        git('checkout', '-q', 'two')
        self.assertNotEqual(git('merge', '--no-edit', 'main', ok=False).returncode, 0)
        self.assertIn('README.md', git('diff', '--name-only', '--diff-filter=U').stdout)
        self.says(root, 'README.md')
        for side in ('--ours', '--theirs'):
            git('checkout', side, '--', 'README.md')
            self.says(root, 'table of README.md is not')
        git('checkout', '-m', '--', 'README.md')  # the conflict again
        self.assertIn('<<<<<<<', (root / 'README.md').read_text())
        coverage.write(root, self.has)
        self.assertEqual(coverage.check(root, self.has), [])
        self.assertEqual((root / 'README.md').read_bytes(), (ROOT / 'README.md').read_bytes())


class InventoryNvcc(unittest.TestCase):
    """coverage_inventory.py --nvcc: a failed run of nvcc must never write the inventory (review 5108263970)."""
    def setUp(self):
        import coverage_inventory as ci
        self.ci, d = ci, tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root, self.cuda = Path(d.name, 'root'), Path(d.name, 'cuda')
        shutil.copytree(ROOT / 'coverage', self.root / 'coverage')
        (self.cuda / 'bin').mkdir(parents=True); (self.cuda / 'include').mkdir()
        (self.cuda / 'version.json').write_text(json.dumps({'cuda': {'version': '13.5.1'}, 'cuda_nvcc': {'version': '13.5.1'}}))
        self.files = [self.root / 'coverage' / f for f in ('inventory.tsv', 'libcudacxx.tsv', 'toolkit.json')]
        self.before = [f.read_bytes() for f in self.files]
        class Headers:
            def __init__(self, path): self.read = {}
            def bytes(self, f): return b''
        for name, value in (('Headers', Headers), ('KEPT_HEADERS', []), ('vectors', lambda h, rows, d: None), ('libcudacxx', lambda h, root: [])):
            p = mock.patch.object(ci, name, value); p.start(); self.addCleanup(p.stop)
        for name in ('host', 'functions', 'templates', 'classes', 'matrices', 'mathematics'):
            p = mock.patch.object(ci, name, lambda h, rows: None); p.start(); self.addCleanup(p.stop)

    def run_main(self, *args):
        with mock.patch.object(sys, 'argv', ['coverage_inventory.py', str(self.cuda), '--root', str(self.root), *args]), redirect_stdout(io.StringIO()) as out:
            code = self.ci.main()
        return code, out.getvalue()

    def nvcc(self, script):
        f = self.cuda / 'bin/nvcc'; f.write_text('#!/bin/sh\n' + script); f.chmod(0o755)

    def test_a_fatal_exit_without_parsed_errors_fails_and_writes_nothing(self):
        self.nvcc('echo "nvcc fatal   : Unsupported gpu architecture \'compute_121a\'" >&2; exit 1\n')
        code, out = self.run_main('--nvcc')
        self.assertEqual(code, 1); self.assertIn('Unsupported gpu architecture', out)
        self.assertEqual([f.read_bytes() for f in self.files], self.before)

    def test_a_header_error_outside_the_probes_fails_and_writes_nothing(self):
        self.nvcc('echo "/usr/local/cuda/include/crt/host_config.h(12): error: unsupported compiler" >&2; exit 2\n')
        code, out = self.run_main('--nvcc')
        self.assertEqual(code, 1); self.assertEqual([f.read_bytes() for f in self.files], self.before)

    def test_control_a_clean_run_writes(self):
        self.nvcc('exit 0\n')
        code, out = self.run_main('--nvcc')
        self.assertIsNone(code); self.assertIn('exit 0, 0 errors', out)
        self.assertNotEqual(self.files[2].read_bytes(), self.before[2])   # toolkit.json written again from the fake toolkit


class Manifest(unittest.TestCase):
    """One made-up proof with every part, signed with a key of this test. Each test spoils one part."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir, self.trust, self.keys = (Path(d.name) / n for n in ('artifacts', 'trust', 'keys'))
        for f in (self.dir, self.trust, self.keys):
            f.mkdir()
        for who in ('reviewer', 'other', 'stranger', 'author'):
            subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-C', '', '-f', self.keys / who], check=True)
        self.signers(f'Reviewer {self.key("reviewer")}', f'Other {self.key("other")}', f'Author {self.key("author")}')
        (self.trust / 'revoked_keys').write_text('')
        (self.trust / 'revoked_decisions').write_text('# none\n')
        rows = {ID: {'scope': 'device'}, OTHER: {'scope': 'device'}, 'c::three': {'scope': 'layout'}}
        self.ledger = json.dumps({'rows': rows, 'proof_requirements': sorted(pm.PROVENANCE)}).encode()
        self.m = {'schema': pm.SCHEMA, 'emulator': {'commit': '1' * 40, 'tree': '2' * 40, 'api': 1, 'abi': 1},
                  'consumer': {'name': 'x', 'commit': '3' * 40, 'tree': '4' * 40},
                  'roster': {'count': 3, 'sha256': pm.digest(rows), 'ledger_sha256': pm.hashed(self.ledger), 'kernel_scopes': ['device']},
                  'entries': [self.plan(i) for i in rows]}

        self.target = {
            'emulator': {'commit': '1' * 40, 'tree': '2' * 40, 'api': 1, 'abi': 1},
            'consumer': {'name': 'x', 'commit': '3' * 40, 'tree': '4' * 40},
            'ledger_sha256': pm.hashed(self.ledger),
            'claims': {i: {'selector': i, 'author': 'Author', 'axis': 'abi' if i == 'c::three' else 'kernel'} for i in rows}}

    # What a valid proof is made of

    def key(self, who):
        return (self.keys / f'{who}.pub').read_text().strip()

    def signers(self, *lines):
        (self.trust / 'allowed_signers').write_text(''.join(l + '\n' for l in lines))

    def file(self, b):
        b = b if isinstance(b, bytes) else b.encode()
        (self.dir / pm.hashed(b)).write_bytes(b)
        return pm.hashed(b)

    def plan(self, name):
        return {'id': name, 'axis': 'kernel', 'state': 'planned', 'reason': 'no adapter', 'next_gate': 'write it', 'limits': None,
                'labels': {k: {'state': 'not_run', 'receipt_sha256': None} for k in pm.LABELS}, 'proof': None, 'review': None}

    def proof(self, name):
        at = lambda where, index, a, b: {'where': where, 'index': index, 'expected': a, 'mutated': b}
        fault = lambda kind, breaks, w: {
            'name': breaks, 'defect': 'a wrong ' + breaks, 'kind': kind, 'breaks': breaks, 'predicted_utc': '2026-01-01T00:00:00Z', 'predicted': w,
            'observed_utc': '2026-01-01T02:00:00Z', 'observed': dict(w), 'exit': 1, 'control_exit': 0, 'record_sha256': self.file(f'{name} fault {breaks}')}
        self.x, self.y = b'\x01\0\0\0\x02\0\0\0', b'\xa5\xa5\x03\0\0\0\xa5\xa5'
        buffer = lambda n, b, **more: {'name': n, 'bytes': len(b), 'sha256': pm.hashed(b), 'dtype': 'u32', 'strides': [4], 'alias': None, 'nonfinite': 'none', **more}
        case = f'fn {name.split("::")[1]}() {{ run() }}'
        source = {'path': f'tests/{name.split("::")[0]}.rs', 'sha256': self.file(f'use x;\n{case}\n')}
        return {
            'author': 'Author', 'selector': name, 'source': source, 'case_sha256': self.file(case),
            'kernels': [{'path': 'src/k.cu', 'sha256': self.file('#include <cuda_runtime.h>\n#include "../inc/k.cuh"\nvoid k_sum() {}')}],
            'headers': [{'path': 'inc/k.cuh', 'sha256': self.file('#pragma once')}], 'reference': {'path': 'ref.rs', 'sha256': self.file('fn sum() {}')},
            'reference_run_sha256': None, 'cases': [{'ordinal': 0, 'seed': 7, 'scalars': {'n': 2}, 'streams': ['x', 'y']}, {'ordinal': 1, 'seed': 'none: refused', 'scalars': {}, 'streams': ['x']}],
            'inputs': [buffer('x', self.x, shape=[2], offset=0) | {'sha256': self.file(self.x)}],
            'outputs': [buffer('y', self.y, shape=[1], offset=2, prefill='a5', guard=[2, 2])],
            'launches': [{'case': 0, 'kernel': 'k_sum<2>', 'grid': [2, 1, 1], 'block': [64, 1, 1], 'shared_bytes': 8, 'args': [
                {'name': 'in', 'stream': 'x', 'offset': 0}, {'name': 'out', 'stream': 'y', 'offset': 2}, {'name': 'n', 'type': 'u32', 'value': 2}, {'name': 'f', 'type': 'f32', 'value': '0x80000000'}]}],
            'refusals': [{'case': 1, 'locus': 'shim', 'result': 'Err', 'status_code': 2, 'message': 'not aligned', 'launches_after': 0, 'bytes_written': 0, 'intact': ['y'], 'control': 0}],
            'falsifiers': [fault('altered_input', 'inputs', at('x', 0, '01', '02')), fault('altered_record', 'dispatch', at('dispatch', 0, 'k_sum', 'none')),
                           fault('compiled_mutant', 'outputs', at('y', 2, '03', '04'))],
            'provenance': {k: {'path': k, 'class': pm.CLOSED, 'sha256': self.file(f'{name} {k}')} for k in pm.PROVENANCE}}

    def run_of(self, x, side, spoil=None):
        """Records one run, with captures of its own."""
        p, route = x['proof'], side in (CPU_ROUTE, CUDA_ROUTE)
        r = {'schema': pm.RUN, 'id': x['id'], 'side': side, 'emulator': self.m['emulator'], 'consumer': self.m['consumer'], 'selector': p['selector'], 'command': 'run it',
             'host': 'h', 'producer_sha256': self.file('program ' + side), 'started_utc': '2026-01-01T01:00:00Z', 'finished_utc': '2026-01-01T01:30:00Z',
             'exit': 0, 'passed': 1, 'skipped': 0, 'streams': None if route else {'x': pm.hashed(self.x), 'y': pm.hashed(self.y)},
             'launches': None if route or side == 'REFERENCE' else copy.deepcopy(p['launches']), 'refusals': None if route else copy.deepcopy(p['refusals'])}
        if spoil:
            spoil(r)
        h = self.file(json.dumps(r))
        if not route:
            (self.dir / 'runs' / h).mkdir(parents=True, exist_ok=True)
            (self.dir / 'runs' / h / 'y').write_bytes(self.y)
        if side == 'REFERENCE':
            p['reference_run_sha256'] = h
        else:
            x['labels'][side] = {'state': 'pass', 'receipt_sha256': h}
        return h

    def claim(self, name=ID, state='complete', change=None):
        """Makes the entry a proof with all of its runs, and `change` before they ran."""
        x = self.plan(name) | {'state': state, 'reason': None, 'limits': 'no timing', 'next_gate': None if state == 'complete' else 'the routes', 'proof': self.proof(name)}
        self.m['entries'][[e['id'] for e in self.m['entries']].index(name)] = x
        if change:
            change(x['proof'])
        x['labels'][TRACE] = {'state': 'pass', 'receipt_sha256': self.file(f'{name} trace')}
        for side in ('REFERENCE', CPU, DEVICE, CPU_ROUTE, CUDA_ROUTE)[:{'cpu_match': 2, 'device_match': 3, 'complete': 5}[state]]:
            self.run_of(x, side)
        if state == 'complete':
            x['labels'][COVERAGE]['state'] = 'pass'
        return x

    def sign(self, x, who='reviewer', **other):
        """The decision as the tool drafts it, filled in and signed."""
        x['review'] = None
        now = datetime.datetime.now(datetime.timezone.utc)
        t = lambda days: (now + datetime.timedelta(days)).strftime('%Y-%m-%dT%H:%M:%SZ')
        d = pm.check(self.m, self.ledger, self.dir, self.trust, 'Reviewer', x['id'], target=self.target)
        return self.seal(x, d | {'verdict': 'accepted', 'reviewer': 'Reviewer', 'issued_utc': t(-1), 'expires_utc': t(30)} | other, who)

    def seal(self, x, d, who='reviewer', space=pm.DECISION):
        text = json.dumps(d).encode()
        s = subprocess.run(['ssh-keygen', '-q', '-Y', 'sign', '-f', self.keys / who, '-n', space], input=text, capture_output=True, check=True).stdout
        x['review'] = {'decision_sha256': self.file(text), 'signature_sha256': self.file(s)}
        return d

    def check(self):
        return pm.check(self.m, self.ledger, self.dir, self.trust, 'Reviewer', target=self.target)

    def refused(self, why):
        with self.assertRaisesRegex(pm.Wrong, why):
            self.check()

    # What passes

    def test_signed_and_exact(self):
        for state in ('device_match', 'complete'):
            with self.subTest(state):
                self.sign(self.claim(state=state))
                self.assertEqual(self.check(), dict.fromkeys(pm.STATES, 0) | {'planned': 2, state: 1})

    def test_two_ids_with_distinct_build_receipts(self):
        self.sign(self.claim())
        self.sign(self.claim(OTHER))
        self.assertEqual(self.check()['complete'], 2)

    def test_cpu_match_is_not_complete(self):
        x = self.claim(state='cpu_match')
        x['proof']['provenance']['actual_mutation_control_receipts'] = {'path': None, 'sha256': None, 'class': pm.OPEN[1]}
        self.assertEqual(self.check()['cpu_match'], 1)

    def test_the_command(self):
        self.sign(self.claim())
        (self.keys / 'm').write_text(json.dumps(self.m))
        (self.keys / 'l').write_bytes(self.ledger)
        a = [str(self.keys / 'm'), '--ledger', str(self.keys / 'l'), '--artifacts', str(self.dir)]
        trusted = ['--trust', str(self.trust), '--reviewer', 'Reviewer']
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(pm.main(a + trusted), 1)
        self.assertIn('requires --target', out.getvalue())
        (self.keys / 'target').write_text(json.dumps(self.target))
        a.extend(['--target', str(self.keys / 'target')])
        for more, code, last in (([], 1, 'refused: a::one: its decision needs --trust and --reviewer'),
                                 (['--trust', str(self.trust), '--reviewer', 'Reviewer'], 0, 'complete: 1/3')):
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(pm.main(a + more), code)
            self.assertEqual(out.getvalue().splitlines()[-1], last)

        for side in ('emulator', 'consumer'):
            self.assertIn(f'{side} commit {self.target[side]["commit"]} tree {self.target[side]["tree"]}', out.getvalue())

    def test_na_is_for_what_has_no_kernel(self):
        x = self.claim('c::three', change=lambda p: p.update(
            kernels='n/a: host code', headers=[], inputs='n/a: no input', launches=[], refusals=[], cases=[{'ordinal': 0, 'seed': 'none: sizes', 'scalars': {}, 'streams': ['y']}],
            falsifiers=p['falsifiers'][2:], provenance=p['provenance'] | dict.fromkeys(pm.DEVICE_ONLY, 'n/a: no device')))
        for side in ('REFERENCE', CPU):
            self.run_of(x, side, lambda r: r['streams'].pop('x'))
        for k in (DEVICE, CUDA_ROUTE):
            x['labels'][k] = {'state': 'n/a: a host layout', 'receipt_sha256': None}
        self.refused('c::three: DEVICE_GOLDEN_MATCH: n/a is not for this')
        x['axis'] = 'abi'
        decision = self.sign(x)
        self.assertEqual(decision['axis'], 'abi')
        self.assertEqual(decision['exceptions'][CUDA_ROUTE], 'n/a: a host layout')
        self.assertEqual(self.check()['complete'], 1)
        ordinary = x['labels'][CPU_ROUTE]
        x['labels'][CPU_ROUTE] = {'state': 'n/a: host', 'receipt_sha256': None}
        self.refused('ORDINARY_CPU_ROUTE_PASS: n/a')
        x['labels'][CPU_ROUTE] = ordinary
        self.m['roster']['kernel_scopes'].append('layout')
        self.refused("the ledger says 'layout', so the axis is kernel")

    # Who accepts it

    def test_nobody_accepts_himself(self):
        for state in ('device_match', 'complete'):
            x = self.claim(state=state)
            self.refused('a::one: review is no object')
            x['review'] = {'author': 'A', 'reviewer': 'B', 'verdict_sha256': self.file('yes'), 'approval_sha256': self.file('yes!')}
            self.refused('review has the fields')
            x['review'] = {'decision_sha256': self.file(state + ' accepted'), 'signature_sha256': self.file(state + ' signed')}
            self.refused('no valid signature of Reviewer')

    def test_wrong_reviewer(self):
        x = self.claim()
        for who in ('other', 'stranger'):
            self.sign(x, who)
            self.refused('no valid signature of Reviewer')
        self.sign(x, reviewer='Other')
        self.refused("the decision is of 'Other'")
        self.seal(x, self.sign(x), space='file')
        self.refused('no valid signature')

    def test_self_review(self):
        self.target['claims'][ID]['author'] = ' reviewer'
        self.sign(self.claim(change=lambda p: p.update(author=' reviewer')))
        self.refused('the author is the reviewer')
        self.target['claims'][ID]['author'] = 'Author'
        self.sign(self.claim())
        self.signers(f'Reviewer {self.key("reviewer")}', f'Author {self.key("reviewer")}')
        self.refused('the author is the reviewer')

    def test_another_candidate(self):
        x = self.claim(state='device_match')
        d = self.sign(x)
        for k in ('emulator', 'consumer'):
            for f in ('commit', 'tree'):
                with self.subTest(f'{k} {f}'):
                    old, self.m[k][f] = self.m[k][f], '9' * 40
                    self.refused('REFERENCE run is of other commits')
                    self.m[k][f] = old
                    self.seal(x, d | {k: d[k] | {f: '9' * 40}})
                    self.refused(f'the decision is about another {k}')
        x['limits'] = 'none'
        self.seal(x, d)
        self.refused('about another entry_sha256')

    def test_a_decision_is_about_one_proof(self):
        x = self.claim(state='device_match')
        d = self.sign(x)
        for k, v in {'id': OTHER, 'state': 'complete', 'case_sha256': '0' * 64, 'evidence': d['evidence'][1:], 'entry_sha256': '0' * 64, 'author': 'X',
                     'roster': d['roster'] | {'ledger_sha256': '0' * 64}}.items():
            with self.subTest(k):
                self.seal(x, d | {k: v})
                self.refused(f'about another {k}')
        self.seal(x, d | {'verdict': 'HOLD'})
        self.refused("the verdict is 'HOLD'")
        self.seal(x, d | {'note': ''})
        self.refused('the decision has the fields')

    def test_expired_or_early(self):
        x = self.claim()
        self.sign(x, expires_utc='2026-01-02T00:00:00Z')
        self.refused('the decision has expired')
        for t in ('2026-01-01T01:59:59Z', '2999-01-01T00:00:00Z'):
            self.sign(x, issued_utc=t)
            self.refused('not made between the last run and now')
        self.sign(x)
        self.signers(f'Reviewer valid-before="20200101" {self.key("reviewer")}', f'Author {self.key("author")}')
        self.refused('no valid signature')

    def test_revoked(self):
        x = self.claim()
        self.sign(x)
        for name, text, why in (('revoked_decisions', x['review']['decision_sha256'], 'the decision was revoked'), ('revoked_decisions', 'x', 'is no hash'),
                                ('revoked_keys', self.key('reviewer'), 'no valid signature')):
            with self.subTest(name):
                f = self.trust / name
                old = f.read_text()
                f.write_text(old + text + '\n')
                self.refused(why)
                f.unlink()
                self.refused(f'the trust folder has no {name}')
                f.write_text(old)
        self.check()

    def test_trust_is_not_evidence(self):
        self.sign(self.claim())
        self.trust = self.trust.rename(self.dir / 'trust')
        self.refused('the trust folder is among the artifacts')

    # One proof, one ID

    def test_no_credit_for_likeness(self):
        a, b = self.claim(state='cpu_match'), self.claim(OTHER, 'cpu_match')
        self.check()
        a['proof']['similar_to'] = OTHER
        self.refused('a::one: proof has the fields')
        del a['proof']['similar_to']
        p, q = a['proof'], b['proof']
        for why, change in (
                ('b::two: case is the case of a::one', lambda: q.update(case_sha256=p['case_sha256'], source=p['source'])),
                ('b::two: the selector is that of a::one', lambda: q.update(selector=p['selector'])),
                ('b::two: REFERENCE run is the REFERENCE run of a::one', lambda: q.update(reference_run_sha256=p['reference_run_sha256'])),
                ('b::two: SOURCE_TRACE receipt is', lambda: b['labels'].update({TRACE: a['labels'][TRACE]})),
                ('b::two: falsifier inputs: record is', lambda: q['falsifiers'][0].update(record_sha256=p['falsifiers'][0]['record_sha256'])),
                ('b::two: independent_scalar.* is', lambda: q['provenance'].update({k: p['provenance'][k] for k in pm.PROVENANCE if 'scalar' in k})),
                ('b::two: REFERENCE run: its record is of', lambda: q.update(reference_run_sha256=self.run_of(copy.deepcopy(a), 'REFERENCE', lambda r: r.update(host='h2'))))):
            with self.subTest(why):
                keep = copy.deepcopy(b)
                change()
                self.refused(why)
                b.clear(), b.update(keep)
                q = b['proof']

    def test_build_receipts_are_per_id_and_key(self):
        a = self.claim(state='cpu_match')['proof']['provenance']
        b = self.claim(OTHER, 'cpu_match')['proof']['provenance']
        self.assertEqual(self.check()['cpu_match'], 2)
        for key in sorted(pm.BUILD):
            for other in sorted(pm.BUILD):
                with self.subTest(key=key, other=other), mock.patch.dict(b[other], sha256=a[key]['sha256']):
                    self.refused(f'{OTHER}: {other} is the {key} of {ID}')

    def test_build_receipts_cannot_be_material(self):
        p = self.claim(state='cpu_match')['proof']
        files = [p['source'], p['kernels'][0], p['headers'][0], p['reference'], p['inputs'][0]]
        for key, file in zip(sorted(pm.BUILD), files, strict=True):
            p['provenance'][key]['sha256'] = file['sha256']
        self.refused('is a source, a program or an input')

    def test_build_receipts_and_plain_files_in_both_orders(self):
        # Give the ordinary files distinct bytes so only the other ID can collide.
        def distinct(p):
            for file in (p['kernels'][0], p['headers'][0], p['reference']):
                file['sha256'] = self.file((self.dir / file['sha256']).read_bytes() + b'\n')
            self.x = self.x[:-1] + b'\x01'
            p['inputs'][0]['sha256'] = self.file(self.x)

        for build_id, plain_id in ((ID, OTHER), (OTHER, ID)):
            build = self.claim(build_id, 'cpu_match')['proof']['provenance']
            x = self.claim(plain_id, change=distinct)
            p = x['proof']
            plain = {f['path']: f['sha256'] for f in (p['source'], p['kernels'][0], p['headers'][0], p['reference'])}
            plain['x'] = p['inputs'][0]['sha256']
            for side in ('REFERENCE', CPU, DEVICE, CPU_ROUTE, CUDA_ROUTE):
                h = self.file('distinct program ' + side)
                self.run_of(x, side, lambda r: r.update(producer_sha256=h))
                plain[side + ' run: producer'] = h
            self.sign(x)
            self.assertEqual(self.check()['complete'], 1)
            for key in sorted(pm.BUILD):
                for role, h in plain.items():
                    with self.subTest(build=build_id, key=key, role=role), mock.patch.dict(build[key], sha256=h):
                        if build_id == ID:
                            self.refused(f'{OTHER}: {role} is a receipt of')
                        else:
                            self.refused(f'{OTHER}: {key} is a source, a program or an input')

    def test_one_file_is_one_thing(self):
        x = self.claim(state='cpu_match')
        p = x['proof']
        k = 'actual_mutation_control_receipts'
        for h, why in ((x['labels'][TRACE]['receipt_sha256'], 'is the SOURCE_TRACE receipt'), (p['kernels'][0]['sha256'], 'is a source, a program or an input')):
            p['provenance'][k]['sha256'] = h
            self.refused(f'{k} {why}')
        self.claim(OTHER, 'cpu_match')['proof']['source'] = {'path': 'x', 'sha256': x['labels'][TRACE]['receipt_sha256']}
        p['provenance'][k]['sha256'] = self.file('controls')
        self.refused('b::two: x is a receipt of')

    def test_opened_files(self):
        x = self.claim(state='cpu_match')
        f = self.dir / x['labels'][TRACE]['receipt_sha256']
        f.write_text('other')
        self.refused('SOURCE_TRACE receipt: artifact .* has other bytes')
        self.dir = None
        self.refused('SOURCE_TRACE receipt: a claim needs --artifacts')

    def test_three_captures(self):
        x = self.claim(state='device_match')
        runs = [self.dir / 'runs' / h / 'y' for h in (x['proof']['reference_run_sha256'], x['labels'][CPU]['receipt_sha256'], x['labels'][DEVICE]['receipt_sha256'])]
        self.sign(x)
        for link, why in ((lambda: os.link(runs[0], runs[2]), 'is the file of another capture'), (lambda: runs[2].symlink_to(runs[0]), 'is no file'),
                          (lambda: None, 'is no file'), (lambda: runs[2].write_bytes(self.y[::-1]), 'has other bytes'), (lambda: runs[2].write_bytes(self.y + b'\0'), 'has other bytes')):
            with self.subTest(why):
                runs[2].unlink(missing_ok=True)
                link()
                self.refused(f'capture runs/.*{why}')
        runs[2].unlink()
        runs[2].write_bytes(self.y)
        self.run_of(x, DEVICE, lambda r: r.update(producer_sha256=self.file('program ' + CPU)))
        self.refused('DEVICE_GOLDEN_MATCH run has the program of the HOST_EMULATOR_PASS run')

    # Each part

    def test_each_run(self):
        x = self.claim(state='cpu_match')
        for why, spoil in (
                ('0 passed, 1 skipped', lambda r: r.update(passed=0, skipped=1)), ('exit 101', lambda r: r.update(exit=101)), ('passed, 0 skipped, not one', lambda r: r.update(passed=True)),
                ('of the test', lambda r: r.update(selector='c::three')), ('launches are not', lambda r: r['launches'][0].update(grid=[1, 1, 1])), ('launches are not', lambda r: r.update(launches=[])),
                ('refusals are not', lambda r: r['refusals'][0].update(status_code=3)), ('y has other bytes', lambda r: r['streams'].update(y='0' * 64)),
                ('other streams', lambda r: r['streams'].pop('x')), ('ends before', lambda r: r.update(finished_utc='2025-01-01T00:00:00Z')), ('is of', lambda r: r.update(side=DEVICE)),
                ('no artifact', lambda r: r.update(producer_sha256='0' * 64))):
            with self.subTest(why):
                self.run_of(x, CPU, spoil)
                self.refused(f'{CPU} run.*{why}')
        x = self.claim()
        for side, why, spoil in (('REFERENCE', 'launches no kernel', lambda r: r.update(launches=[])), (CPU_ROUTE, 'a route records no bytes', lambda r: r.update(streams={}))):
            keep = copy.deepcopy(x)
            self.run_of(x, side, spoil)
            self.refused(f'{side} run: .*{why}')
            x.clear(), x.update(keep)

    def test_each_part(self):
        y, arg, f, r = (lambda p: p['outputs'][0]), (lambda p: p['launches'][0]['args']), (lambda p: p['falsifiers'][2]), (lambda p: p['refusals'][0])
        both = lambda c, **v: (c['predicted'].update(v), c['observed'].update(v))
        for why, change in (
                ('inputs is no list', lambda p: p.update(inputs=[])), ('inputs is no list', lambda p: p.update(inputs='n/a: none')), ('kernels is no list', lambda p: p.update(kernels='n/a: none')),
                ('launches is no list', lambda p: p.update(launches=[])), ('not in its source', lambda p: p.update(case_sha256=self.file('fn two() {}'))),
                ('includes inc/k.cuh, which is not listed', lambda p: p.update(headers=[])), ('reference is the kernel', lambda p: p.update(reference=p['headers'][0])),
                ('in no listed kernel file', lambda p: p['launches'][0].update(kernel='k_other')),
                ('a kernel or header is there twice', lambda p: p.update(headers=p['headers'] * 2)), ('there twice|two streams', lambda p: p.update(outputs=p['outputs'] * 2)),
                # Buffers
                ('is no stream name', lambda p: y(p).update(name='../y')), ('y is empty', lambda p: y(p).update(bytes=0)), ('x has not 9 bytes', lambda p: p['inputs'][0].update(bytes=9)),
                ('guard is not two sizes', lambda p: y(p).update(guard=[2])), ('a guard needs a prefill', lambda p: y(p).update(prefill=None)), ('guard is no count', lambda p: y(p).update(guard=[2, -1])),
                ('a scalar is an integer', lambda p: p['cases'][0].update(scalars={'eps': 0.1})),
                ("dtype 'float'", lambda p: y(p).update(dtype='float')), ('other lengths', lambda p: y(p).update(strides=[4, 4])), ('elements end at 10', lambda p: y(p).update(shape=[2])),
                ('nonfinite', lambda p: y(p).update(nonfinite='bits')), ('nonfinite', lambda p: y(p).update(dtype='f32')), ('no pattern in hex', lambda p: y(p).update(prefill='00')),
                ('without a prefill and a guard', lambda p: y(p).update(prefill=None, guard=[0, 0])), ('a guard was written', lambda p: y(p).update(prefill='a6')),
                ('alias of itself', lambda p: y(p).update(alias={'stream': 'y', 'offset': 0})), ('alias is behind x', lambda p: y(p).update(alias={'stream': 'x', 'offset': 8})),
                ('seed is no integer', lambda p: p['cases'][0].update(seed=None)), ('has the ordinal 2', lambda p: p['cases'][1].update(ordinal=2)),
                ('no case has', lambda p: p['cases'][0].update(streams=['x'])),
                # Arguments
                ('points behind x', lambda p: arg(p)[0].update(offset=8)), ('no recorded stream', lambda p: arg(p)[0].update(stream='z')), ('no recorded stream', lambda p: arg(p)[0].update(stream=['x'])),
                ('nor its bits', lambda p: arg(p)[2].update(value='x + 64')), ('nor its bits', lambda p: arg(p)[2].update(value=1 << 32)), ('nor its bits', lambda p: arg(p)[3].update(value=1)),
                ('a pointer is a stream', lambda p: arg(p)[2].update(type='pointer')), ('case 2 is not', lambda p: p['launches'][0].update(case=2)),
                ('argument 0 is no object', lambda p: arg(p).insert(0, 'x')), ('block is not three sizes', lambda p: p['launches'][0].update(block=[64, 1])), ('grid is not three', lambda p: p['launches'][0].update(grid=[0, 1, 1])),
                # Refusals
                ('refusals is no list', lambda p: p.update(refusals=None)), ('there is no case 2', lambda p: r(p).update(case=2)), ('status_code is no integer', lambda p: r(p).update(status_code=None)),
                ("locus 'host'", lambda p: r(p).update(locus='host')), ('something ran', lambda p: r(p).update(launches_after=1)), ('something ran', lambda p: p['launches'][0].update(case=1)),
                ('something ran', lambda p: r(p).update(bytes_written=4)), ('no valid call that ran', lambda p: r(p).update(control=1)), ('intact is no list', lambda p: r(p).update(intact=[])),
                # Falsifiers
                ('break only', lambda p: p['falsifiers'].pop()), ('not caught where', lambda p: f(p)['observed'].update(index=3)), ('is behind y', lambda p: both(f(p), index=8)),
                ('there is no dispatch 1', lambda p: both(p['falsifiers'][1], index=1)), ('good byte 2 of y is not 05', lambda p: both(f(p), expected='05')),
                ('changes nothing', lambda p: both(f(p), mutated='03')), ('predicted after', lambda p: f(p).update(predicted_utc='2026-01-01T02:00:00Z')),
                ('the mutant must fail', lambda p: f(p).update(exit=0)), ('the unchanged run pass', lambda p: f(p).update(control_exit=1)),
                ('no falsifier changes the kernel', lambda p: f(p).update(kind='altered_record')),
                ("kind 'similar'", lambda p: f(p).update(kind='similar')), ("breaks 'speed'", lambda p: f(p).update(breaks='speed')), ('mutated is no byte', lambda p: both(f(p), mutated='4')),
                # Provenance
                ("class 'fine'", lambda p: p['provenance']['actual_mutation_control_receipts'].update({'class': 'fine'})),
                ('not exactly its 12 keys', lambda p: p['provenance'].popitem()), ('is open', lambda p: p['provenance']['actual_mutation_control_receipts'].update({'class': pm.OPEN[0]})),
                ('n/a is not for this', lambda p: p['provenance'].update(dict.fromkeys(pm.DEVICE_ONLY, 'n/a: none')))):
            with self.subTest(why):
                self.claim(state='device_match', change=change)
                self.refused(why)

    def test_each_label(self):
        x = self.claim()
        self.sign(x)
        good = copy.deepcopy(x['labels'])
        for k, l, why in ((CPU, {'state': 'similar', 'receipt_sha256': None}, "'similar' is not not_run"), (CUDA_ROUTE, {'state': 'not_run', 'receipt_sha256': None}, 'is not_run in the state complete'), (DEVICE, {'state': 'fail', 'receipt_sha256': self.file('no')}, 'is fail'),
                          (DEVICE, {'state': 'n/a: slow', 'receipt_sha256': None}, 'n/a is not for this'), (CPU, {'state': 'pass', 'receipt_sha256': None}, 'is no hash'),
                          (CUDA_ROUTE, good[CPU_ROUTE], 'is the ORDINARY_CPU_ROUTE_PASS run'), (COVERAGE, {'state': 'pass', 'receipt_sha256': '0' * 64}, 'has no receipt')):
            with self.subTest(f'{k} {why}'):
                x['labels'] = good | {k: l}
                self.refused(why)

    def test_a_failure_stays(self):
        x = self.m['entries'][0]
        x['state'] = 'failed'
        self.refused('no label says what failed')
        x['labels'][CPU] = {'state': 'fail', 'receipt_sha256': self.file('the first byte differs')}
        self.assertEqual(self.check()['failed'], 1)

    def test_external_pins(self):
        for state in ('device_match', 'complete'):
            self.sign(self.claim(state=state))
            for side in ('emulator', 'consumer'):
                for field in ('commit', 'tree'):
                    with self.subTest(state=state, side=side, field=field):
                        orig = self.target[side][field]
                        self.target[side][field] = 'a' * 40
                        self.refused(f'stale {side} candidate')
                        self.target[side][field] = orig
            for field in ('axis', 'author', 'selector'):
                assignment = self.target['claims'][ID]
                orig, assignment[field] = assignment[field], 'other'
                self.refused(f'{field} differs')
                assignment[field] = orig
            self.assertEqual(self.check()[state], 1)

    def test_identity_registry(self):
        self.sign(self.claim())
        key = self.key('reviewer')
        for principal in ('Author', 'ALIAS', 'Author namespaces="git"', 'Author valid-before="20200101"'):
            self.signers(f'Reviewer {key}', f'{principal} {key}')
            self.refused('another principal shares a key')
        for principal in ('*', 'Reviewer,Author'):
            self.signers(f'{principal} {key}')
            self.refused('unsupported allowed_signers')
        self.signers(f'Reviewer {key}')
        self.refused('unregistered author')

    def test_no_scope_demotion(self):
        x = self.claim()
        x['axis'] = 'abi'
        self.m['roster']['kernel_scopes'] = ['layout']
        self.refused('nonkernel axis with kernels or launches')
        self.target['claims'][ID]['axis'] = 'abi'
        for scope in ('device', 'functional', 'unknown', None):
            with self.assertRaisesRegex(pm.Wrong, 'requires kernel'):
                pm.admission(self.m, self.target, x, scope)

    def test_kernel_evidence(self):
        for why, change in (
                ('is empty', lambda p: p['outputs'][0].update(shape=[0])),
                ('no launch receives', lambda p: p['launches'][0]['args'].pop(1)),
                ('without a prefill', lambda p: p['outputs'][0].update(alias={'stream': 'x', 'offset': 0}, guard=[0, 0], prefill=None)),
                ('case without launch', lambda p: p['cases'].append(dict(p['cases'][0], ordinal=2))),
                ('in no listed kernel', lambda p: p['launches'][0].update(kernel='missing<a::void>')),
                ('in no listed kernel', lambda p: p['kernels'][0].update(sha256=self.file('// void k_sum() {}')))):
            with self.subTest(why):
                self.claim(change=change)
                self.refused(why)
        x = self.claim()
        self.run_of(x, DEVICE, lambda r: r.update(producer_sha256=x['proof']['headers'][0]['sha256']))
        self.refused('producer is source or data')
        self.sign(self.claim(), expires_utc='9999-12-31T23:59:59Z')
        self.refused('lifetime exceeds')

    def test_nine_unobserved_cases(self):
        for shared, why in ((False, 'launched without an output'), (True, 'shared output across launched cases')):
            with self.subTest(shared=shared):
                def change(p):
                    for case in range(2, 11):
                        launch = copy.deepcopy(p['launches'][0])
                        launch['case'] = case
                        if not shared:
                            launch['args'].pop(1)
                        p['cases'].append(dict(p['cases'][0], ordinal=case, streams=['x', 'y'] if shared else ['x']))
                        p['launches'].append(launch)

                self.claim(change=change)
                self.refused(why)

    def paired_cases(self):
        # Identical bytes are valid when the files and destinations are distinct.
        def change(p):
            p['outputs'].append(dict(p['outputs'][0], name='z'))
            p['cases'].append(dict(p['cases'][0], ordinal=2, seed=8, streams=['x', 'z']))
            p['launches'].append(copy.deepcopy(p['launches'][0]))
            launch = copy.deepcopy(p['launches'][0])
            launch['case'] = 2
            launch['args'][1]['stream'] = 'z'
            p['launches'].append(launch)

        x = self.claim(change=change)
        for side in ('REFERENCE', CPU, DEVICE):
            h = self.run_of(x, side, lambda r: r['streams'].update(z=pm.hashed(self.y)))
            (self.dir / 'runs' / h / 'z').write_bytes(self.y)
        return x

    def test_per_case_captures(self):
        x = self.paired_cases()
        self.sign(x)
        self.assertEqual(self.check()['complete'], 1)
        for h in (x['proof']['reference_run_sha256'], x['labels'][CPU]['receipt_sha256'], x['labels'][DEVICE]['receipt_sha256']):
            folder = self.dir / 'runs' / h
            with self.subTest(run=h):
                (folder / 'z').unlink()
                self.refused('capture runs/.*/z is no file')
                os.link(folder / 'y', folder / 'z')
                self.refused('file of another capture')
                (folder / 'z').unlink()
                (folder / 'z').write_bytes(self.y[::-1])
                self.refused('capture runs/.*/z has other bytes')
                (folder / 'z').write_bytes(self.y)
        self.assertEqual(self.check()['complete'], 1)

    def test_per_case_pointer_binding(self):
        p = self.paired_cases()['proof']
        p['launches'][-1]['args'].pop(1)
        self.refused('no launch receives the output in case 2')
        p = self.paired_cases()['proof']
        p['outputs'][0]['alias'] = {'stream': 'x', 'offset': 0}
        for offset in (2, 3):
            p['launches'][-1]['args'][0]['offset'] = offset
            self.refused('shared output pointer')
        p['outputs'][1]['alias'] = {'stream': 'x', 'offset': 0}
        self.refused('overlapping output buffers')

    def test_route_programs(self):
        for route, other in ((CUDA_ROUTE, CPU), (CUDA_ROUTE, 'REFERENCE'), (CPU_ROUTE, DEVICE),
                             (CPU_ROUTE, 'REFERENCE'), (CUDA_ROUTE, CPU_ROUTE)):
            with self.subTest(route=route, other=other):
                x = self.claim()
                self.run_of(x, route, lambda r: r.update(producer_sha256=self.file('program ' + other)))
                self.refused(f'{route} run has the program')
        x = self.claim()
        for route, same_side in ((CPU_ROUTE, CPU), (CUDA_ROUTE, DEVICE)):
            self.run_of(x, route, lambda r: r.update(producer_sha256=self.file('program ' + same_side)))
        self.sign(x)
        self.assertEqual(self.check()['complete'], 1)

    def test_program_roles_across_ids(self):
        self.sign(self.claim())
        for side, other in ((DEVICE, CPU), (CPU, CUDA_ROUTE), ('REFERENCE', CPU_ROUTE), (CUDA_ROUTE, 'REFERENCE')):
            with self.subTest(side=side, other=other):
                x = self.claim(OTHER)
                # Isolate a cross-ID collision. No two programs in this second ID coincide.
                self.run_of(x, other, lambda r: r.update(producer_sha256=self.file('separate program')))
                self.run_of(x, side, lambda r: r.update(producer_sha256=self.file('program ' + other)))
                self.refused(f'{OTHER}: {side} run has the program')

    def test_output_elements(self):
        x = self.claim()
        for where, index, expect in [('x', 0, '01'), ('dispatch', 0, 'a'), ('y', 0, 'a5')]:
            for k in ('predicted', 'observed'):
                x['proof']['falsifiers'][2][k].update(where=where, index=index, expected=expect, mutated='ff')
            self.refused('outside output elements')
        s = dict(x['proof']['outputs'][0], dtype='u8', shape=[2], strides=[3])
        self.assertEqual([i for i in range(8) if pm.element_byte(s, i)], [2, 5])
        with self.assertRaisesRegex(pm.Wrong, 'untouched'):
            pm.check_elements(s, bytes.fromhex('a5a5a50000a5a5a5'), {})
        for dtype, bits in [('f16', '007c'), ('bf16', '807f'), ('f32', '0000c07f'), ('f64', '000000000000f07f')]:
            with self.assertRaisesRegex(pm.Wrong, 'nonfinite'):
                pm.check_elements(dict(s, shape=[1], dtype=dtype, nonfinite='refused'), bytes.fromhex('a5a5'+bits+'a5a5'), {})

    def test_alias_bytes(self):
        s = dict(self.claim()['proof']['outputs'][0], alias={'stream': 'x', 'offset': 1})
        original = b'!' + self.y
        with self.assertRaisesRegex(pm.Wrong, 'untouched'):
            pm.check_elements(s, self.y, {'x': original})
        with self.assertRaisesRegex(pm.Wrong, 'alias guard'):
            pm.check_elements(s, self.y, {'x': bytes(9)})
        pm.check_elements(s, self.y, {'x': original.replace(b'\x03', b'\x04')})

    def test_trust_unavailable(self):
        self.sign(self.claim())
        with self.assertRaisesRegex(pm.Wrong, 'needs --trust'):
            pm.check(self.m, self.ledger, self.dir, target=self.target)
        with mock.patch.object(pm.subprocess, 'run', side_effect=FileNotFoundError()):
            self.refused('ssh-keygen did not run')

    def test_no_overlap(self):
        a = self.claim(state='cpu_match')['proof']
        b = self.claim(OTHER, 'cpu_match')['proof']
        b['source'] = a['source']
        b['case_sha256'] = self.file('fn one() { run() }' + chr(10))
        self.refused('overlaps the source')
        b['selector'] = ID + ' '
        self.refused('selector is that of')

    # The whole list

    def test_the_whole_list(self):
        self.assertEqual(pm.check(self.m, self.ledger)['planned'], 3)
        last = self.m['entries'].pop()
        self.refused('not every ID')
        self.m['entries'].append(last)
        self.ledger = self.ledger.replace(b'"layout"', b'"device"')
        self.refused('the ledger is not the one of the manifest')

    def test_the_head(self):
        for why, change in (('schema', lambda m: m.update(schema='cuda-emulator-proof/1')), ('API and ABI', lambda m: m['emulator'].update(abi=0)), ('is no hash', lambda m: m['consumer'].update(tree='HEAD')),
                            ('not the list of IDs', lambda m: m['roster'].update(count=2)), ('a kernel scope', lambda m: m['roster'].update(kernel_scopes=['devices'])),
                            ("state 'match'", lambda m: m['entries'][0].update(state='match')), ("axis 'timing'", lambda m: m['entries'][0].update(axis='timing')), ('limits is not for planned', lambda m: m['entries'][0].update(limits='x'))):
            with self.subTest(why):
                keep = copy.deepcopy(self.m)
                change(self.m)
                self.refused(why)
                self.m = keep
        for why, ledger in (('has no rows', {'rows': {}}), ('other provenance', {'rows': {ID: {}}, 'proof_requirements': ['x']})):
            self.ledger = json.dumps(ledger).encode()
            self.m['roster']['ledger_sha256'] = pm.hashed(self.ledger)
            self.refused(why)

    def test_nothing_to_decide(self):
        for name, why in (('d', 'there is no d'), (ID, 'nothing to decide in the state planned')):
            with self.assertRaisesRegex(pm.Wrong, why):
                pm.check(self.m, self.ledger, draft=name)

    def test_a_plan_claims_nothing(self):
        x = self.m['entries'][1]
        for k, v, why in (('reason', '', 'reason is empty'), ('next_gate', None, 'next_gate is empty'), ('proof', {}, 'does not claim it'), ('review', {}, 'nothing to decide')):
            with self.subTest(k):
                self.m['entries'][1] = x | {k: v}
                self.refused(f'b::two: .*{why}')
        self.m['entries'][1] = x
        x['labels'][CPU] = {'state': 'pass', 'receipt_sha256': self.file('it ran')}
        self.refused('HOST_EMULATOR_PASS is pass in the state planned')

    def test_json_says_one_thing(self):
        for b, why in ((b'{"a": 1, "a": 2}', 'a field twice'), (b'{"a": NaN}', 'the number NaN'), (b'{', 'is no JSON')):
            with self.assertRaisesRegex(pm.Wrong, why):
                pm.load(b, 'it')


class RemovedTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.git('init', '-q')
        self.write({'CMakeLists.txt': 'add_test(NAME one COMMAND x)\n# add_test(NAME note COMMAND x)\nadd_test(NAME p_${part} COMMAND x)\n', 'tests/one/a.cpp': 'x', 'tests/two/a.cpp': 'x',
                    'tests/two/tests.cmake': 'fixture_tests(NAMES two)\nadd_test(NAME two COMMAND x)\n', 'tests/removed.txt': '# none\n'})

    def git(self, *args):
        subprocess.run(['git', '-C', self.root, '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', '-c', 'commit.gpgsign=false', *args], check=True, capture_output=True)

    def write(self, files):
        for name, text in files.items():
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.unlink() if text is None else p.write_text(text)
        self.git('add', '-A')
        self.git('commit', '-q', '-m', 'x')

    def test_this_tree(self):
        try: removed_tests.git(ROOT, 'rev-parse', '--verify', 'HEAD^1')
        except removed_tests.Wrong:
            if os.environ.get('GITHUB_ACTIONS'): raise
            self.skipTest('no commit before this one')
        self.assertEqual(removed_tests.removed(ROOT), [])

    def test_nothing_gone(self):
        self.write({'tests/three/a.cpp': 'x', 'tests/one/a.cpp': 'y'})
        self.assertEqual(removed_tests.removed(self.root), [])

    def test_moved_to_its_folder(self):
        self.write({'CMakeLists.txt': 'add_test(NAME p_${part} COMMAND x)\n', 'tests/one/tests.cmake': 'add_test(NAME one COMMAND x)\n'})
        self.assertEqual(removed_tests.removed(self.root), [])

    def test_gone(self):
        for files, gone in (({'tests/two/a.cpp': None, 'tests/two/tests.cmake': None}, ['tests/two', 'two']), ({'tests/two/tests.cmake': 'add_test(NAME other COMMAND x)\n'}, ['two']),
                            ({'CMakeLists.txt': 'add_test(NAME one COMMAND x)\n'}, ['p_${part}']), ({'CMakeLists.txt': '# add_test(NAME one COMMAND x)\nadd_test(NAME p_${part} COMMAND x)\n'}, ['one'])):
            with self.subTest(gone):
                self.write(files)
                self.assertEqual([w.split(' is gone')[0] for w in removed_tests.removed(self.root)], gone)
                self.git('reset', '-q', '--hard', 'HEAD^1')

    def test_gone_with_a_reason(self):
        self.write({'tests/two/a.cpp': None, 'tests/two/tests.cmake': None, 'tests/removed.txt': 'tests/two: replaced by one\ntwo: the same\n'})
        self.assertEqual(removed_tests.removed(self.root), [])

    def test_the_list(self):
        self.write({'tests/removed.txt': 'one: still there\n'})
        self.assertEqual(removed_tests.removed(self.root), ['tests/removed.txt has one, which is there'])
        self.write({'tests/removed.txt': 'one\n'})
        self.assertIn('not', removed_tests.removed(self.root)[0])

    def test_a_merge_is_compared_with_main(self):
        self.git('checkout', '-q', '-b', 'pr')
        self.write({'tests/three/a.cpp': 'x'})
        self.git('checkout', '-q', '-')
        self.write({'tests/four/a.cpp': 'x'})
        self.git('merge', '-q', '--no-ff', '-m', 'x', 'pr')
        self.assertEqual(removed_tests.removed(self.root), [])
        self.git('rm', '-q', '-r', 'tests/four')
        self.git('commit', '-q', '--amend', '-m', 'x')
        self.assertEqual(removed_tests.removed(self.root), ['tests/four is gone: put it into tests/removed.txt with a reason'])


if __name__ == '__main__':
    unittest.main()
