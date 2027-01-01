"""Which registered tests compare each file of GB10 answers: measured, not read from names.

    python3 tools/coverage_bindings.py BUILD [--jobs N]

BUILD is a configured and built tree of this checkout (Release, CUDA_EMULATOR_FIXTURES=ON). For each file of GB10 answers
(tests/*/gb10*.txt|json, tests/*/golden*.txt|json, and the answers: of coverage/claims), every registered test that runs its
folder (tools/coverage.py, registered()) is run once as it is, and once with every value of the file changed (outside comments). The tests that
pass the first time and fail the second compare the file (executables that the tests start are built again after the
change and after the file is put back, for answers compiled into them); they are written to coverage/bindings.tsv as FILE<TAB>TESTS, or
'-' when none does. The file is put back byte for byte after each run. tools/coverage.py gives a file GB10 credit only
through bound tests that are still registered and still run its folder."""
import argparse, concurrent.futures as cf, hashlib, json, os, re, shutil, subprocess, sys, tempfile
import signal
import xml.etree.ElementTree as ET
PENDING = {}   # files changed right now, with their bytes
import threading
BUILDING = threading.Lock()
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import coverage  # noqa: E402


def answers(root):
    found = {str(p.relative_to(root)) for p in (root / 'tests').rglob('*') if p.is_file() and not p.is_symlink() and coverage.ANSWERS.match(p.name)}
    for c in sorted((root / 'coverage/claims').glob('*.txt')):
        h = dict(m.groups() for l in c.read_text().splitlines() if (m := re.match(r'(fixture|answers): (.+)$', l)))
        if 'answers' in h: found.add(f"{h['fixture']}/{h['answers']}")
    return sorted(found)


def changed(data):
    """Every value changed, so that a test that reads any part of the file sees it: the last character of every hex run of
    8 or more and of every 0x literal, else every digit; lines that are only comments stay as they are."""
    flip = lambda m: m[0][:-1] + (b'1' if m[0][-1:] == b'0' else b'0')
    out, hit = [], False
    for line in data.split(b'\n'):
        if re.match(rb'\s*(//|#|/\*|\*|<!--)', line): out.append(line); continue
        new = re.sub(rb'(?<![0-9A-Za-z_])(0x[0-9a-fA-F]+|[0-9a-f]{8,})(?![0-9A-Za-z_])', flip, line)
        hit |= new != line; out.append(new)
    if not hit:
        out = [l if re.match(rb'\s*(//|#|/\*|\*|<!--)', l) else re.sub(rb'\d', lambda m: b'1' if m[0] == b'0' else b'0', l) for l in data.split(b'\n')]
    new = b'\n'.join(out)
    return None if new == data else new


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('build', type=Path); p.add_argument('--jobs', type=int, default=4); p.add_argument('--ctest-jobs', type=int, default=4); p.add_argument('--root', type=Path, default=ROOT); p.add_argument('--only', nargs='*', help='measure these files again and keep the other lines of bindings.tsv')
    a = p.parse_args()
    folders, _ = coverage.registered(a.root)
    run_by = defaultdict(set)
    for n, fs in folders.items():
        for x in fs: run_by[x].add(n)
    def passed(names, tag):
        """The names that pass, of one parallel ctest run of exactly these tests (its JUnit file says each one's result)."""
        if not names: return set()
        j = Path(tempfile.mkdtemp(prefix='bindings-')) / f'{tag}.xml'
        rx = '^(' + '|'.join(re.escape(n) for n in names) + ')$'
        subprocess.run(['ctest', '--test-dir', str(a.build), '-R', rx, '-j', str(a.ctest_jobs), '--timeout', '900', '-Q', '--output-junit', str(j)], capture_output=True)
        try:
            cases = ET.parse(j).getroot().iter('testcase')
            return {c.get('name') for c in cases if c.get('status') == 'run' and c.find('failure') is None and c.find('skipped') is None}
        except (OSError, ET.ParseError):
            return set()
        finally:
            shutil.rmtree(j.parent, ignore_errors=True)
    rep = a.build / '.cmake/api/v1/reply'   # the executables each test starts, to build again after a change of a compiled-in file
    target_of = {}
    if rep.is_dir():
        idx = json.loads(sorted(rep.glob('index-*.json'))[-1].read_text())
        cm = json.loads((rep / next(o['jsonFile'] for o in idx['objects'] if o['kind'] == 'codemodel')).read_text())
        for cfg in cm['configurations']:
            for t in cfg['targets']:
                for x in json.loads((rep / t['jsonFile']).read_text()).get('artifacts', []):
                    target_of[os.path.normpath(os.path.join(a.build, x['path']))] = t['name']
    commands = {t['name']: t.get('command') or [] for t in json.loads(subprocess.run(['ctest', '--test-dir', str(a.build), '--show-only=json-v1'], capture_output=True, text=True).stdout)['tests']}
    def rebuild(names):
      with BUILDING:   # one build at a time in the shared build folder; the runs stay parallel
        targets = sorted({target_of[os.path.normpath(c)] for n in names for c in commands.get(n, []) if isinstance(c, str) and os.path.normpath(c) in target_of})
        if targets and subprocess.run(['cmake', '--build', str(a.build), '--target', *targets], capture_output=True).returncode: return False
        return True
    def one(rel):
        f = a.root / rel; orig = f.read_bytes(); h = hashlib.sha256(orig).digest()
        cand = sorted(passed(sorted(run_by['/'.join(rel.split('/')[:2])]), 'as-it-is'))
        bad = changed(orig)
        if bad is None: return rel, []
        try:
            PENDING[rel] = orig
            f.write_bytes(bad)
            if not rebuild(cand): return rel, []   # it does not build with the change: no evidence of a comparison, so no credit
            still = passed(cand, 'changed')
            return rel, [n for n in cand if n not in still]
        finally:
            f.write_bytes(orig); PENDING.pop(rel, None)
            if not rebuild(cand): sys.exit(f'{rel}: the build does not come back after the file was put back')
            if hashlib.sha256(f.read_bytes()).digest() != h: sys.exit(f'{rel} was not put back')
    def put_back(signum, frame):   # a stop in the middle of a run must not leave a changed file
        for rel, data in list(PENDING.items()): (a.root / rel).write_bytes(data)
        sys.exit(f'stopped by signal {signum}; {len(PENDING)} file(s) put back')
    signal.signal(signal.SIGTERM, put_back); signal.signal(signal.SIGINT, put_back)
    by_folder = defaultdict(list)
    for r in answers(a.root):
        if a.only is None or r in a.only: by_folder['/'.join(r.split('/')[:2])].append(r)
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        rows = sorted(x for part in ex.map(lambda fs: [one(r) for r in fs], by_folder.values()) for x in part)
    if a.only is not None:   # keep the measured lines of the other files that still exist
        f = a.root / 'coverage/bindings.tsv'; mine = {r for r, _ in rows}
        old = [l.split('\t') for l in (f.read_text().splitlines() if f.exists() else [])]
        rows = sorted(rows + [(r, [] if n == '-' else n.split(',')) for r, n in old if r not in mine and r in set(answers(a.root))])
    (a.root / 'coverage/bindings.tsv').write_text(''.join(f"{r}\t{','.join(n) or '-'}\n" for r, n in rows))
    print(len(rows), 'files,', sum(bool(n) for _, n in rows), 'compared by a registered test')


if __name__ == '__main__':
    sys.exit(main())
