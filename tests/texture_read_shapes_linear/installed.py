"""installed.py BUILD_DIR [CONFIG], or installed.py --prefix INSTALLED: check.py with an emulator that is installed, moved to another place, and used from there."""
import argparse, os, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def quiet(*command):
    subprocess.run([str(word) for word in command], check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('build', nargs='?', type=Path)
    parser.add_argument('config', nargs='?', default='')
    parser.add_argument('--prefix', type=Path)
    options = parser.parse_args()
    if bool(options.build) == bool(options.prefix):
        parser.error('a build directory or --prefix')
    with tempfile.TemporaryDirectory(prefix='texture-read-shapes-linear-') as tmp:
        work = Path(tmp).resolve()
        package, out = options.prefix and options.prefix.resolve(), work / 'build'
        if not package:
            first, package = work / 'first', work / 'moved' / 'package'
            quiet('cmake', '--install', options.build.resolve(), '--prefix', first, *(['--config', options.config] if options.config else []))
            package.parent.mkdir()
            shutil.move(first, package)
            quiet(sys.executable, '-IB', ROOT / 'tools' / 'check_core.py', '--package', package)
        cache = [f'-DCMAKE_CXX_COMPILER_LAUNCHER={os.environ["SCCACHE"]}'] if os.environ.get('SCCACHE') else []
        quiet('cmake', '-S', HERE / 'consumer', '-B', out, f'-DCMAKE_BUILD_TYPE={options.config or "Release"}', f'-DCMAKE_PREFIX_PATH={package}', *cache)
        quiet('cmake', '--build', out, '--parallel', '2')
        # Every header of the emulator is that of the package.
        used = [Path(word).resolve() for file in (out / 'CMakeFiles' / 'read_shapes_linear_replay.dir').rglob('*.d') for word in file.read_text().replace('\\\n', ' ').split() if word.startswith('/')]
        of_tree, of_package = [p for p in used if ROOT / 'emu' in p.parents], [p for p in used if package in p.parents]
        if of_tree or not any(p.name == 'cuda_runtime.h' for p in of_package):
            sys.exit(f'not built as it should be: {len(used)} files, {len(of_tree)} of the source tree, {len(of_package)} of the package')
        done = subprocess.run([sys.executable, '-IB', str(HERE / 'check.py'), str(out / 'read_shapes_linear_replay')])
    if done.returncode:
        sys.exit(done.returncode)
    print('on a moved package')


if __name__ == '__main__':
    main()
