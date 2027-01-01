# SPDX-License-Identifier: Apache-2.0
"""Build and check the device-assertion probe in source or relocated install.

check.py replay FOLDER CXX LIBRARY
check.py faults FOLDER CXX LIBRARY
check.py installed FOLDER CXX BUILD CONFIG
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FLAGS = ["-std=c++17", "-pthread", "-O0", "-g"]
FAULT_LINES = [
    "basic launch=0 peek=0 sync=710 get=710 after=0",
    "stream launch=0 peek=0 sync=710 get=710 after=0",
    "multi launch=0 peek=0 sync=710 get=710 after=0",
    "grid launch=0 peek=0 sync=710 get=710 after=0",
]
PASS_LINES = [
    "basic launch=0 peek=0 sync=0 get=0 after=0",
    "stream launch=0 peek=0 sync=0 get=0 after=0",
    "multi launch=0 peek=0 sync=0 get=0 after=0",
    "grid launch=0 peek=0 sync=0 get=0 after=0",
]
DIAGNOSTIC = re.compile(
    r"block: \[\d+,\d+,\d+\], thread: \[\d+,\d+,\d+\] "
    r"Assertion `[^`]+` failed\."
)


def check_host_assert_link(cxx, core, work):
    source = work / "host_assert.cpp"
    source.write_text(
        "#include <cassert>\n"
        "thread_local emu::Block emu::B;\n"
        "int main(int argc, char**) { assert(argc == 1); }\n"
    )
    exe = work / "host_assert"
    subprocess.run([cxx, *FLAGS, f"-I{core}", f"-I{core / 'include'}",
                    "-include", "nvcc.h", str(source), "-o", str(exe)], check=True, timeout=90)
    subprocess.run([str(exe)], check=True, timeout=30)
    print("host assert links without the emulator archive")


def build_and_run(folder, cxx, core, library, work, name, *defines):
    exe = work / name
    command = [cxx, *FLAGS, *defines, f"-I{core}", f"-I{core / 'include'}",
               "-include", "nvcc.h", folder / "probe.cpp", library,
               "-ldl", "-latomic", "-o", exe]
    built = subprocess.run([str(part) for part in command], capture_output=True, text=True, timeout=180)
    if built.returncode:
        raise AssertionError(f"{name}: compile failed\n{built.stderr[-2000:]}")
    return subprocess.run([str(exe)], capture_output=True, text=True, timeout=90)


# program.cu ran on a GB10 (GPU gate 2663, two identical runs): gb10.txt is its output with its exit status, gb10.err its stderr.
# Not compared, with the owner of each in the README: cudaMalloc, cudaMemcpy and cudaStreamCreate after the assert (710 on a GB10,
# the runtime core of lane 6), and everything after cudaDeviceReset, where that GB10 gave 46 and the emulator has a fresh device.
NOT_COMPARED = ("malloc after:", "memcpy after:", "stream create after:", "malloc after reset", "passing launch after reset",
                "sync after reset", "out ")


def gb10_run(cxx, core, library, work, *defines):
    """Build the unchanged GB10 program as `program.cu`, as nvcc did, and run it."""
    here = work / ("gb10" + "".join(d.strip("-") for d in defines))
    here.mkdir()
    (here / "program.cu").write_bytes((Path(__file__).resolve().parent / "program.cu").read_bytes())
    command = [cxx, *FLAGS, *defines, f"-I{core}", f"-I{core / 'include'}", "-include", "nvcc.h", "-include", "last_error.h",
               "-include", "launch_ex.h", "-x", "c++", "program.cu", "-x", "none", library, "-ldl", "-latomic", "-o", "program"]
    built = subprocess.run([str(part) for part in command], cwd=here, capture_output=True, text=True, timeout=180)
    if built.returncode:
        raise AssertionError(f"program.cu: compile failed\n{built.stderr[-2000:]}")
    run = subprocess.run(["./program"], cwd=here, capture_output=True, text=True, timeout=90)
    return run.stdout + f"exit {run.returncode}\n", run.stderr


def compared(text):
    return [line for line in text.splitlines() if not line.startswith(NOT_COMPARED)]


def gb10_matches(cxx, core, library, work):
    folder = Path(__file__).resolve().parent
    out, err = gb10_run(cxx, core, library, work)
    want_out, want_err = (folder / "gb10.txt").read_text(), (folder / "gb10.err").read_text()
    if compared(out) != compared(want_out) or err != want_err:
        raise AssertionError("program.cu differs from the GB10\n--- GB10\n" + want_out + want_err + "--- emulator\n" + out + err)
    wrong_out, wrong_err = gb10_run(cxx, core, library, work, "-DNDEBUG")  # no assert: the control must differ
    if compared(wrong_out) == compared(want_out) or wrong_err == want_err:
        raise AssertionError("program.cu -DNDEBUG was not detected")
    print(f"program.cu: {len(compared(want_out))} GB10 lines and the diagnostic matched; -DNDEBUG differs")


def lines(result):
    return result.stdout.strip().splitlines()


def fault_result(result, quiet=False):
    """Whether the run has the GB10 diagnostic and sticky cudaErrorAssert."""
    okay = result.returncode == 0 and lines(result) == FAULT_LINES
    diagnostics = DIAGNOSTIC.findall(result.stderr)
    okay = okay and len(diagnostics) == 4
    if not okay and not quiet:
        print(result.stdout, end="")
        print(result.stderr[-2000:], end="", file=sys.stderr)
        print(f"return code {result.returncode}; expected four 710 results and diagnostics", file=sys.stderr)
    return okay


def pass_result(result, quiet=False):
    okay = result.returncode == 0 and lines(result) == PASS_LINES and not result.stderr
    if not okay and not quiet:
        print(result.stdout, end="")
        print(result.stderr[-2000:], end="", file=sys.stderr)
        print(f"return code {result.returncode}; expected the passing control", file=sys.stderr)
    return okay


def source_run(folder, cxx, library, work, name, *defines):
    return build_and_run(folder, cxx, ROOT / "emu", library, work, name, *defines)


def installed_run(folder, cxx, build, config, work):
    staging = work / "staging"
    prefix = work / "relocated"
    subprocess.run(["cmake", "--install", str(build), "--config", config,
                    "--prefix", str(staging)], check=True, timeout=300,
                   stdout=subprocess.DEVNULL)
    staging.rename(prefix)
    subprocess.run([sys.executable, "-IB", str(ROOT / "tools/check_core.py"),
                    "--package", str(prefix)], check=True, timeout=120)
    archives = list(prefix.rglob("libcuda_emulator_sim.a"))
    if len(archives) != 1:
        raise AssertionError(f"expected one installed simulator, got {archives}")
    core = prefix / "include/cuda-emulator"
    check_host_assert_link(cxx, core, work)
    normal = build_and_run(folder, cxx, core, archives[0], work, "installed", )
    passing = build_and_run(folder, cxx, core, archives[0], work, "installed-passing", "-DPASSING")
    if not fault_result(normal) or not pass_result(passing):
        raise AssertionError("installed assertion behavior differs")
    gb10_matches(cxx, core, archives[0], work)
    print("installed: GB10-style diagnostics, sticky 710, and passing control passed")


def main():
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    mode, folder, cxx = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3]
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        if mode == "installed":
            if len(sys.argv) != 6:
                raise SystemExit(__doc__)
            installed_run(folder, cxx, Path(sys.argv[4]), sys.argv[5], work)
            return
        if len(sys.argv) != 5:
            raise SystemExit(__doc__)
        library = Path(sys.argv[4]).resolve()
        if mode == "replay":
            check_host_assert_link(cxx, ROOT / "emu", work)
            normal = source_run(folder, cxx, library, work, "normal")
            passing = source_run(folder, cxx, library, work, "passing", "-DPASSING")
            if not fault_result(normal) or not pass_result(passing):
                raise AssertionError("source assertion behavior differs")
            gb10_matches(cxx, ROOT / "emu", library, work)
            print("source: GB10-style diagnostics, sticky 710, and passing control passed")
        elif mode == "faults":
            folder_out = (Path(__file__).resolve().parent / "gb10.txt").read_text()
            wrong_out, _ = gb10_run(cxx, ROOT / "emu", library, work, "-DNDEBUG")
            if compared(wrong_out) == compared(folder_out):
                raise AssertionError("program.cu -DNDEBUG was not caught")
            print("program.cu -DNDEBUG: mutation caught")
            for flag in ("NDEBUG", "PASSING"):
                define = "-DNDEBUG" if flag == "NDEBUG" else "-DPASSING"
                result = source_run(folder, cxx, library, work, flag, define)
                # Both mutations remove the failing assertion.  The probe must
                # still run cleanly, and the fault checker must reject it.
                if not pass_result(result, quiet=True) or fault_result(result, quiet=True):
                    raise AssertionError(f"-{flag} was not caught")
                print(f"-{flag}: mutation caught")
        else:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
