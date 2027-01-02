# SPDX-License-Identifier: Apache-2.0
"""Replay Driver and Runtime PCI identity queries from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(keep_old_alias=False, discard_short_output=False, collapse_errors=False):
    rows = ["before-init 3 0 3 -77"]
    matches = (
        "canonical", "lowercase", "without-function", "without-domain",
        "without-function-short-fields", "full-short-fields", "oversize-domain",
        "oversize-bus", "out-of-range-device", "out-of-range-function", "without-both",
        "zero-domain", "wrong-domain", "wrong-bus", "wrong-device", "wrong-function",
        "trailing-junk", "empty", "null-input", "null-output",
    )
    present = {"canonical", "lowercase", "without-function",
               "without-function-short-fields", "full-short-fields"}
    malformed = {"without-both", "trailing-junk", "empty", "null-input", "null-output"}
    if keep_old_alias:
        present.update({"without-domain", "zero-domain"})
    for name in matches:
        status = 0 if name in present else 1 if name in malformed else 101
        if collapse_errors and name in {"without-both", "trailing-junk", "empty"}:
            status = 101
        output = 0 if status == 0 else -77
        rows.append(f"lookup {name} {status} {output} {status} {output}")

    cases = [(length, 0, False) for length in (0, 1, 4, 11, 12, 13, 18)]
    cases += [(18, 99, False), (1, 99, False), (18, 0, True)]
    identifier = b"000F:01:00.0"
    for length, device, null_output in cases:
        written = b""
        if null_output or length == 0:
            status = 1
        elif device != 0:
            status = 101
        else:
            status = 0 if length > len(identifier) else 1
            if status == 0 or not discard_short_output:
                written = identifier[:length - 1] + bytes(1)
        out = written.ljust(18, b"!").hex()
        rows.append(f"format {length} {device} {int(null_output)} {status} {out} {status} {out}")
    return rows + ["current 0", "lookup with-context 0 0 0 0", "context-kept 1"]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ("keep_old_alias", "discard_short_output", "collapse_errors"):
        assert golden != expected(**{fault: True}), fault
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / "staging", work / "relocated package"
        subprocess.run(["cmake", "--install", build, "--config", config, "--prefix", stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob("lib*/libcuda_emulator_sim.a"))
        assert len(archives) == 1, archives
        executable = work / "probe"
        subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-I", package / "include/cuda-emulator/include",
                        HERE / "probe.cpp", archives[0], "-pthread", "-o", executable], check=True)
        run = subprocess.run([executable], check=True, capture_output=True, text=True, timeout=30)
        assert not run.stderr, run.stderr
        assert run.stdout.splitlines() == golden, (run.stdout, golden)
    print(f"{config}: {len(golden)} GB10 rows; three wrong PCI rules rejected")


if __name__ == "__main__":
    main(*sys.argv[1:])
