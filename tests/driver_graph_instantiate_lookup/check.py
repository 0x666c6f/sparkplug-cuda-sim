# SPDX-License-Identifier: Apache-2.0
"""Replay the CUDA Driver graph instantiation ABIs on a relocated install."""
import difflib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def check(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / "stage", work / "relocated package"
        subprocess.run(["cmake", "--install", build, "--config", config, "--prefix", stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob("lib*/libcuda_emulator_sim.a"))
        assert len(archives) == 1, archives
        headers = package / "include/cuda-emulator/include"
        command = [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                   "-I", headers, HERE / "probe.cpp"]
        probe = work / "probe"
        subprocess.run([*command, archives[0], "-pthread", "-o", probe], check=True)
        result = subprocess.run([probe], text=True, capture_output=True, timeout=30)
        if result.returncode or result.stdout != golden:
            difference = "".join(difflib.unified_diff(
                golden.splitlines(True), result.stdout.splitlines(True),
                fromfile="GB10", tofile=config))
            raise AssertionError(f"probe returned {result.returncode}\n{difference}{result.stderr}")

        wrapped = work / "wrapped"
        subprocess.run([*command, HERE / "mutations.cpp", archives[0], "-pthread",
                        "-Wl,--wrap=cuGetProcAddress_v2", "-o", wrapped], check=True)
        env = os.environ.copy()
        env.pop("GRAPH_INSTANTIATE_MUTATION", None)
        assert subprocess.check_output([wrapped], text=True, timeout=30, env=env) == golden
        for mutation, exit_code, changed_row in (
            ("alias-flags", 3, "identity 1 1 0 0 0"),
            ("collapse-legacy", 0, "identity 0 1 0 1 0"),
            ("keep-log", 0, "legacy old-empty 0 1 1 0 97 98"),
        ):
            env["GRAPH_INSTANTIATE_MUTATION"] = mutation
            result = subprocess.run([wrapped], text=True, stdout=subprocess.PIPE,
                                    timeout=30, env=env)
            assert result.returncode == exit_code and changed_row in result.stdout.splitlines()
            assert result.stdout != golden, f"missed mutation {mutation}"
            print(f"Rejected mutation {mutation}")
        print(f"{config} matched {len(golden.splitlines())} GB10 rows")


if __name__ == "__main__":
    check(*sys.argv[1:])
