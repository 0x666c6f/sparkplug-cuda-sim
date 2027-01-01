#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify default cuda_fp8.h visibility of make_double4_32a (and companion make_double*
factories) against the frozen 256-word GB10 sm_121a capture while preserving default
vector layouts, opt-in CUDA_EMU_ENABLE_VECTORS mode, include order, and relocated install."""

import hashlib
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
EXPECTED_SHA256 = "761896bc45c00d91847fc0311328d60ede0f2fef82ce73255732889d573b8b47"


def run(cmd, cwd=None, check=True):
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    if check and p.returncode != 0:
        sys.stderr.write(f"CMD FAILED ({p.returncode}): {cmd}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}\n")
        raise SystemExit(p.returncode)
    return p


def load_golden() -> bytes:
    words = []
    for line in (HERE / "gb10_words.txt").read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        words.append(int(s, 16))
    assert len(words) == 256, f"expected 256 words, got {len(words)}"
    raw = struct.pack("<256I", *words)
    got_sha = hashlib.sha256(raw).hexdigest()
    assert got_sha == EXPECTED_SHA256, f"golden sha256 mismatch: {got_sha} != {EXPECTED_SHA256}"
    return raw


def compare_stream(got: bytes, expected: bytes, label: str) -> None:
    if len(got) != len(expected):
        raise ValueError(f"{label}: length mismatch ({len(got)} vs {len(expected)})")
    if got != expected:
        for i in range(0, len(got), 4):
            if got[i : i + 4] != expected[i : i + 4]:
                gw = struct.unpack("<I", got[i : i + 4])[0]
                ew = struct.unpack("<I", expected[i : i + 4])[0]
                raise ValueError(f"{label}: word {i // 4} mismatch (got 0x{gw:08x}, expected 0x{ew:08x})")


def main() -> int:
    if len(sys.argv) < 5:
        sys.exit(f"usage: {sys.argv[0]} <cxx> <cmake> <build_dir> <config>")
    cxx, cmake, build_dir, config = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    golden = load_golden()
    repo_str = str(REPO.resolve())

    # 1. Negative control: swapping upper two lane bytes in word 0 must be rejected.
    mutated = bytearray(golden)
    mutated[2], mutated[3] = mutated[3], mutated[2]
    try:
        compare_stream(bytes(mutated), golden, "swapped_lane_control")
    except ValueError:
        pass
    else:
        sys.exit("FAIL: swapped upper lane bytes control was not rejected")

    with tempfile.TemporaryDirectory(prefix="sf-vec-factory-") as td:
        tmp = Path(td)
        prefix = tmp / "install"
        run([cmake, "--install", build_dir, "--prefix", prefix])
        inc_root = prefix / "include" / "cuda-emulator"
        inc_flags = ["-I", str(inc_root), "-I", str(inc_root / "include")]

        # 2. Standalone relocated find_package(cuda_emulator CONFIG REQUIRED) consumer in both modes.
        consumer_src = tmp / "consumer"
        consumer_src.mkdir()
        (consumer_src / "probe.cpp").write_text((HERE / "probe.cu").read_text())
        (consumer_src / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.16)\n"
            "project(sf_vec_factory_consumer LANGUAGES CXX)\n"
            "find_package(cuda_emulator REQUIRED CONFIG)\n"
            "add_executable(probe_default probe.cpp)\n"
            "target_link_libraries(probe_default PRIVATE cuda_emulator::cuda_emulator)\n"
            "set_target_properties(probe_default PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)\n"
            "add_executable(probe_vectors probe.cpp)\n"
            "target_link_libraries(probe_vectors PRIVATE cuda_emulator::cuda_emulator)\n"
            "target_compile_definitions(probe_vectors PRIVATE CUDA_EMU_ENABLE_VECTORS)\n"
            "set_target_properties(probe_vectors PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)\n"
        )
        consumer_bld = tmp / "consumer-build"
        run([
            cmake, "-S", consumer_src, "-B", consumer_bld,
            f"-DCMAKE_BUILD_TYPE={config or 'Release'}",
            f"-DCMAKE_CXX_COMPILER={cxx}",
            f"-DCMAKE_PREFIX_PATH={prefix}",
        ])
        run([cmake, "--build", consumer_bld, "-j"])

        for name in ("probe_default", "probe_vectors"):
            exe = consumer_bld / name
            p = subprocess.run([str(exe)], capture_output=True)
            if p.returncode != 0:
                sys.exit(f"FAIL {name}: exit {p.returncode}\n{p.stderr.decode(errors='replace')}")
            compare_stream(p.stdout, golden, name)

            # Verify zero source-tree header leaks from relocated install.
            extra = ["-DCUDA_EMU_ENABLE_VECTORS"] if name == "probe_vectors" else []
            hdr = run([cxx, "-std=c++17", "-fsyntax-only", "-H", *inc_flags, *extra, consumer_src / "probe.cpp"]).stderr
            leaks = sum(1 for line in hdr.splitlines() if line.startswith(".") and repo_str in line)
            if leaks != 0:
                sys.exit(f"FAIL {name}: {leaks} source-tree header leaks")

        # 3. Verify vector layouts, ABI preservation, and companion make_double* factories in default & opt-in modes.
        abi_src = tmp / "abi_check.cpp"
        abi_src.write_text(
            "#include <cuda_fp4.h>\n"
            "#include <cuda_fp6.h>\n"
            "#include <cuda_fp8.h>\n"
            "#ifdef CUDA_EMU_ENABLE_VECTORS\n"
            "static_assert(alignof(uint2) == 8 && alignof(float2) == 8);\n"
            "#else\n"
            "static_assert(alignof(uint2) == 4 && alignof(float2) == 4);\n"
            "#endif\n"
            "static_assert(alignof(double2) == 16 && sizeof(double2) == 16);\n"
            "static_assert(alignof(double4) == 16 && sizeof(double4) == 32);\n"
            "static_assert(alignof(double4_16a) == 16 && sizeof(double4_16a) == 32);\n"
            "static_assert(alignof(double4_32a) == 32 && sizeof(double4_32a) == 32);\n"
            "int main() {\n"
            "  auto d2 = make_double2(1.0, 2.0);\n"
            "  auto d4 = make_double4(1.0, 2.0, 3.0, 4.0);\n"
            "  auto d4_16 = make_double4_16a(1.0, 2.0, 3.0, 4.0);\n"
            "  auto d4_32 = make_double4_32a(1.0, 2.0, 3.0, 4.0);\n"
            "  return (d2.x + d4.w + d4_16.z + d4_32.y) == 10.0 ? 0 : 1;\n"
            "}\n"
        )
        for label, extra in (("abi_default", []), ("abi_vectors", ["-DCUDA_EMU_ENABLE_VECTORS"])):
            exe = tmp / label
            run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-D__NV_NO_VECTOR_DEPRECATION_DIAG",
                 *inc_flags, *extra, abi_src, "-o", exe])
            run([exe])

        # 4. Include-order preservation:
        #    (a) vector_functions.h BEFORE cuda_fp8.h compiles cleanly & matches GB10 golden.
        order_ok = tmp / "order_ok.cpp"
        order_ok.write_text("#include <vector_functions.h>\n" + (HERE / "probe.cu").read_text())
        exe_ok = tmp / "order_ok"
        run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", *inc_flags, order_ok, "-o", exe_ok])
        p_ok = subprocess.run([str(exe_ok)], capture_output=True)
        if p_ok.returncode != 0:
            sys.exit(f"FAIL order_ok: rc={p_ok.returncode}")
        compare_stream(p_ok.stdout, golden, "vector_functions_before_cuda_fp8")

        #    (b) cuda_fp8.h BEFORE vector_types.h or vector_functions.h in default mode MUST still error.
        for hdr_name in ("vector_types.h", "vector_functions.h"):
            bad = tmp / f"bad_{hdr_name}.cpp"
            bad.write_text(f"#include <cuda_fp8.h>\n#include <{hdr_name}>\nint main() {{ return 0; }}\n")
            p_bad = run([cxx, "-std=c++17", "-fsyntax-only", *inc_flags, bad], check=False)
            if p_bad.returncode == 0 or "define CUDA_EMU_ENABLE_VECTORS for the whole build" not in p_bad.stderr:
                sys.exit(
                    f"FAIL include-order guard ({hdr_name}): expected ABI guard error, "
                    f"got rc={p_bad.returncode}\n{p_bad.stderr}"
                )

    print(
        f"PASS: 256/256 GB10 words exact (sha256={EXPECTED_SHA256[:16]}...) in relocated default & "
        f"CUDA_EMU_ENABLE_VECTORS modes, vector layouts & include-order guards preserved, swapped-lane control caught"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
