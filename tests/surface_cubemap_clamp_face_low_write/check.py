#!/usr/bin/env python3
"""Relocated installed-consumer replay of Cubemap Clamp-mode negative-face writes against the committed GB10 capture."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
NAME = "surface_cubemap_clamp_face_low_write"
MODE = "clamp"
SIDE = "low"
OP = "write"
CASES = ['clamp', 'zero', 'corrupt_guard']
WIDTH = 3
HEIGHT = 3
DEPTH = 6
SEED = [0xF6230000 | (z << 12) | (y << 8) | x for z in range(DEPTH) for y in range(HEIGHT) for x in range(WIDTH)]
STORE = 0xAE230000
PROBES = ("e", "p0", "p1", "p2")
# Expected Clamp cell per probe (edge first). GB10 wraps face indices to 16 bits before the boundary mode.
CELLS = [4, 49, 49, 49]


def parse_kv(line):
    return dict(tok.split("=", 1) for tok in line.split() if "=" in tok)


def run_cmd(cmd):
    return subprocess.run(cmd, check=True, text=True, capture_output=True)


def words(*values):
    return ",".join(f"{v:08x}" for v in values)


def fields(kv):
    return {k: v for k, v in kv.items() if k not in ("case", "cuda_err", "guards_intact")}


def expected_contract(case):
    """CUDA's documented boundary behaviour, checked against the GB10 capture itself."""
    out = {}
    for i, p in enumerate(PROBES):
        legal = p == "e"
        if case == "trap_edge" and not legal:
            continue
        cell = CELLS[i]
        if OP == "read":
            v = SEED[cell] if legal or case == "clamp" else 0
            out[f"{p}_ptr"] = out[f"{p}_val"] = f"{v:08x}"
        else:
            payload = list(SEED)
            if legal or case == "clamp":
                payload[cell] = STORE | i
            out[f"{p}_payload"] = words(*payload)
    return out


def trapped(proc):
    return proc.returncode < 0 and "surface boundary trap" in proc.stderr


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(f"usage: {sys.argv[0]} <build-dir> [config]")
    build_dir = Path(sys.argv[1]).resolve()
    config = sys.argv[2] if len(sys.argv) == 3 else ""

    gb10 = {}
    for line in (ROOT / "gb10_results.txt").read_text().splitlines():
        if line.startswith("case="):
            kv = parse_kv(line)
            gb10[kv["case"]] = kv
    if sorted(gb10) != sorted(c for c in CASES if c != "corrupt_guard"):
        raise SystemExit(f"unexpected GB10 cases: {sorted(gb10)}")
    for case, ref in gb10.items():
        want_err = "700" if case.startswith("trap_") and case != "trap_edge" else "0"
        if ref.get("cuda_err") != want_err:
            raise SystemExit(f"GB10 {case} cuda_err={ref.get('cuda_err')}, expected {want_err}")
        if want_err == "0":
            for k, v in expected_contract(case).items():
                if ref.get(k) != v:
                    raise SystemExit(f"GB10 {case}.{k}={ref.get(k)} differs from the CUDA contract {v}")

    with tempfile.TemporaryDirectory(prefix=NAME + "_") as tmp:
        work = Path(tmp)
        staged, prefix = work / "staged", work / "relocated"
        cmd = ["cmake", "--install", str(build_dir), "--prefix", str(staged)]
        if config:
            cmd += ["--config", config]
        run_cmd(cmd)
        shutil.copytree(staged, prefix)
        shutil.rmtree(staged)
        consumer = work / "consumer-build"
        run_cmd(["cmake", "-S", str(ROOT / "consumer"), "-B", str(consumer),
                 f"-DCMAKE_PREFIX_PATH={prefix}", f"-DCMAKE_BUILD_TYPE={config or 'Release'}"])
        run_cmd(["cmake", "--build", str(consumer)])
        exe = consumer / f"{NAME}_consumer"

        emu = {}
        for case in CASES:
            proc = subprocess.run([str(exe), case], capture_output=True, text=True)
            if case == "corrupt_guard":
                if proc.returncode != 4 or "guard byte corruption detected" not in proc.stderr:
                    raise SystemExit(f"guard control not caught: rc={proc.returncode}")
                continue
            ref = gb10[case]
            if ref["cuda_err"] == "700":
                if not trapped(proc):
                    raise SystemExit(f"{case}: GB10 trapped (700) but emulator rc={proc.returncode}")
                continue
            if proc.returncode != 0:
                raise SystemExit(f"{case}: emulator rc={proc.returncode} {proc.stderr.strip()}")
            kv = parse_kv(proc.stdout)
            if kv.get("guards_intact") != "1":
                raise SystemExit(f"{case}: guards corrupted")
            got, want = fields(kv), fields(ref)
            if got != want:
                bad = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
                raise SystemExit(f"GB10 parity mismatch on {case}: " +
                                 ", ".join(f"{k} emu={got.get(k)} gb10={want.get(k)}" for k in bad))
            emu[case] = got

        # Mutation controls on the comparison itself.
        mutations = 0
        if MODE == "trap":
            for case in ("zero", "clamp"):
                proc = subprocess.run([str(exe), case], capture_output=True, text=True)
                if trapped(proc):
                    raise SystemExit(f"{case} substitution was accepted as a trap")
                mutations += 1
        else:
            other = "clamp" if MODE == "zero" else "zero"
            if emu[other] == fields(gb10[MODE]):
                raise SystemExit(f"{other} substitution not rejected by the {MODE} expectation")
            for key, value in emu[MODE].items():
                if key == "dims" or key.endswith(("_x", "_y", "_face")):
                    continue
                first, rest = value.split(",", 1) if "," in value else (value, None)
                flipped = f"{int(first, 16) ^ 1:08x}" + ("," + rest if rest else "")
                mutated = dict(emu[MODE], **{key: flipped})
                if mutated == fields(gb10[MODE]):
                    raise SystemExit(f"one-bit mutation of {key} not detected")
                mutations += 1

    print(f"PASS: {NAME}: Cubemap Clamp-mode negative-face writes matched GB10 bit for bit over {len(gb10)} cases; "
          f"{mutations} mutation controls and the guard control rejected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
