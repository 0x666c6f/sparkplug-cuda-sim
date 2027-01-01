# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py COMPILER BUILD CONFIG   BUILD: a build of the emulator, which is installed to a place of its own and moved
python3 -IB check.py judge FILE              what a device gave for mode 0

cp.async beside other data, up to the last byte and over it, against a rule and the digest of a GB10."""
import array, concurrent.futures, hashlib, os, pathlib, re, resource, shutil, signal, struct, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parents[1]; TOOL = ROOT / "tools/inline_ptx.py"; THREADS, WORDS = 64, 266
GB10 = "f1c0614e38811d5eff4108261c9fe896b828bbb2586472c6043577664ec5573d"  # CUDA 13.5, sm_121, in both memories
ORDERS = ("legacy", "ascending", "descending", "interleaved:3"); UNTOUCHED = struct.pack("<2I", 0xC0DE0000 + 264, 0xC0DE0000 + 265)
# mode: the first byte of the conflict and the two lanes
BESIDE = {1: ("into the neighbor", 16 + 16 * 64 + 8, (37, 22)), 2: ("two lanes into one row", 16 + 16 * 20 + 12, (37, 20)), 3: ("a copy over the end", 0, ()), 4: ("ldmatrix over the end", 0, ()), 5: ("stmatrix over the end", 0, ())}
FAULTS = {"the end of a variable is not looked at": ("cuda_emu.cpp", "      if (n > v.size - (at - v.at)) {", "      if (false) {"), "only the start is held to the end": ("cuda_emu.h", "q + n > B.sm + B.sm_size", "q > B.sm + B.sm_size"), "a byte more is filled": ("cuda_emu.cpp", "    memset(to, 0xA5, n);", "    memset(to, 0xA5, n + 1);"),
          "zeros over the whole copy": ("cuda_emu.cpp", "  issue((uint8_t*)dst + from_source, zeros, bytes - from_source);\n  issue(dst, src, from_source);", "  issue(dst, src, from_source);\n  issue(dst, zeros, from_source < bytes ? bytes : 0);"),
          "a copy comes a byte late": ("cuda_emu.h", "      memcpy(c.dst, c.src, c.bytes);", "      memcpy((char*)c.dst + 1, c.src, c.bytes);")}


def rule():
    x, source = 7, b""
    for _ in range(4 * THREADS): x = (x * 1664525 + 1013904223) & 0xFFFFFFFF; source += struct.pack("<I", x ^ x >> 15)
    b = bytearray(array.array("I", [0xC0DE0000 + i for i in range(WORDS)]).tobytes())
    def put(at, size, data): b[at:at + size] = data.ljust(size, b"\0")
    for t in range(THREADS):
        row, s = 16 + 16 * t, source[16 * t:16 * t + 16]
        if t % 5 == 0: put(row, 16, s)
        if t % 5 == 1: put(row + 8 * (t % 2), 8, s[:8])
        if t % 5 == 2: put(row + 4 * (t % 4), 4, s[4:8])
        if t % 5 == 3: put(row, 8, s[:3]); put(row + 12, 4, s[8:9])
        if t == 9: put(16 * 66, 8, s[:8])
    return bytes(b)


def main():
    want = rule(); bad = []
    if sys.argv[1] == "judge": sys.exit(None if pathlib.Path(sys.argv[2]).read_bytes() == want else "other words")
    cxx, build, config = sys.argv[1:4]
    def say(name, ok, text): print(f"{name}: {text}{'' if ok else '   NOT AS EXPECTED'}", flush=True); bad.extend([] if ok else [name])
    def run(*c):
        p = subprocess.run([str(x) for x in c], capture_output=True, text=True)
        if p.returncode: raise SystemExit(f"{' '.join(map(str, c))}\n{p.stdout[-1500:]}{p.stderr[-1500:]}")
        return p.stdout
    say("the rule", hashlib.sha256(want).hexdigest() == GB10, f"{len(want):,} bytes of the GB10")
    with tempfile.TemporaryDirectory(prefix="copy-neighbors-") as folder, concurrent.futures.ThreadPoolExecutor(4) as pool:
        work = pathlib.Path(folder); run("cmake", "--install", pathlib.Path(build).resolve(), "--config", config, "--prefix", work / "first"); moved = work / "moved"; (work / "first").rename(moved)
        lib = {k: next(moved.rglob(f"libcuda_emulator_{k}.a")) for k in ("sim", "races")}; common = [cxx, "-std=c++17", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread"]
        def program(number, races=True, level="-O2", fault=None, source="main.cu", link=()):
            inside, first, out = moved / "include/cuda-emulator", [], work / f"p{number}"; out.mkdir()
            if fault:  # in a copy of the core, whose scheduler goes in front of the one in the library
                file, old, new = fault; inside = out / "emu"; shutil.copytree(ROOT / "emu", inside); text = (inside / file).read_text()
                if text.count(old) != 1: raise SystemExit(f"{text.count(old)} places for a fault: {old}")
                (inside / file).write_text(text.replace(old, new)); run(*common, "-O0", f"-I{inside}", f"-I{inside}/include", "-c", inside / "cuda_emu.cpp", "-o", out / "in.o"); first = [out / "in.o"]
            check = ["-DCUDA_EMU_SHARED_RACES", "-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset"] if races else ["-fPIC"] if source == "library.cu" else ["-fno-pie"] if "-no-pie" in link else []
            flags = [*common, level, f"-I{inside}", f"-I{inside}/include", "-DCUDA_EMU_ENABLE_MEMCPY_ASYNC", *check]
            run(*flags, "-include", "nvcc.h", "-include", "ptx_traps.h", "-DCUDA_EMULATOR_TRANSLATE_PTX", "-x", "c++", "-E", "-P", HERE / source, "-o", out / "raw.ii"); run(sys.executable, "-IB", TOOL, out / "raw.ii", "-o", out / "main.ii", "--strict")
            run(*flags, "-c", out / "main.ii", "-o", out / "main.o")
            if source == "library.cu": run(*common, "-shared", out / "main.o", "-Wl,-soname,library.so", "-o", out / "library.so"); return out / "library.so"
            run(*common, out / "main.o", *first, *link, "-Wl,--start-group", *([lib["races"]] if races else []), lib["sim"], "-Wl,--end-group", "-o", out / "program"); return out / "program"
        def go(path, launch, mode, order):
            p = subprocess.run([path, str(launch), str(mode)], capture_output=True, timeout=100, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))); return p.returncode, p.stdout, p.stderr.decode()
        def judge(path, races=True):
            wrong = []; seen = 0; fixed = next(int(a, 16) for a, n in re.findall(r"^([0-9a-f]+) [bBdDuV] (.*)$", run("nm", "-C", path), re.M) if "kernel<false>" in n and n.endswith("::fixed"))
            for launch in (0, 1):
                place = "in the launch" if launch else "in a variable"
                for order in ORDERS:
                    got = go(path, launch, 0, order); seen += 1
                    if got != (0, want, ""): wrong.append(f"each in its row {place}, {order}: {got[0]} {got[2].strip()[:160]}")
                    for mode, (name, at, lanes) in BESIDE.items():
                        over = mode >= 3
                        if not races and not over: continue  # without the race check nothing tells it from a copy that is meant
                        got = go(path, launch, mode, order); seen += 1; memory = "shared memory" if launch else "a __shared__ variable"; pair = "|".join(rf"by thread {b} \(block 0\.0\.0\) \(block 0\.0\.0, thread {a}, " for a, b in ((lanes, lanes[::-1]) if lanes else ()))
                        ends = (r"cp\.async: the destination is outside shared memory or not aligned" if mode == 3 else r"cp\.async/ldmatrix: address outside the launch's shared memory" if mode == 4 else r"stmatrix: a row is outside shared memory or not aligned") if launch else r"16 bytes from byte 1056 on of the `__shared__` variable kernel<false>\(int, uint4 const\*, unsigned int\*\)::fixed, which has 1064"
                        text = rf"cuda_emu: {ends} \(block 0\.0\.0, thread 37, warp 1, lane 5\)\n" if over else rf"cuda_emu: a data race in {memory} at byte {at + (0 if launch else fixed)}: no barrier orders this (read|write) .* and the (read|write) .*({pair}).*\)\n"
                        if got[0] != -signal.SIGABRT or got[1] != (UNTOUCHED if over else b"") or not re.fullmatch(text, got[2]): wrong.append(f"{name} {place}, {order}: {got[0]} {got[2].strip()[:200]}")
            return wrong, seen
        jobs = {"with the race check": pool.submit(program, 0), "at -O0": pool.submit(program, 1, level="-O0"), "without the race check": pool.submit(program, 2, races=False), "without it, -no-pie": pool.submit(program, 20, races=False, link=["-no-pie"])}
        faults = {n: pool.submit(program, 3 + i, fault=f, level="-O0") for i, (n, f) in enumerate(FAULTS.items())}; jobs = {n: j.result() for n, j in jobs.items()}; faults = {n: j.result() for n, j in faults.items()}
        for n, r in {n: pool.submit(judge, p, "without" not in n) for n, p in jobs.items()}.items(): wrong, seen = r.result(); say(n, not wrong, f"{seen - len(wrong)} of {seen} runs, each with its exact end{', first ' + wrong[0] if wrong else ''}")
        bare = work / "bare"; run("strip", "-o", bare, jobs["without the race check"]); end, out, err = go(bare, 0, 0, "ascending"); say("stripped, in a variable", end == -signal.SIGABRT and not out and "Do not strip it" in err, err.strip()); say("stripped, in the launch", go(bare, 1, 0, "ascending") == (0, want, ""), "the bytes of the GB10")
        library = program(21, races=False, source="library.cu"); user = program(22, races=False, source="with_library.cu", link=[library, "-rdynamic", f"-Wl,-rpath,{library.parent}"])
        def ask(*a): p = subprocess.run([user, *a], capture_output=True, text=True, timeout=100, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))); return p.returncode, p.stdout, p.stderr.strip()
        good, over = ask(), ask("over"); say("in a shared library", good == (0, "right\n", ""), good[2] or "right"); say("over the end there", over[0] == -signal.SIGABRT and "16 bytes from byte 512 on of the `__shared__` variable library_kernel::in_library, which has 520 (" in over[2], over[2])
        for n, r in {n: pool.submit(judge, p) for n, p in faults.items()}.items(): wrong, seen = r.result(); say(f"fault, {n}", bool(wrong), f"{len(wrong)} of {seen} runs unlike, first {wrong[0]}" if wrong else "not noticed")
    print(len(bad), "not as expected"); sys.exit(bool(bad))


if __name__ == "__main__": main()
