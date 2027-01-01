# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py judge FOLDER                     FOLDER/KIND.SHAPE of a GB10 against the rule and gb10.json
python3 -IB check.py digests FOLDER                   their digests, for gb10.json
python3 -IB check.py replay CXX LIBRARY LIBCUDACXX [CORE]  the emulator, whose headers are in emu or in CORE
python3 -IB check.py races CXX LIBRARY RACES_LIBRARY LIBCUDACXX  under the race check: the launches as they are, and three mistakes
python3 -IB check.py header CXX LIBRARY                the emulator's header with a stand-in for libcu++
python3 -IB check.py installed CXX BUILD CONFIG LIBCUDACXX INCLUDEDIR LIBDIR LIBRARY_NAME
                                                       replay from a relocated installation"""
import array, concurrent.futures, hashlib, json, os, pathlib, re, resource, shutil, subprocess, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; EMU = HERE.parents[1] / "emu"; HEADER = "cuda/std/__thread/threading_support.h"; FULL = 0xFFFFFFFF
KINDS = ["atomic", "latch", "semaphore", "barrier"]; SHAPES = [(1, 32), (3, 96), (2, 256)]; ROUNDS = 3; CASES = [(k, s) for k in range(4) for s in range(3)]
ORDERS = ["legacy", "ascending", "descending", *(f"seeded:{i}" for i in range(6)), *(f"interleaved:{i}" for i in range(6))]
NEVER, LIMIT = b"what they wait for never comes", b"no block of the launch ended within the limit of turns"


def mix(b, r, t): return (b * 1000003 + r * 8191 + t + 1) * 0x9E3779B1 & FULL


def rule(kind, shape):
    """Waiters read the publisher's word, and the publisher the sum of theirs. At the barrier each reads the word of the next thread."""
    blocks, n = SHAPES[shape]; last = n - 1; out = array.array("I")
    for b in range(blocks):
        for t in range(n):
            for r in range(ROUNDS): out.append(mix(b, r, (t + 1) % n) if kind == 3 else mix(b, r, last) if t < last else sum(mix(b, r, i) for i in range(last)) & FULL)
    return out.tobytes()


def judge(kind, shape, data):
    want = rule(kind, shape)
    if len(data) != len(want): return f"{len(data)} bytes, not {len(want)}"
    if data != want: return f"{sum(data[i:i + 4] != want[i:i + 4] for i in range(0, len(want), 4))} of {len(want) // 4} words"
    return "" if hashlib.sha256(data).hexdigest() == json.loads((HERE / "gb10.json").read_text())[f"{KINDS[kind]} {shape}"] else "not the digest of the GB10"


FLAGS = ["-std=c++17", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off", "-pthread"]
CORE = (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0)  # one byte: no dump, and the crash reporter of the system stays away
SLEEP = "#define nanosleep ::emu::lane_sleeps\n"


def compiled(cxx, out, source, flags, paths, library):
    p = subprocess.run([cxx, *FLAGS, *flags, *(f"-I{x}" for x in paths), source, library, "-o", out], capture_output=True, text=True); return p.stderr[-3000:] if p.returncode else ""
def ends(command, limit, **more):
    try: p = subprocess.run([str(c) for c in command], capture_output=True, timeout=limit, env={**os.environ, **more}, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, CORE))
    except subprocess.TimeoutExpired: return None, b"", b"no end"
    return p.returncode, p.stdout, p.stderr


def yield_alone(work, core):
    """a fault, in a copy of the emulator's include folder: its header without the sleep"""
    text = (pathlib.Path(core) / "include" / HEADER).read_text(); shutil.copytree(pathlib.Path(core) / "include", work / "yield_alone"); f = work / "yield_alone" / HEADER
    if text.count(SLEEP) != 1: sys.exit("the header has no line for the sleep")
    f.write_text(text.replace(SLEEP, "")); return work / "yield_alone"


def header(cxx, library):
    theirs = """#ifndef THEIRS
#define THEIRS
#include <errno.h>
#include <sched.h>
#include <time.h>
namespace stand_in {
inline void yield() { sched_yield(); }
inline void sleep_for(long ns) { timespec t{0, ns}; while (nanosleep(&t, &t) == -1 && errno == EINTR); }
}
#endif
"""
    with tempfile.TemporaryDirectory() as folder:
        work = pathlib.Path(folder); f = work / "theirs" / HEADER; f.parent.mkdir(parents=True); f.write_text(theirs); source = HERE / "stand_in.cpp"; ours = [EMU, EMU / "include"]
        wrong = compiled(cxx, work / "a", source, ["-O1"], [*ours, work / "theirs"], library) or compiled(cxx, work / "b", source, ["-O1"], [EMU, yield_alone(work, EMU), work / "theirs"], library) or compiled(cxx, work / "c", source, ["-O1"], [work / "theirs", *ours], library)
        if wrong: sys.exit(wrong)
        got = [ends([work / e, how, publish], limit) for e, how, publish, limit in (("a", 0, 1, 20), ("a", 1, 1, 20), ("a", 0, 0, 20), ("a", 1, 0, 20), ("b", 1, 1, 2), ("c", 0, 1, 2))]
        if any(g[:2] != (0, b"exact\n") for g in got[:2]) or any(g[0] != -6 or NEVER not in g[2] for g in got[2:4]) or any(g[0] is not None for g in got[4:]): sys.exit(f"not as expected: {got}")
        if "libcu++ is not on the include path" not in compiled(cxx, work / "d", source, [], ours, library): sys.exit("no message without a libcu++")
    print("a lane that yields or sleeps lets the others run, and stops when nobody comes; without the header, or its sleep, there is no end")


def races(cxx, library, checked, libcu):
    flags = ["-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-lto", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset", "-DCUDA_EMU_SHARED_RACES", "-isystem", libcu, "-include", "nvcc.h"]; bad = []
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        work = pathlib.Path(folder)
        def build(job):
            # The options are for the compiler alone: with them the linker would add another library
            name, more = job; p = subprocess.run([cxx, *FLAGS, *flags, *more, f"-I{EMU}", f"-I{EMU}/include", "-c", HERE / "main.cpp", "-o", work / f"{name}.o"], capture_output=True, text=True)
            p = p if p.returncode else subprocess.run([cxx, "-pthread", work / f"{name}.o", checked, library, "-o", work / name], capture_output=True, text=True)
            if p.returncode: sys.exit(p.stderr[-3000:])
        list(pool.map(build, [("O1", ["-O1"]), ("O3", ["-O3"]), ("EARLY_O1", ["-O1", "-DEARLY"]), ("EARLY_O3", ["-O3", "-DEARLY"]), ("NO_WAIT", ["-O1", "-DNO_WAIT"])]))
        orders = ["ascending", "descending", "seeded:1", "seeded:2", "interleaved:1", "interleaved:2"]
        jobs = [(e, k, s, 1, o, *t) for e in ("O1", "O3", "EARLY_O1", "EARLY_O3", "NO_WAIT") for k, s in CASES for o in orders for t in ((), (3,)) if e != "NO_WAIT" or k < 3] + [("O1", k, 0, 0, "ascending") for k in range(4)]
        for j, (code, out, err) in zip(jobs, pool.map(lambda j: ends([work / j[0], *j[1:4], *j[5:]], 60, CUDA_EMU_WARP_ORDER=j[4]), jobs)):
            if j[0] in ("O1", "O3"): wrong = (err[-300:] if code else judge(j[1], j[2], out)) if j[3] else "" if code == -6 and NEVER in err else err[-300:] or "it ended"
            else: wrong = "" if code == -6 and b"a data race in shared memory" in err else err[-300:] or "not noticed"
            if wrong: bad.append((*j, wrong))
    if bad: sys.exit("\n".join(map(str, bad[:20])) + f"\n{len(bad)} not as expected")
    print(f"{len(CASES)} launches as on a GB10 under the race check, in {len(orders)} orders; each stops with a data race if the publisher releases before it writes, or if the waiters go on at once (not at the barrier, which then counts wrong), and with a message if nobody comes")


def replay(cxx, library, libcu, core=EMU):
    bad = []; core = pathlib.Path(core)
    with tempfile.TemporaryDirectory() as folder, concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        work = pathlib.Path(folder); alone = yield_alone(work, core); ours = [core / "include"]; without = work / "without" / HEADER; without.parent.mkdir(parents=True); without.write_text(f'#include "{libcu}/{HEADER}"\n')
        def build(job):
            name, flags, include = job; wrong = compiled(cxx, work / name, HERE / "main.cpp", [*flags, "-isystem", libcu, "-include", "nvcc.h"], [*include, core], library)
            if wrong: sys.exit(wrong)
        list(pool.map(build, [("O0", ["-O0"], ours), ("O3", ["-O3"], ours), ("NO_WAIT", ["-O1", "-DNO_WAIT"], ours), ("YIELD_ALONE", ["-O1"], [alone]), ("WITHOUT", ["-O1"], [work / "without", *ours])]))
        def run(exe, kind, shape, publish, order, *together, limit=20):
            return ends([work / exe, kind, shape, publish, *together], limit, CUDA_EMU_WARP_ORDER=order)
        jobs = [(exe, k, s, 1, o, *t) for exe in ("O0", "O3") for k, s in CASES for o in ORDERS for t in ((), (3,))]; most = 0
        for j, (code, out, err) in zip(jobs, pool.map(lambda j: run(*j), jobs)):
            wrong = err[-200:] if code else judge(j[1], j[2], out)
            if wrong: bad.append((*j, wrong)); continue
            waited, looked = map(int, re.findall(rb"\d+", err)); most = max(most, waited / looked)
            if j[4] == "ascending" and not waited: bad.append((*j, "nobody had to wait, so this shows nothing"))
        # No publisher: a message, and in bounded time. One block after the other, and blocks side by side, which have a limit of their own.
        jobs = [("O3", k, s, 0, o, *t) for k, s in CASES for o in ("ascending", "descending", "seeded:1") for t in ((), (3,))]
        for j, (code, out, err) in zip(jobs, pool.map(lambda j: run(*j), jobs)):
            if code != -6 or out or (LIMIT if len(j) > 5 else NEVER) not in err: bad.append((*j, code, err[-200:]))
        # The waiters do not wait: other words, or an end with a message
        for (k, s), (code, out, err) in zip(CASES, pool.map(lambda c: run("NO_WAIT", *c, 1, "ascending"), CASES)):
            if not (code == -6 and NEVER in err or code == 0 and judge(k, s, out).endswith("words")): bad.append(("NO_WAIT", k, s, code, err[-200:], "not noticed"))
        # Without the header no launch ends, and with the yield alone none that waits for long
        jobs = [(e, k, 0, p) for k in range(4) for e, p in (("WITHOUT", 1), ("YIELD_ALONE", 0))]
        for j, r in zip(jobs, pool.map(lambda j: run(*j, "ascending", limit=5), jobs)):
            if r[0] is not None: bad.append((*j, r[0], r[2][-200:]))
    if bad: sys.exit("\n".join(map(str, bad[:20])) + f"\n{len(bad)} not as expected")
    print(f"{len(CASES)} launches as on a GB10 in {len(ORDERS)} orders, one block at a time and 3 together, at -O0 and -O3; up to {most:.0%} of the lanes had to wait\nwithout a publisher each stops with a message; waiters that go on at once, the emulator without its header, and that header without the sleep, are noticed")


def installed(cxx, build, config, libcu, includedir, libdir, library_name):
    with tempfile.TemporaryDirectory(prefix="libcu-wait-install-") as directory:
        work = pathlib.Path(directory)
        first = work / "first"
        moved = work / "moved"
        subprocess.run(["cmake", "--install", build, "--config", config, "--prefix", first], check=True)
        first.rename(moved)
        core = moved / includedir / "cuda-emulator"
        library = moved / libdir / library_name
        replay(cxx, library, libcu, core)


if __name__ == "__main__":
    if sys.argv[1] == "replay": replay(*sys.argv[2:])
    elif sys.argv[1] == "races": races(*sys.argv[2:])
    elif sys.argv[1] == "header": header(*sys.argv[2:])
    elif sys.argv[1] == "installed": installed(*sys.argv[2:])
    else:
        data = {(k, s): (pathlib.Path(sys.argv[2]) / f"{k}.{s}").read_bytes() for k, s in CASES}
        if sys.argv[1] == "digests": print(json.dumps({f"{KINDS[k]} {s}": hashlib.sha256(d).hexdigest() for (k, s), d in data.items()}, indent=1))
        else:
            wrong = [f"{KINDS[k]} {s}: {w}" for (k, s), d in data.items() if (w := judge(k, s, d))]; sys.exit("\n".join(wrong) or print(f"{sum(map(len, data.values())) // 4} words of the GB10 as the rule says"))
