# SPDX-License-Identifier: Apache-2.0
"""Replay the CUDA 13.5 GB10 sinf reference in keep and FTZ."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(path)


def run(args):
    if sys.byteorder != "little":
        raise ValueError("the reference uses little-endian output words")
    raw = Path(__file__).with_suffix(".json").read_bytes()
    source = json.loads(raw)
    modes = {"keep": args.keep.resolve(), "ftz": args.ftz.resolve()}
    reference = source["modes"]
    ranges = [{"part": part, "start_word": part << 28, "stop_word_exclusive": (part + 1) << 28,
               "first_chunk": part * 16} for part in range(16)]
    if [{k: p[k] for k in ranges[0]} for p in source["parts"]] != ranges:
        raise ValueError("the reference does not cover every uint32 input")
    for mode in modes:
        expected = reference[mode]["chunk_sha256"]
        if len(expected) != 256 or sha("".join(expected).encode()) != reference[mode]["full_sha256"]:
            raise ValueError(f"{mode}: invalid reference")

    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    identity = {"reference": sha(raw), **{mode: sha(bin_path.read_bytes()) for mode, bin_path in modes.items()}}
    checkpoint = directory / "checkpoint.json"
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state["identity"] != identity:
            raise ValueError("checkpoint belongs to a different build or reference")
    else:
        state = {"identity": identity, "verified": {mode: {} for mode in modes}}

    for mode, saved in state["verified"].items():
        if any(not 0 <= int(k) < 256 or digest != reference[mode]["chunk_sha256"][int(k)]
               for k, digest in saved.items()):
            raise ValueError(f"{mode}: invalid checkpoint")

    requested = range(256)
    if args.part is not None:
        requested = range(args.part * 16, (args.part + 1) * 16)
    elif args.chunk is not None:
        requested = args.chunk
    if any(not 0 <= chunk < 256 for chunk in requested):
        raise ValueError("chunk index must be between 0 and 255")
    for chunk in requested:
        for mode, binary in modes.items():
            saved = state["verified"][mode]
            if str(chunk) in saved:
                continue
            data = subprocess.run([binary, str(chunk)], check=True, stdout=subprocess.PIPE).stdout
            if len(data) != 1 << 26:
                raise ValueError(f"{mode} chunk {chunk}: wrong output size")
            actual = sha(data)
            expected = reference[mode]["chunk_sha256"][chunk]
            if actual != expected:
                with (directory / f"mismatch-{mode}-{chunk}-{actual[:12]}.bin").open("xb") as file:
                    file.write(data)
                raise ValueError(f"{mode} chunk {chunk}: expected {expected}, got {actual}")
            if chunk == 0:
                control = hashlib.sha256(bytes([data[0] ^ 1]))
                control.update(memoryview(data)[1:])
                if control.hexdigest() != reference[mode]["first_chunk_one_bit_sha256"] or control.hexdigest() == actual:
                    raise ValueError(f"{mode}: invalid one-bit output control")
                print(f"{mode} first-chunk one-bit control rejected", flush=True)
            saved[str(chunk)] = actual
            write_checkpoint(checkpoint, state)
            print(f"{mode} chunk {chunk}: matched {actual}", flush=True)

    if all(len(saved) == 256 for saved in state["verified"].values()):
        for mode in modes:
            print(f"{mode} full-domain SHA-256 {reference[mode]['full_sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keep", type=Path)
    parser.add_argument("ftz", type=Path)
    parser.add_argument("output", type=Path)
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--chunk", type=int, action="append")
    limits.add_argument("--part", type=int, choices=range(16))
    try:
        run(parser.parse_args())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
