"""Check the replay or the original capture executable against the same GB10 records."""
import hashlib
from pathlib import Path
import resource
import signal
import subprocess
import sys

GOLDEN = Path(__file__).with_name('golden.txt')
# Geometry, active axes, elements. Widths follow the payload order in run.cpp.
SHAPES = [('1D', 'x', 3), ('2D', 'xy', 9), ('3D', 'xyz', 27), ('1DLayered', 'xz', 9),
          ('2DLayered', 'xyz', 27), ('Cubemap', 'xyz', 54), ('CubemapLayered', 'xyz', 108)]
WIDTHS = (4, 1, 2, 4, 8, 16, 1, 1, 2, 4, 8, 8, 4, 8, 16)
# Vector payload order in the second GB10 capture. Sizes are bytes per component.
VECTORS = (
    ('char1', 1), ('uchar1', 1), ('short1', 2), ('ushort1', 2), ('int1', 4), ('uint1', 4),
    ('longlong1', 8), ('ulonglong1', 8), ('float1', 4), ('char2', 1), ('uchar2', 1),
    ('ushort2', 2), ('int2', 4), ('longlong2', 8), ('ulonglong2', 8), ('char4', 1),
    ('uchar4', 1), ('short4', 2), ('ushort4', 2), ('int4', 4),
)
REJECT = {
    'expired': b'invalid or expired surface object',
    'null': b'null surface read destination',
    'geometry': b'surface geometry mismatch',
    'misaligned': b'misaligned surface byte offset',
    'width': b'surface access of 16 bytes on 1-byte texels',
    'extent': b'surface storage too small',
    'cube': b'invalid surface shape',
    'default': b'surface boundary trap',
    'mode': b'unknown surface boundary mode',
}


def expect_error(args, code, message):
    result = subprocess.run(args, capture_output=True)
    if result.returncode != code or message not in result.stderr:
        raise SystemExit(f'{args[1:]}: expected {code}, {message}, got {result.returncode}, {result.stderr}')


def sample_count(shape):
    _, axes, cells = shape
    # Each active axis gets its own low and high probes, followed by one mixed corner.
    return cells + 18 + 12 * ('y' in axes) + 30 * ('z' in axes)


def split(data, shape):
    name, _, cells = shape
    samples = sample_count(shape)
    offset = 0
    reads, writes = bytearray(), bytearray()
    for width in WIDTHS:
        for _ in range(samples):
            inputs = offset + 12 + width  # three int coordinates and the store operand
            end = inputs + 4 * width      # both read forms, before and after the store
            following = end + cells * width
            reads.extend(data[offset:end])
            writes.extend(data[offset:inputs])
            writes.extend(data[end:following])
            offset = following
    if offset != len(data):
        raise SystemExit(f'{name}: got {len(data)} bytes, expected {offset}')
    return {'surf' + name + 'read': reads, 'surf' + name + 'write': writes}


def matches(data, digest):
    return hashlib.sha256(data).hexdigest() == digest


def replay_vectors(exe):
    lines = GOLDEN.with_name('vectors.sha256').read_text().splitlines()
    records = {name: digest for digest, name in (line.split() for line in lines)}
    if len(lines) != len(SHAPES) or records.keys() != {s[0] for s in SHAPES}:
        raise SystemExit('wrong vector capture roster')
    count = size = faults = 0
    for i, shape in enumerate(SHAPES):
        name, _, cells = shape
        samples = sample_count(shape)
        data = bytearray(subprocess.check_output([exe, str(i), 'vectors']))
        if not matches(data, records[name]):
            raise SystemExit(f'{name} vectors: {hashlib.sha256(data).hexdigest()}, expected {records[name]}')
        offset = 0
        for payload, component in VECTORS:
            width = int(payload[-1]) * component
            if name == 'CubemapLayered':
                # First sample: coordinates, operand, two pre-store reads and two post-store reads.
                # Flip one bit in the last component of the post-store value read for each type.
                lane = offset + 12 + 5 * width - component
                data[lane] ^= 1
                if matches(data, records[name]):
                    raise SystemExit(f'{name}: accepted a corrupt {payload} lane at byte {lane}')
                data[lane] ^= 1
                faults += 1
            offset += samples * (12 + (5 + cells) * width)
            count += samples
        if offset != len(data):
            raise SystemExit(f'{name}: got {len(data)} vector bytes, expected {offset}')
        size += len(data)
    if (count, size, faults) != (11460, 4137900, 20):
        raise SystemExit(f'incomplete vector replay: {count} samples, {size} bytes, {faults} faults')
    print(f'{count} vector samples, {size} bytes matched GB10, {faults} corrupt lanes rejected')


def replay(exe, device):
    # One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    records = {name: digest for digest, name in (line.split() for line in GOLDEN.read_text().splitlines())}
    if len(records) != 2 * len(SHAPES):
        raise SystemExit('missing surface records')
    size = traps = 0
    for i, shape in enumerate(SHAPES):
        args = [exe, str(i)]
        data = subprocess.check_output(args)
        size += len(data)
        for name, stream in split(data, shape).items():
            if not matches(stream, records[name]):
                raise SystemExit(f'{name}: {hashlib.sha256(stream).hexdigest()}, expected {records[name]}')
            # Flip a bit of the last read result or memory snapshot.
            stream[-1] ^= 1
            if matches(stream, records[name]):
                raise SystemExit(f'{name}: accepted a corrupt result')
        for axis in shape[1]:
            for op in 'rw':
                expect_error([*args, op + axis], 70 if device else -signal.SIGABRT,
                             b'surface boundary trap (700)' if device else b'cuda_emu: surface boundary trap')
                traps += 1
    if not device:
        for case, message in REJECT.items():
            expect_error([exe, 'reject', case], -signal.SIGABRT, message)
    print(f'{size} bytes matched GB10, {traps} traps, {len(records)} corrupt outputs rejected')


if __name__ == '__main__':
    replay(sys.argv[1], '--device' in sys.argv[2:])
    if '--vectors' in sys.argv[2:]:
        replay_vectors(sys.argv[1])
