"""check.py --inputs FILE writes the (empty) inputs. check.py FILE holds the answers of space.cu to gb10.txt and to the rule: the first five pointers are in
constant memory, then one global, one shared and one local; each answers 1 for its own space and 0 for the others, by is_address_from and by the builtins.
check.py --digests FILE writes gb10.txt from what a GB10 printed."""
import hashlib, pathlib, sys
POINTERS = ['table', 'table+1', 'table+3', 'double one', 'pair.b[2]', 'global+1', 'shared+2', 'local+1']; SPACE = [2, 2, 2, 2, 2, 0, 1, 3]; KANSWERS = 8
def rule():
    out = bytearray()
    for s in SPACE: row = [int(k == s) for k in range(4)]; out += bytes(row + row)
    return bytes(out) + b'\x01'
if __name__ == '__main__':
    if sys.argv[1] == '--inputs': pathlib.Path(sys.argv[2]).write_bytes(b'\0' * 8); sys.exit()
    g = pathlib.Path(__file__).with_name('gb10.txt'); data = open(sys.argv[-1], 'rb').read()
    if sys.argv[1] == '--digests': g.write_text(f'# GB10, CUDA 13.5 (V13.5.79), sm_121a: SHA-256 of the {len(data)} answer bytes of space.cu\n{hashlib.sha256(data).hexdigest()}\n'); sys.exit()
    gold = g.read_text().splitlines()[1].split()[0]; got = hashlib.sha256(data).hexdigest(); want = rule()
    wrong = [f'{POINTERS[i]} {"global shared constant local".split()[k % 4]}{" (builtin)" if k >= 4 else ""}: {data[i * KANSWERS + k]}' for i in range(len(POINTERS)) for k in range(KANSWERS) if len(data) == len(want) and data[i * KANSWERS + k] != want[i * KANSWERS + k]]
    print(f'{len(POINTERS)} pointers x 4 spaces x 2 ways: {"the GB10" if got == gold else "NOT the GB10"}, {len(wrong)} answers against the rule', *wrong[:4])
    sys.exit(got != gold or len(data) != len(want) or bool(wrong))
