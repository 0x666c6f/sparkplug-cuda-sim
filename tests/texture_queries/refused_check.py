"""refused_check.py: the 11 txq queries that a GB10 does not launch (refused.txt) are refused by the PTX translator by name, at build time,
and the three that it launches are in refused.txt with their values. Shared/backlog V&CI inventory 2: these are 11 of its 22 exclusions; the
other 11 are the same queries in texmode_independent, which inline PTX of CUDA C++ cannot write."""
import runpy, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFUSED = ['channel_data_type', 'channel_order', 'normalized_coords', 'array_size', 'num_mipmap_levels', 'num_samples', 'force_unnormalized_coords',
           'filter_mode', 'addr_mode_0', 'addr_mode_1', 'addr_mode_2']


def main():
    lines = {line.split(' ')[0]: line.split(' ') for line in (HERE / 'refused.txt').read_text().splitlines()}
    for query in REFUSED:
        if lines.get(query, [])[1:3] != ['launch', '500']:
            sys.exit(f'refused.txt does not have txq.{query} refused at launch by the GB10')
    for query in ['width', 'height', 'depth']:
        if lines.get(query, [])[1:5] != ['launch', '0', 'sync', '0']:
            sys.exit(f'refused.txt does not have txq.{query} launched by the GB10')
    tool = runpy.run_path(str(ROOT / 'tools' / 'inline_ptx.py'))
    for query in REFUSED:
        text = f'txq.{query}.b32 %0, [%1];'
        try:
            tool['translate'](f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{text}" : "=r"(x) : "l"(t));', True)
        except tool['Refuse'] as refusal:
            if f'txq.{query}' not in str(refusal):
                sys.exit(f'txq.{query} is refused without its name: {refusal}')
            continue
        sys.exit(f'the translator takes txq.{query}, which a GB10 does not launch')
    # The control: a read that the translator lowers is taken by the same call, so a refusal above is not of the call itself.
    mark, kinds, text = next(l for l in (ROOT / 'tests' / 'ptx_texture' / 'statements.txt').read_text().splitlines() if l.startswith('+')).split(' ', 2)
    ends = [', '.join(f'"{"=" * k.isupper()}{k.lower()}"(x)' for k in kinds if k.isupper() == out) for out in (True, False)]
    tool['translate'](f'cuda_emu_ptx_translation_required cuda_emu_ptx_asm volatile("{text}" : {ends[0]} : {ends[1]});', True)
    print(f'{len(REFUSED)} txq queries that a GB10 does not launch are refused by name')


if __name__ == '__main__':
    main()
