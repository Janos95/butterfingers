"""Scene names for builders and players. The directory is the task list."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def usable():
    return sorted(p.stem for p in (ROOT/'sims').glob('*/*.py') if p.stem == p.parent.name)


def named(wanted):
    """Expand @all or @file (one or more names per line)."""
    out = []
    for w in wanted or ['@all']:
        if w == '@all':
            out += usable()
        elif w.startswith('@'):
            out += (ROOT/w[1:]).read_text().split()
        else:
            out.append(w)
    return list(dict.fromkeys(out))


def playable(wanted):
    names = named(wanted)
    missing = set(names) - set(usable())
    if missing:
        raise ValueError(f'Unknown scenes: {sorted(missing)}')
    return names


if __name__ == '__main__':
    print(*playable(sys.argv[1:]), sep='\n')
