"""Objects modelled once and shared by all sims. Needs Blender's Python only to build them.

    python -m tools.models mug microwave        (no names: everything)
    python -m tools.models --sims cup_microwave (whatever these sims use and is missing or out of date)

A sim names a model as 'table', or as ('table', dict(size=...)) for a variant.
"""
from pathlib import Path
from zlib import crc32

ROOT = Path(__file__).parent
SHAPES = ROOT/'shapes'


def path(spec):
    name, kw = (spec, {}) if isinstance(spec, str) else spec
    return SHAPES/(f'{name}-{crc32(repr(sorted(kw.items())).encode()):08x}.bf' if kw else f'{name}.bf')
