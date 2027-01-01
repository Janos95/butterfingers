import importlib
import inspect
from pathlib import Path
import subprocess
import sys

from models import codec, path

if sys.argv[1:2] == ['--export']:
    if len(sys.argv) != 4:
        sys.exit('Usage: python -m tools.models --export NAME OUT.glb')
    source, dest = path(sys.argv[2]), Path(sys.argv[3])
    if not source.is_file():
        sys.exit(f'No such model: {source.stem}. Pick a filename stem from models/shapes/.')
    if dest.suffix.lower() != '.glb':
        sys.exit('Choose an output filename ending in .glb.')
    codec.export(source, dest)
    sys.exit(0)

from models import kit as K

for f in Path(K.__file__).parent.glob('*.py'):
    if not f.stem.startswith('_') and f.stem not in ('kit', 'textures', 'codec'):
        try:
            importlib.import_module(f'models.{f.stem}')
        except Exception as x:                           # someone else's half-written file must not stop this build
            print(f'skipped {f.name}: {x!r}', file=sys.stderr)
names = sys.argv[1:] or sorted(K.MODELS)
if names[0] == '--sims':
    from engine.compile import find
    scenes = [find(n).scene for n in names[1:]]
    specs = [o['model'] for s in scenes for o in s['objects']]+[s['arm']['hand'] for s in scenes if 'arm' in s]
    shared = [Path(K.__file__), Path(K.__file__).with_name('textures.py'), Path(codec.__file__)]

    def git(*a):
        r = subprocess.run(['git', *a, '-z', '--', '.'], cwd=Path(K.__file__).parent, capture_output=True, text=True)
        return r.stdout.split('\0') if r.returncode == 0 else []
    tracked, edited = {Path(x).name for x in git('ls-files')}, {Path(x[3:]).name for x in git('status', '--porcelain') if x}

    def stale(s):
        f = path(s)
        if not f.is_file() or any(not codec.texture_path(im['webp']).is_file() for im in codec.read(f)[0].get('images', [])):
            return True
        sources = [Path(inspect.getfile(K.MODELS[s if isinstance(s, str) else s[0]])), *shared]
        if f.name in tracked and not edited & {p.name for p in (f, *sources)}:
            return False                                 # as committed; times say nothing after a merge
        return any(p.stat().st_mtime > f.stat().st_mtime for p in sources)
    names = [s for i, s in enumerate(specs) if s not in specs[:i] and stale(s)]
for spec in names:
    name, kw = (spec, {}) if isinstance(spec, str) else spec
    K.reset()
    made = K.MODELS[name](**kw)
    K.export(path(spec), *(made if isinstance(made, tuple) else (made,)))
