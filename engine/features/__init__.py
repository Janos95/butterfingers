"""One declaration supplies the scene reader and CUDA record layout."""
import ctypes as C
from dataclasses import dataclass
from difflib import get_close_matches
from functools import cache
import hashlib
from importlib import import_module
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Field:
    name: str
    unit: str
    default: float = None
    positive: bool = False

    def read(self, obj):
        raw = obj.get(self.name, self.default)
        if raw is None:
            raise ValueError(f"Missing {self.name} ({self.unit}) on {obj['name']}")
        value = C.c_float(float(raw)).value
        if not math.isfinite(value) or (self.positive and value <= 0):
            raise ValueError(f"{self.name} needs a {'positive ' if self.positive else ''}finite value in {self.unit}")
        return value


@dataclass(frozen=True)
class PairForce:
    source: Field
    target: Field
    extra: tuple = ()  # additional fields on the source

    @property
    def fields(self):
        return (self.source, self.target, *self.extra)

    def pairs(self, engine, configure):
        sources, targets = [], []
        for obj in engine.sim.scene['objects']:
            a, b = self.source.name in obj, self.target.name in obj
            if not (a or b):
                continue
            if a and b:
                raise ValueError(f'Choose either {self.source.name} or {self.target.name}')
            if obj['name'] not in engine.names:
                raise ValueError(f"{obj['name']} needs a separate body")
            i = engine.names.index(obj['name'])
            if configure:
                configure(obj, engine.bodies[i])
            if a:
                sources.append((i, self.source.read(obj), [f.read(obj) for f in self.extra]))
            else:
                targets.append((i, self.target.read(obj)))
        for i, x, extra in sources:
            for j, y in targets:
                yield i, j, (x, y, *extra)


@dataclass(frozen=True)
class BodyForce:
    source: Field
    extra: tuple = ()

    @property
    def fields(self):
        return (self.source, *self.extra)

    def entries(self, obj):
        yield obj['name'], obj

    def pairs(self, engine, configure):
        for obj in engine.sim.scene['objects']:
            for name, spec in self.entries(obj):
                if self.source.name not in spec:
                    continue
                if name not in engine.names:
                    raise ValueError(f'{name} needs a separate body or joint')
                i = engine.names.index(name)
                if configure:
                    configure(spec, engine.bodies[i])
                yield i, 0, tuple(f.read(spec) for f in self.fields)


class JointForce(BodyForce):
    def entries(self, obj):
        for name, spec in obj.get('joints', {}).items():
            yield f"{obj['name']}/{name}", spec


@cache
def registry():
    effects = []
    for folder in sorted(ROOT.iterdir()):
        name = folder.name
        if not folder.is_dir() or name.startswith(('_', '.')):
            continue
        if not (folder/f'{name}.h').is_file():
            raise ValueError(f'Missing {name}/{name}.h')
        module = import_module(f'{__name__}.{name}.{name}')
        spec = module.effect
        names = [f.name for f in spec.fields]
        if len(set(names)) != len(names) or not all(n.isidentifier() for n in names):
            raise ValueError(f'{name} needs distinct field names usable in CUDA')
        effects.append((name, spec, getattr(module, 'configure', None)))
    return effects


# Fields accepted by the scene compiler and the built-in mechanisms.
SCENE_KEYS = set('title task objects views exposure lighting arm hands head work floor holding squeeze back aside lean '
                 'begins marks passing start_over metric_contacts physics cables sheets grains liquid '
                 'reel pin_chain pinboard moves called'.split())
PHYSICS_KEYS = set('rigid_margin fixed_steps dt substeps searches contact_hz contact_zeta pad_hz contact_k '
                   'slop max_push servo_hz max_force max_torque gap_k invm_gap max_pinch max_gap max_lin '
                   'max_ang max_jaw'.split())
OBJECT_KEYS = set('name model at yaw quat mass dense friction mu roll glide joints followers '
                  'thread thread_fixed thread_mu seat bearing prevailing'.split())
JOINT_KEYS = set('joint on axis limits q0 angle density mass friction mu damping stiffness rest spring '
                 'hold at near key keyed toggle bottom drive period endless motor gear pawl thread thread_mu'.split())


def validate(scene):
    object_keys, joint_keys = OBJECT_KEYS.copy(), JOINT_KEYS.copy()
    for _, spec, _ in registry():
        keys = joint_keys if isinstance(spec, JointForce) else object_keys
        keys.update(f.name for f in spec.fields)

    def check(name, values, allowed):
        for key in sorted(values.keys() - allowed):
            near = get_close_matches(key, allowed, n=1)
            hint = f'. Did you mean {near[0]!r}?' if near else ''
            raise ValueError(f'{name}: unknown field {key!r}{hint}')

    check('scene', scene, SCENE_KEYS)
    if 'physics' in scene:
        phys = PHYSICS_KEYS | ({'iterations'} if scene.get('grains') or scene.get('liquid') else set())
        check('physics', scene['physics'], phys)
    objects = scene['objects']
    for obj in objects:
        check(obj.get('name', 'object'), obj, object_keys)
        for name, joint in obj.get('joints', {}).items():
            check(f"{obj['name']}/{name}", joint, joint_keys)
    for name, spec, _ in registry():
        if isinstance(spec, PairForce):
            a, b = spec.source.name, spec.target.name
            if any(a in obj for obj in objects) != any(b in obj for obj in objects):
                raise ValueError(f'{name} needs {a!r} on one object and {b!r} on another')


def pack(engine):
    records = []
    for kind, (_, spec, configure) in enumerate(registry()):
        for i, j, values in spec.pairs(engine, configure):
            records.append((i, j, kind, values))
    # Preserve the solver's body-pair order even when the target comes first.
    records.sort(key=lambda r: (min(r[:2]), max(r[:2])))
    return (EffectData*len(records))(*records)


def width():
    return max((len(spec.fields) for _, spec, _ in registry()), default=1)


class EffectData(C.Structure):
    _fields_ = [('a', C.c_int), ('b', C.c_int), ('kind', C.c_int), ('value', C.c_float*width())]


def generate():
    build = ROOT.parent/'build'
    (build/'feature_data.h').write_text(f'struct EffectData {{ int a, b, kind; float value[{width()}]; }};\n')
    laws, cases = [], []
    for kind, (name, spec, _) in enumerate(registry()):
        typename = name.title().replace('_', '')
        header = ROOT/name/f'{name}.h'
        if not re.search(rf'\bvoid\s+{re.escape(name)}\s*\(', header.read_text()):
            raise ValueError(f'{header}: expected D void {name}({type(spec).__name__} &, const {typename} &)')
        names = ', '.join(f.name for f in spec.fields)
        args = ', '.join(f'r.value[{i}]' for i in range(len(spec.fields)))
        laws.append(f'namespace law_{name} {{\nstruct {typename} {{ float {names}; }};\n'
                    f'#include "../features/{name}/{name}.h"\n}}')
        cases.append(f'case {kind}: {{ {type(spec).__name__} f(c,r); '
                     f'law_{name}::{name}(f, law_{name}::{typename}{{{args}}}); return f; }}')
    (build/'feature_laws.h').write_text('\n'.join([
        *laws, 'D Force evaluate(const WholeCtx &c, const EffectData &r) {',
        'switch (r.kind) {', *cases, '}', 'return {};', '}', '']))


def source():
    engine = ROOT.parent
    h = hashlib.sha256()
    for pattern in ('cuda/*.cu', 'cuda/*.h', 'cpu/*.h', 'cpu/*.cc', 'cpu/*.py', 'build.sh', 'features/*.py', 'features/*/*.py', 'features/*/*.h'):
        for path in sorted(engine.glob(pattern)):
            h.update(path.relative_to(engine).as_posix().encode()+b'\0')
            h.update(path.read_bytes())
    return h.hexdigest()[:40]
