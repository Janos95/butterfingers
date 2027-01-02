"""Turn scene models into the arrays the solver and renderer share.

    python -m engine.compile cup_microwave       (tools.run does this by itself; says where the file is)

Rendering and contact share these triangles. Every node must be a closed solid.
Mass properties are exact integrals over the closed meshes.
"""
import errno
import fcntl
import hashlib
from functools import lru_cache
import importlib
import json
import os
import re
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import weakref

import numpy as np
import PIL
from PIL import Image

from engine import cable_mesh, features, mesh_geometry, pose
from engine.cable_mesh import cable_nodes, tube
from engine.mesh_geometry import closed, frame, mass_properties, mat_quat, quat_mat, weld
import models
from models import codec

if 'TMPDIR' not in os.environ and os.path.ismount('/tmp'):              # /tmp is main memory here: 20 builders' files filled it on 23 December
    os.environ['TMPDIR'] = str(Path.home()/'.cache/sim-scaling/tmp')
    os.makedirs(os.environ['TMPDIR'], exist_ok=True)
# MESH_HAND=glove_hand: the hand looks and sees like the recording glove instead of the YAM gripper.
HAND = os.environ.get('MESH_HAND', 'gripper')

# The compiled scenes of all worktrees. A file is found by all that it is made from, so a scene never gets a wrong one, and file times mean nothing.
# MESH_SCENE_DIR: the folder. MESH_SCENE_GB: its size (default 20, about 400 scenes; making one takes .2 to .4 s); the files unused for longest go first, never one that a process has loaded.
STORE = Path(os.environ.get('MESH_SCENE_DIR') or Path.home()/'.cache/sim-scaling/scenes')
GB = float(os.environ.get('MESH_SCENE_GB') or 20)
SELF = b''.join(Path(path).read_bytes() for path in
                (__file__, codec.__file__, mesh_geometry.__file__, pose.__file__, cable_mesh.__file__))
YUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # glTF y-up -> z-up


def load_model(path):
    return _load_model(path, content(path))


@lru_cache(maxsize=32)
def _load_model(path, digest):
    # Adjacent scenes often share the same room, hand or arm.
    g, arrays = codec.read(path)
    images = []
    for im in g.get('images', []):
        with Image.open(codec.texture_path(im['webp'])) as pic:
            images.append(pic.convert('RGB'))
    materials = []
    for m in g.get('materials', []):
        p = m.get('pbrMetallicRoughness', {})
        tex = p.get('baseColorTexture')
        emit = np.array(m.get('emissiveFactor', [0, 0, 0]), float) * m.get('extensions', {}).get(
            'KHR_materials_emissive_strength', {}).get('emissiveStrength', 1.)
        materials.append(dict(name=m['name'], rgb=p.get('baseColorFactor', [1, 1, 1, 1])[:3], rough=p.get('roughnessFactor', 1.),
                              metal=p.get('metallicFactor', 1.)-m.get('extensions', {}).get('KHR_materials_transmission', {}).get('transmissionFactor', 0.), emit=emit,
                              image=images[g['textures'][tex['index']]['source']] if tex else None))
    nodes = []
    for nd in g['nodes']:
        if 'mesh' not in nd:
            continue
        if 'scale' in nd or 'matrix' in nd or nd.get('children'):
            raise ValueError('Apply transforms before export')
        r = YUP @ quat_mat(nd.get('rotation', [0, 0, 0, 1])) @ YUP.T
        P, N, U, M = [], [], [], []
        for prim in g['meshes'][nd['mesh']]['primitives']:
            i, at = arrays[prim['indices']].reshape(-1, 3), prim['attributes']
            P.append(arrays[at['POSITION']][i] @ YUP.T)
            N.append(arrays[at['NORMAL']][i] @ YUP.T)
            U.append(arrays[at['TEXCOORD_0']][i])
            M.append(np.full(len(i), prim['material']))
        p, n = np.concatenate(P).astype(float), np.concatenate(N).astype(float)
        # Bevel smoothing can tilt all three corners of a flat panel towards its rim.
        normal = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
        plate = (np.abs(normal).max(1) > .999999) & ((n*normal[:, None]).sum(2).min(1) > .96)
        n[plate] = normal[plate, None]
        nodes.append(dict(name=nd['name'], pos=p, nrm=n, uv=np.concatenate(U),
                          mat=np.concatenate(M), t=YUP @ nd.get('translation', [0, 0, 0]), r=r, extras=nd.get('extras', {})))
    return nodes, materials


def hand_models(scene, arm=False):
    """The hand, and the arm that carries it. A sim from a robot's own recording brings both: arm=dict(hand=MODEL),
    unless the Franka with its usual hand is asked for."""
    own = None if arm else scene.get('arm')
    return (own['hand'], 'franka_arm') if own else ('franka_hand', 'franka_arm') if arm else (HAND,)


def tips(scene, arm=False):
    """How much further the Robotiq's finger tips reach than the CAD's, metres. Measured in 94 room pictures of 60 recordings: the moulded tips of 11 labs 2.0 mm (95 %: 2.0 to 2.5),
    the screwed ones of RAD and REAL as in the CAD."""
    if arm or 'arm' not in scene or 'robotiq_hand' not in str(scene['arm']['hand']):
        return 0.
    own, name = Path(__file__).resolve().parents[1]/'sims'/scene["task"]/f'{scene["task"]}.npz', scene['task']       # a second recording's task is its ID, which begins with the lab
    if own.exists():
        z = np.load(own)
        name = Path(str(z['folder'])).name if 'folder' in z else name
    return 0. if re.match('(RAD|REAL)[+_]', name) else .0020


def longer(nodes, more):
    """The hand's parts with the pads' ends moved out by so much."""
    out = []
    for n in nodes:
        if n['name'].startswith('jaw') and n['name'].endswith('_pad'):
            n = dict(n, pos=n['pos'].copy())
            z = n['pos'][..., 2]
            low = z.min()
            z[z < low+.0005] = round(float(low-more), 5)
        out.append(n)
    return out


# Materials of finished models that are glass or clear plastic in reality and were made pale and solid, because the renderer knew nothing better then (models/transparent_materials.json).
# The models stay as they are, and with them every triangle: picture and physics go on sharing one mesh, only light passes now. A new model says it itself: kit.material(..., clear=).
def clear_table(d):
    out = {}
    for n, k in d['materials'].items():
        own = {} if isinstance(k, str) else {x: y for x, y in k.items() if x != 'kind'}
        out[n] = {**d['kinds'][k if isinstance(k, str) else k['kind']], **own, 'own': sorted(own)}
    return out


CLEAR = clear_table(json.loads((models.ROOT/'transparent_materials.json').read_text()))


def seen_through(m):
    """metal says how clear a material is: below 0 the share a wall lets through, below -1 the same for what is full (engine/cuda/scene.h)."""
    c = CLEAR.get(m['name'])
    if not c or m['image'] is not None:
        return m
    linear = lambda rgb: [x/12.92 if x <= .04045 else ((x+.055)/1.055)**2.4 for x in rgb]
    own, lin = m['rgb'], linear(c['rgb'])
    if any(max(abs(x-y) for x, y in zip(own, linear(rgb))) < .01 for rgb in c.get('solid', ())):
        return m                                         # in this colour the thing is not clear
    if 'rgb' not in c['own'] and min(own) < .4*max(own):         # a green bottle stays green: two walls together give its own hue
        lin = [.95*(x/max(own))**.5 for x in own]
    return dict(m, rgb=lin, metal=-c['clear']-bool(c.get('full')), rough=c['rough'])


def told(x):
    """A description as bytes that are the same exactly when it is: every digit, the order, tuple or list."""
    if isinstance(x, dict):
        return b'{'+b','.join(told(k)+b':'+told(v) for k, v in x.items())+b'}'
    if isinstance(x, (list, tuple)):
        return type(x).__name__.encode()+b'('+b','.join(map(told, x))+b')'
    if isinstance(x, np.ndarray) and x.dtype != object:
        return f'array {x.dtype} {x.shape} '.encode()+hashlib.sha256(np.ascontiguousarray(x)).digest()
    if x is None or isinstance(x, (str, bytes, bool, int, float, np.generic, Path)):
        return f'{type(x).__name__} {x!r}'.encode()
    raise TypeError(f'a scene holds numbers, texts, lists and arrays, not {type(x).__name__}: {x!r:.80}')


SUMS = {}                                                # what this process knows of the models' files


def content(path):
    """The sum of a file. The change time cannot be set back, so a file that was swapped is read again whatever its other time says."""
    s = os.stat(path)
    mark = s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
    if SUMS.get(path, (None,))[0] != mark:
        SUMS[path] = mark, hashlib.sha256(Path(path).read_bytes()).digest()
    return SUMS[path][1]


def key(scene, arm=False):
    """What the compiled scene is made from: the description as this process has it, the models as they lie on the disk now, this program and the libraries that round."""
    h = hashlib.sha256(SELF)
    h.update(f'{np.__version__} {PIL.__version__} {bool(arm)} {HAND} {tips(scene, arm)}'.encode())
    h.update(told(CLEAR))
    h.update(told({k: v for k, v in scene.items() if k != 'title'}))
    for m in [*(o['model'] for o in scene['objects']), *hand_models(scene, arm)]:
        h.update(content(models.path(m)))
    return h.hexdigest()[:24]


class Kept(type(Path())):
    """The path of a compiled scene, locked against `trim` for as long as somebody holds it."""


def keep(path):
    """The path, locked, or None if there is no such file (any more)."""
    try:
        f = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return None
    try:
        fcntl.flock(f, fcntl.LOCK_SH)
    except OSError:                                      # a file system without locks
        pass
    s = os.fstat(f)
    try:
        there = os.stat(path).st_ino == s.st_ino
    except FileNotFoundError:
        there = False
    if not there:                                        # `trim` was faster
        os.close(f)
        return None
    os.utime(f, ns=(time.time_ns(), s.st_mtime_ns))      # last used now
    path = Kept(path)
    weakref.finalize(path, os.close, f)
    return path


def trim(free=0):
    """Makes the store small enough again, and by at least `free` bytes smaller than it is."""
    files = []
    for p in STORE.iterdir():
        try:
            s = p.stat()
            if p.name.endswith('.tmp.npz'):
                if time.time()-s.st_mtime > 3600:        # its process died
                    p.unlink()
            elif p.suffix == '.npz':
                files.append((max(s.st_atime, s.st_mtime), s.st_size, p))
        except FileNotFoundError:                        # another process was faster
            pass
    size = sum(f[1] for f in files)
    most = min(GB*1e9, size-free)
    for _, n, p in sorted(files):
        if size <= most:
            break
        try:
            f = os.open(p, os.O_RDONLY)
        except FileNotFoundError:
            size -= n
            continue
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if p.stat().st_ino == os.fstat(f).st_ino:    # else it was deleted and made again
                p.unlink()
            size -= n
        except OSError:                                  # somebody has it loaded, or it is gone
            pass
        finally:
            os.close(f)


def find(name):
    return importlib.import_module(f'sims.{name}.{name}')


def load(name, arm=False):
    """The sim's module and its compiled arrays, made if nobody has made just these yet. arm: with a Franka instead of the glove's gripper.
    Hold on to the path while you need the file."""
    if isinstance(name, dict):                           # a scene built on the fly, for tests
        sim, stem = SimpleNamespace(scene=name), '_scene'
    else:
        sim, stem = find(name), name
        stem += '-franka' if arm else '' if 'arm' in sim.scene or HAND == 'gripper' else f'-{HAND}'
    features.validate(sim.scene)
    full = False
    while True:
        try:
            k = key(sim.scene, arm)
        except FileNotFoundError as exc:
            if exc.filename and Path(exc.filename).suffix == '.bf':
                scene, hint = name, ''
                if isinstance(name, dict):
                    scene, hint = 'NAME', 'Save the dictionary as scene in sims/NAME/NAME.py first. '
                exc.strerror = f'{hint}Build this model and size with .venv-models/bin/python -m tools.models --sims {scene}'
            raise
        out = STORE/f'{stem}.{k}.npz'
        if path := keep(out):
            return sim, path
        STORE.mkdir(parents=True, exist_ok=True)
        new = STORE/f'{stem}.{k}.{os.getpid()}-{threading.get_ident()}.tmp.npz'
        try:
            compile_scene(sim.scene, new, arm)
            with open(new, 'rb') as f:                   # all of it on the disk before it has its name: half a file would stay for ever if the computer stopped
                os.fsync(f.fileno())
            if key(sim.scene, arm) == k:                 # else a model changed meanwhile
                try:
                    os.link(new, out)                    # never in place of one that others have locked
                except (FileExistsError, FileNotFoundError):         # another process made the same one, or somebody cleaned up: once more
                    pass
        except OSError as x:
            if x.errno != errno.ENOSPC or full:
                raise
            full = True                                  # the disk is full: what nobody has loaded goes, and once more
            trim(2e9)
            continue
        finally:
            new.unlink(missing_ok=True)
        path = keep(out)
        trim()
        if path:
            return sim, path


def allowed(passing, bodies):
    """Refuses a scene's `passing` (tools/run.py: judge) that names nothing, or lets something move farther than any nudge."""
    kinds = {b['name']: b['kind'] for b in bodies if b['kind'] in ('free', 'hinge', 'slide')}
    for name, most in passing.items():
        if name not in kinds:
            raise ValueError(f'passing: no {name} that can move, only {", ".join(sorted(kinds))}')
        cap = 15 if kinds[name] == 'hinge' else .08
        if not 0 < most <= cap:
            raise ValueError(f'passing: {name} may move {most:g}; more than {cap:g} is no nudge, and 0 is no use')


def compile_scene(cfg, out, arm=False):
    tris, mats, texs, bodies, parts = [], [], [], [dict(name='world', kind='static', pose=[0, 0, 0, 0, 0, 0, 1])], []
    cache = {}
    if cfg.get('start_over', 'path') not in ('path', 'path start', 'path first'):
        raise ValueError(f"start_over={cfg['start_over']!r}: only 'path', 'path start' and 'path first' are known (tools/run.py: over)")
    hand, *arm = hand_models(cfg, arm)
    objects = cfg['objects']+[dict(name='gripper', model=hand, at=[0, 0, 0], hand=i) for i in range(cfg.get('hands', 1))]
    if arm:
        for side in range(cfg.get('hands', 1)):
            objects.append(dict(name='arm', model='franka_arm', at=[0, 0, 0], side=side))
    for ob in objects:
        path = models.path(ob['model'])
        if path not in cache:
            nodes, materials = load_model(path)
            if 'hand' in ob and tips(cfg, bool(arm) and hand == 'franka_hand'):
                nodes = longer(nodes, tips(cfg))
            base = len(mats)
            for m in map(seen_through, materials):
                if m['image'] is not None:
                    texs.append(m['image'])
                mats.append(dict(m, tex=len(texs)-1 if m['image'] is not None else -1))
            cache[path] = nodes, base
        nodes, base = cache[path]
        R, T = frame(ob)
        dynamic = None
        if 'followers' in ob:
            if (cfg.get('cables') or cfg.get('sheets') or any('followers' in b for b in bodies)
                    or 'mass' in ob or any(n['extras'].get('joint') for n in nodes)):
                raise ValueError('One array of passive enclosed followers can use the cable/sheet rendering slot')
            dynamic = len(bodies)
            bodies.append(dict(name=ob['name'], kind='cable', pose=[0,0,0,0,0,0,1],
                               followers=ob['followers'], origin=T.tolist()))
        elif ob.get('thread_fixed') or ob['name'] == cfg.get('pinboard', {}).get('board'):
            # Keep the fixed insert identifiable for its special contact.
            if 'mass' in ob or any(n['extras'].get('joint') for n in nodes):
                raise ValueError('A fixed insert is a single fixed body')
            dynamic = len(bodies)
            bodies.append(dict(name=ob['name'], kind='static', pose=[*T,*mat_quat(R)], mu=ob.get('friction',.5)))
        elif 'mass' in ob:
            dynamic = len(bodies)
            bodies.append(dict(name=ob['name'], kind='free', pose=[*T, *mat_quat(R)], mass=ob['mass'],
                               mu=ob.get('friction', .5), roll=ob.get('roll', 0.), glide=ob.get('glide')))
            tied = [n['extras'].get('joint') in ('hinge', 'slide') for n in nodes]             # lids and buttons of a loose thing weigh by themselves
            if any(tied):
                bodies[-1]['group'] = ob['name']
            dense = 1.
            if 'dense' in ob:                            # {material: g/cm3} of a thing made of several, each closed part of one: only their ratio counts, the mass stays
                dense = np.concatenate([[ob['dense'][mats[base+i]['name']] for i in n['mat']] for n, own in zip(nodes, tied) if not own])
            vol, com, I = mass_properties(np.concatenate([n['pos'] @ n['r'].T+n['t'] for n, own in zip(nodes, tied) if not own]), dense)
            bodies[-1].update(com=com.tolist(), inertia=(I*ob['mass']/vol).tolist(), volume=vol)
        own = {n['name']: n for n in nodes}

        def depth(n, most=9):                            # a flap on a lid, a lever on a door: its node says on= the name of the other one, which has to come first
            if n['extras'].get('on') is None:
                return 0
            if n['extras'].get('joint') not in ('hinge', 'slide') or own.get(n['extras']['on'], {'extras': {}})['extras'].get('joint') not in ('hinge', 'slide') or not most:
                raise ValueError(f"{ob['name']}/{n['name']} is on={n['extras']['on']!r}: both have to be hinges or slides of this thing, and not in a ring")
            return 1+depth(own[n['extras']['on']], most-1)
        body_threads = {}
        for nd in sorted(nodes, key=depth):
            pos, tri = weld(nd['pos'])
            if not closed(tri):
                raise ValueError(f"{ob['name']}/{nd['name']} is not a closed solid")
            joint = nd['extras'].get('joint')
            if 'hand' in ob:
                body = (nd['name'] if nd['name'].startswith('jaw') else 'hand')+('2' if ob['hand'] else '')
                k = next((i for i, b in enumerate(bodies) if b['name'] == body), None)
                if k is None:
                    k = len(bodies)
                    bodies.append(dict(name=body, kind='gripper', hand=ob['hand'], pose=[0, 0, 0, 0, 0, 0, 1], axis=list(nd['extras'].get('axis', [0, 0, 0])), mu=1.))
                r, t = nd['r'], nd['t']
            elif joint == 'link':                        # posed by the arm's joint angles
                k, r, t = len(bodies), nd['r'], nd['t']
                bodies.append(dict(name=('left/' if ob['side'] else '')+nd['name'], side=ob['side'], kind='link', pose=[0, 0, 0, 0, 0, 0, 1], mu=.4))
            elif joint in ('hinge', 'slide'):
                j = {**dict(density=600., damping=.05, friction=.12, mu=.35, stiffness=0., rest=0.), **nd['extras'], **ob.get('joints', {}).get(nd['name'], {})}
                k = len(bodies)
                vol, com, I = mass_properties(nd['pos'])
                axis, on = np.array(j['axis'], float), dynamic
                if 'on' in j:                            # drawn, like every part, with all joints at 0
                    o, on = own[j['on']], next(i for i, b in enumerate(bodies) if b['name'] == f"{ob['name']}/{j['on']}")
                    B, pivot = o['r'].T @ nd['r'], o['r'].T @ (nd['t']-o['t'])
                else:
                    B, pivot = nd['r'] if dynamic else R @ nd['r'], nd['t'] if dynamic else R @ nd['t']+T          # of a loose thing: in its own frame
                scale = j['mass']/vol if 'mass' in j else j['density']
                q0 = np.radians(j['angle']) if 'angle' in j else j.get('q0', 0.)
                bodies.append(dict(name=f"{ob['name']}/{nd['name']}", kind=joint, group=ob['name'], pivot=pivot.tolist(), axis=(B @ axis).tolist(),
                                   local_axis=axis.tolist(), base=mat_quat(B).tolist(), q0=q0, limits=list(j['limits']), mass=scale*vol, com=com.tolist(),
                                   inertia=(I*scale).tolist(), damping=j['damping'], friction=j['friction'], mu=j['mu'], stiffness=j['stiffness'], spring=j['rest']))
                turn = np.r_[axis*np.sin(q0/2), np.cos(q0/2)] if joint == 'hinge' else np.r_[0, 0, 0, 1.]
                bodies[-1]['pose'] = [*(pivot+(B @ axis*q0 if joint == 'slide' else 0)), *mat_quat(B @ quat_mat(turn))]
                if on:
                    bodies[-1]['on'], p, o = on, bodies[-1]['pose'], np.array(bodies[on]['pose'])
                    r, t = (R, T) if 'on' not in j else (quat_mat(o[3:]), o[:3])
                    bodies[-1]['pose'] = [*(r @ p[:3]+t), *mat_quat(r @ quat_mat(np.array(p[3:])))]
                for key in ('hold', 'at', 'near', 'key', 'keyed', 'toggle', 'bottom'):                              # a catch, see materials.catch
                    if key in j:
                        bodies[-1][key] = j[key]
                r, t = np.eye(3), np.zeros(3)
            elif 'followers' in ob:
                k, r, t = dynamic, R @ nd['r'], R @ nd['t']+T
            elif dynamic is not None:
                k, r, t = dynamic, nd['r'], nd['t']
            else:
                k, r, t = 0, R @ nd['r'], R @ nd['t']+T
            if 'thread' in nd['extras']:
                th = nd['extras']['thread']
                if np.allclose(r, np.eye(3), atol=1e-6) and np.linalg.norm(t) > 1e-9:
                    from engine.threads import transform_spec
                    th = transform_spec(th, t.tolist())
                body_threads.setdefault(k, []).append(th)
            P = nd['pos'] @ r.T+t
            parts.append(dict(name=f"{ob['name']}/{nd['name']}", body=k, tris=len(P)))
            tris.append((P, nd['nrm'] @ r.T, nd['uv'], nd['mat']+base, np.full(len(P), k), np.full(len(P), len(parts)-1)))
        if body_threads:
            from engine.threads import merge_specs
            for k, specs in body_threads.items():
                if k == 0 and 'model_thread' in bodies[0]:
                    continue                             # world can host at most one static thread (metric_stool / bench)
                bodies[k]['model_thread'] = merge_specs(specs)
    allowed(cfg.get('passing', {}), bodies)
    cable = None
    if cfg.get('cables'):
        k, first, sets = len(bodies), 0, []
        bodies.append(dict(name='cable', kind='cable', pose=[0, 0, 0, 0, 0, 0, 1]))
        profile = any('profile' in c for c in cfg['cables'])
        for i, c in enumerate(cfg['cables']):
            d = cable_nodes(c, bodies)
            n = len(d['x'])
            tex, lengths = -1, None
            if 'jacket' in c:
                image, repeat, *relief = c['jacket']
                if repeat <= 0:
                    raise ValueError('Cable jacket repeat must be positive')
                tex = len(texs)
                texs.append(image)
                lengths = np.asarray(d['node'])[:-1, 2]/repeat
            radius = np.asarray(d['node'])[:,1] if profile else c['radius']
            P, N, U = tube(first, n, radius, ridge=c.get('ridge', 0.), lengths=lengths)
            if lengths is not None and relief:
                # Axial relief in metres, one height per texture column. Keep end caps unchanged.
                height, = relief
                slope = np.gradient(height, repeat/len(height))
                N[...,0] -= np.interp(U[...,0],np.arange(len(height))/len(height),slope,period=1)*(P[...,0] > 0)
                N /= np.linalg.norm(N,axis=2,keepdims=True)
            lin = [(x/12.92 if x <= .04045 else ((x+.055)/1.055)**2.4) for x in c.get('rgb', (.9, .9, .88))]
            mats.append(dict(name=f'cable_{i}', rgb=lin, rough=c.get('rough', .45), metal=0., emit=np.zeros(3), image=None, tex=tex))
            tris.append((P, N, U, np.full(len(P), len(mats)-1), np.full(len(P), k), np.full(len(P), len(parts))))
            parts.append(dict(name=c.get('name', f'cable_{i}'), body=k, tris=len(P)))
            sets.append(d)
            first += n
        c = cfg['cables'][0]
        cable = {key: sum((d[key] for d in sets), []) for key in sets[0]}
        cable.update(profile=profile, first=np.cumsum([0]+[len(d['x']) for d in sets]).tolist(), friction=c.get('friction', .5), damping=c.get('damping', .01), drag=c.get('drag', .3))
    pos, nrm, uv, mat, body, part = (np.concatenate(x) for x in zip(*tris))
    # Ceiling tubes are sampled explicitly as downward-facing rectangles.
    lights = []
    for i, p in enumerate(parts):
        sel = part == i
        e = np.asarray(mats[mat[sel][0]]['emit'])
        if e.max() > 5:
            lo, hi = pos[sel].reshape(-1, 3).min(0), pos[sel].reshape(-1, 3).max(0)
            lights.append([*(lo+hi)[:2]/2, lo[2]-1e-4, *(hi-lo)[:2]/2, *e])
    M = np.array([[*m['rgb'], m['rough'], m['metal'], *m['emit'], m['tex']] for m in mats], np.float32)
    out.parent.mkdir(exist_ok=True)
    arrays = {f'tex{i}': np.asarray(t, np.uint8) for i, t in enumerate(texs)}
    with open(out, 'wb') as f:
        np.savez(f, pos=pos.astype(np.float32), nrm=nrm.astype(np.float32), uv=uv.astype(np.float32), mat=mat.astype(np.int32),
                 body=body.astype(np.int32), part=part.astype(np.int32), materials=M, lights=np.array(lights, np.float32),
                 meta=json.dumps(dict(title=cfg['title'], exposure=cfg.get('exposure', 0.), bodies=bodies, cable=cable,
                                      parts=parts, materials=[m['name'] for m in mats], ntex=len(texs), **{k: cfg[k] for k in ('start_over', 'marks') if k in cfg})), **arrays)
    print(f'{out.name.split(".")[0]}: {len(pos)} triangles, {len(parts)} closed parts, {len(bodies)} bodies, {len(texs)} textures, {len(lights)} lights;',
          ', '.join(f"{b['name']} {b['mass']:.3f} kg" for b in bodies if 'mass' in b))


if __name__ == '__main__':
    for name in sys.argv[1:]:
        print(load(name)[1])
