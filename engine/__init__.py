"""Load the engine library and step, reset or render a simulation.

    e = Engine('cup_microwave', batch=64)
    e.render([dict(eye=..., target=..., fov_px=380)], (640, 512))   # uint8 images

Rendering and contact use the same closed meshes, prepared by engine.compile.
"""
import ctypes as C
import json
from pathlib import Path
import signal
import sys
import threading
import zlib

import numpy as np

from .limits import BROKEN, RUNAWAY, broken

from engine import features, lighting, reel
from engine.compile import HAND, load, mat_quat, quat_mat
from engine.franka import HIGH, Arm, PairArms, Recorded, poses
from engine.materials import ROLL
from engine.liquid import Liquid
from engine.grains import Loose
from engine.soft import Soft
from .bindings import Body, Camera, F, HERE, I, MANY, MAX_BODY, MAX_PAIR, MAX_TIE, P, Pair, Params, built, library, ptr
from .cameras import GLOVE, PANDA, YAM, camera, look_at
from .collision_pairs import REACHING, fits, meet, near_base
from .gpu import ALONE, GPU, MPS, card, cpu, patient, seat, share, takers, wait

if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))


KINDS = dict(static=0, free=1, hinge=2, gripper=3, slide=4, cable=5, link=6)
DEFAULTS = dict(rigid_margin=.0005, fixed_steps=0, dt=.01, substeps=10, searches=5, iterations=4, relax=2, cable_loops=4, contact_hz=125, contact_zeta=10, pad_hz=60, contact_k=1e7, slop=2e-6, max_push=2,
                servo_hz=15, max_force=60, max_torque=8, gap_k=15000, invm_gap=1/.3, max_pinch=40, max_gap=.095, max_lin=.55, max_ang=3,
                max_jaw=.25)
WAIT = -9.
DIAG = 'deepest contacts pinch bump arm raw overflow cable'.split()


def weld_parts(pos, part):
    """Vertex numbers shared inside each closed part."""
    key = np.concatenate([np.rint(pos.reshape(-1, 3).astype(float)/4e-6), np.repeat(part, 3)[:, None]], 1).astype(np.int64)
    _, index = np.unique(key, axis=0, return_inverse=True)
    return index.reshape(-1).astype(np.int32)


class Engine:
    def __init__(self, name, batch=1, bake=True, arm=None, grip=1., **params):
        """grip: all friction between bodies times this. arm: a Franka holds the hand, dict(base=(x, y, z, yaw), q=its joint angles somewhere near the start).
        A sim made from a Franka's own recording has one anyway, driven by the recorded joint angles: scene['arm']; `arm` replaces it."""
        self.h, self.points = None, {}
        wait()
        self.sim, self.path = load(name, arm is not None)
        z = np.load(self.path)
        self.meta = json.loads(str(z['meta']))
        self.batch, self.bodies = batch, self.meta['bodies']
        self.names = [b['name'] for b in self.bodies]
        for o in self.sim.scene['objects']:              # what moves by itself: the speed (degrees or metres a second) stands in the sim, not in the compiled file
            for joint, j in o.get('joints', {}).items():
                if 'motor' in j:
                    b = self.bodies[self.names.index(f"{o['name']}/{joint}")]
                    motor = j['motor']
                    rpm,trigger,stall = (float(motor[k]) for k in ('rpm','trigger','stall'))
                    if ('drive' in j or b['kind'] != 'hinge' or 'mass' not in o or
                            not np.isfinite([rpm,trigger,stall]).all() or not rpm or not trigger or stall <= 0 or
                            b.get('stiffness') or b.get('hold')):
                        raise ValueError('A pressure motor needs a loose handle, a plain hinge, signed rpm and trigger N, and positive stall Nm')
                    b.update(drive=rpm*np.pi/30,trigger=trigger,stall=stall,endless=1)
                if 'drive' in j:
                    b = self.bodies[self.names.index(f"{o['name']}/{joint}")]
                    b.update(drive=np.radians(j['drive']) if b['kind'] == 'hinge' else j['drive'], period=j.get('period', 0.), endless=int(j.get('endless', False)))
        self.features = features.pack(self)
        if self.sim.scene.get('metric_contacts') or any('recess' in b for b in self.bodies) or any(
                o.get('thread_fixed') or o.get('thread')
                or o.get('seat') or o.get('thread_mu')
                or any('thread' in j for j in o.get('joints', {}).values())
                for o in self.sim.scene['objects']):
            from .threads import configure
            configure(self)
        from . import gears
        gears.configure(self)
        order = np.argsort(z['body'], kind='stable')
        a = {k: np.ascontiguousarray(z[k][order]) for k in ('pos', 'nrm', 'uv', 'mat', 'body', 'part')}
        a['uv'] = a['uv'].astype(np.float32)
        tex = [np.ascontiguousarray(z[f'tex{i}']) for i in range(self.meta['ntex'])]
        mats, lights = z['materials'].astype(np.float32), z['lights'].astype(np.float32)
        exposure = self.meta['exposure']
        look = {**lighting.LOOK, **self.sim.scene.get('lighting', {})}
        lighting.balance(look['key'], lights, self.work())
        self.soft = Soft(self.sim.scene['sheets'], a, self.bodies, mats, tex) if self.sim.scene.get('sheets') else None
        if self.soft:
            mats = self.soft.mats
            self.names.append('sheets')
        if (self.sim.scene.get('grains') or self.sim.scene.get('liquid')) and (self.soft or self.meta['cable'] or self.sim.scene.get('grains') and self.sim.scene.get('liquid')):
            raise ValueError('grains or a liquid cannot be in a scene with cables, sheets or elastic parts, nor with each other')
        self.loose = Loose(self.sim.scene['grains'], a, self.bodies, mats) if self.sim.scene.get('grains') else None
        if self.loose:
            mats = self.loose.mats
            self.names += self.loose.names
        self.liquid = Liquid(self.sim.scene['liquid'], a, self.bodies, mats) if self.sim.scene.get('liquid') else None
        if self.liquid:
            mats = self.liquid.mats
            self.names.append(self.liquid.name)
        dims = np.array([[t.shape[1], t.shape[0]] for t in tex], np.int32).reshape(-1, 2)
        texels = (P*max(1, len(tex)))(*[t.ctypes.data for t in tex])
        index = weld_parts(a['pos'], a['part'])
        tied = self.together()
        self.pin_chain = (0, 0, 0.)
        if 'pin_chain' in self.sim.scene:
            chain = self.sim.scene['pin_chain']
            ids = [self.names.index(name) for name in chain['links']]
            n = len(ids)
            if (n < 4 or n % 2 or ids != list(range(ids[0], ids[0]+n))
                    or any(self.bodies[i]['kind'] != 'free' or i in tied for i in ids)
                    or not 0 < chain['length'] < np.inf):
                raise ValueError('pin_chain needs an even loop of consecutive free bodies and positive pin spacing')
            self.pin_chain = ids[0], n, chain['length']/2
        fits(self.bodies, len(a['pos']), self.pin_chain[1])
        moving = sum(1 << i for i, b in enumerate(self.bodies) if b['kind'] in ('free', 'gripper', 'cable', 'link'))
        followers = next((i for i,b in enumerate(self.bodies) if 'followers' in b), 0)
        self.cable = self.meta['cable']
        self.bends = (len(self.cable['x']) if self.cable else 0)+(len(self.soft.start) if self.soft else 0)+sum(len(k.start) for k in (self.loose, self.liquid) if k)
        self.lib = library()
        self.reflectance = np.asarray(self.soft.reflectance if self.soft else [.04]*len(mats), np.float32)
        paint = np.column_stack((mats, self.reflectance))
        self.h = self.lib.mesh_create(len(a['pos']), ptr(a['pos']), ptr(a['nrm']), ptr(a['uv']), ptr(a['mat']), ptr(a['body']), ptr(index),
                                      int(index.max())+1, len(self.bodies), len(mats), ptr(paint), len(lights), ptr(lights), len(tex), texels,
                                      ptr(dims), 2.**exposure, (C.c_uint*(MAX_BODY//32))(*(moving >> i & 0xffffffff for i in range(0, MAX_BODY, 32))), batch,
                                      self.names.index('cable') if self.cable else self.names.index('sheets') if self.soft else followers,
                                      self.names.index('sheets') if self.cable and self.soft else 0)
        if not self.h:
            raise RuntimeError(self.lib.mesh_error().decode())
        self.see(look)
        if followers:
            b = self.bodies[followers]
            spec = b['followers']
            i = self.names.index(spec['source'])
            src = self.bodies[i]
            step = np.array(spec['step'], np.float32)
            if (src['kind'] != 'hinge' or 'on' in src or step.shape != (3,) or
                    not np.isfinite(step).all() or np.linalg.norm(step) < 1e-6):
                raise ValueError('followers need a fixed-axis hinge and a nonzero world step')
            data = np.array([*b['origin'], *step, *src['pose'][3:]], np.float32)
            self.check(self.lib.mesh_followers(self.h, i, ptr(data)))
        self.mats, self.lights, self.exposure = mats, lights, exposure
        self.rest = np.array([b['pose'] for b in self.bodies], np.float32)
        self.params = {**DEFAULTS, **self.sim.scene.get('physics', {}), **params}
        self.hands = [self.names.index(n) for n in ('hand', 'hand2') if n in self.names]
        own = self.sim.scene.get('arm') if arm is None else None
        if arm is not None and len(self.hands) == 2:
            if len(arm.get('arms', [])) != 2:
                raise ValueError('Two hands need two Franka stands, right then left')
            self.arm = PairArms(batch, arm['arms'])
        else:
            self.arm = Recorded(batch, Path(self.sim.__file__).with_suffix('.npz')) if own else Arm(batch, **arm) if arm is not None else None
        self.lens = own['wrist'] if own else PANDA if self.arm else GLOVE if HAND == 'glove_hand' else YAM
        self.links = [i for i, b in enumerate(self.bodies) if b['kind'] == 'link']
        for b in self.bodies:
            b['mu'] = b.get('mu', .5)*grip
        self.meets, self.inside, self.left = near_base(self) if self.arm else ([0]*9, [], [])
        if self.left:
            print(f'!!! {name}: NO CONTACT between ' + ', '.join(f'{a} and {b}' for a, b in self.left) + f': more than {MAX_PAIR} pairs can touch each other', flush=True)
        self.pairs = [(i, k, b['glide']*grip) for k, b in enumerate(self.bodies) if b.get('glide') for i in range(k) if self.bodies[i]['kind'] == 'static']
        for k,b in enumerate(self.bodies):
            if 'screw' in b and 'thread_mu' in b:
                for i,other in enumerate(self.bodies):
                    if 'screw' in other and other['screw'][0] == -b['screw'][0]:
                        self.pairs.append((min(i,k),max(i,k),b['thread_mu']*grip))
        c = self.cable or dict(friction=0, damping=0, drag=0, x=[], node=[], glue=[], at=[], own=[])
        arrays = [np.array([c['friction']*grip, c['damping'], c['drag'], c.get('profile', False)], np.float32), np.array(c['node'], np.float32), np.array(c['glue'], np.int32),
                  np.array(c['at'], np.float32), np.array(c['own'], np.int32)]
        bodies = (Body*len(self.bodies))(*[self.body(i, b, a, tied) for i, b in enumerate(self.bodies)])
        self.check(self.lib.mesh_physics(self.h, bodies, C.byref(self.pack()), len(c['x']), *map(ptr, arrays)))
        if self.soft:
            self.soft.make(self, bodies, grip)
        if self.loose:
            self.loose.make(self, grip)
        if self.liquid:
            self.liquid.make(self)
        if 'pinboard' in self.sim.scene:
            from engine.strands import attach_board
            attach_board(self, self.sim.scene['pinboard'])
        self.reset()
        if bake is True:
            bake = (48, 4) if cpu() else (256, 4)
        if bake:
            source = self.lib.mesh_light_source() if lighting.GB > 0 and hasattr(self.lib, 'mesh_light') else b''
            name = source and lighting.key(source, bake, moving, self.meta['exposure'], *a.values(), index, *tex, mats, lights, self.state()[0][0], self.nodes()[0], *arrays)
            self.lit(name, bake)
            self.light = name

    def work(self):
        """Roughly where things happen: the middle of all that can be moved."""
        p = [b['pose'][:3] for b in self.bodies if b['kind'] in ('free', 'hinge', 'slide')]
        return np.mean(p, 0) if p else np.zeros(3)

    def lit(self, name, bake):
        if not name:
            return self.check(self.lib.mesh_bake(self.h, *bake))
        cells = self.lib.mesh_cells(self.h)
        x = lighting.read(name, cells)
        if x is not None:
            return self.check(self.lib.mesh_light(self.h, ptr(x), 1))
        self.check(self.lib.mesh_bake(self.h, *bake))
        x = np.empty((cells, 4), np.float32)
        self.check(self.lib.mesh_light(self.h, ptr(x), 0))
        lighting.write(name, x)

    def pack(self):
        p = Params(nhand=len(self.hands), hand=(I*2)(*self.hands), nlink=len(self.links), link=(I*18)(*self.links), gravity=(F*3)(0, 0, -9.81))
        for k, v in self.params.items():
            setattr(p, k, type(getattr(p, k))(v))
        if not np.isfinite(p.rigid_margin) or p.rigid_margin <= 0:
            raise ValueError("rigid_margin must be finite and positive")
        p.npair = len(self.pairs)                        # these two rub with this, not with the root of the product
        for k, (i, j, mu) in enumerate(self.pairs):
            p.pairs[k] = Pair(i, j, mu, 0)
        reel.configure(self, p)
        p.chain, p.nchain, p.half_link = self.pin_chain
        p.geared = any('ratio' in b for b in self.bodies)
        p.nfeature, p.features = len(self.features), C.addressof(self.features)
        p.seated = any('bit' in b or 'bearing' in b or 'prevailing' in b for b in self.bodies)
        p.high = (F*7)(*(self.arm.high if isinstance(self.arm, Recorded) else HIGH))
        p.meets = (C.c_uint*18)(*(m & 0xffffffff for m in self.meets))
        p.more = (C.c_uint*54)(*(m >> i & 0xffffffff for m in self.meets for i in (32, 64, 96)))
        p.mount = (F*7)(*(self.arm.mount if self.arm else [0, 0, 0, 0, 0, 0, 1]))
        return p

    def tune(self, **params):
        self.params.update(params)
        self.check(self.lib.mesh_params(self.h, C.byref(self.pack())))

    def together(self):
        """What moves as one because it hangs together by joints, the thing it all sits on first: {body: (its place in Env::tie, that of the first, how many)}, places counted from 1."""
        def root(i):
            return root(self.bodies[i]['on']) if 'on' in self.bodies[i] else i
        groups, out = {}, {}
        for i, b in enumerate(self.bodies):
            if 'on' in b:
                groups.setdefault(root(i), []).append(i)
        for k, others in groups.items():
            for i in [k, *others]:
                out[i] = len(out)+1, 0, 1+len(others)
            for i in [k, *others]:
                out[i] = out[i][0], out[k][0], out[i][2]
        if len(out) > MAX_TIE:
            raise ValueError(f'{len(out)} bodies hang on joints of loose things or of other joints, or carry such joints: the engine takes {MAX_TIE} (MAX_TIE)')
        return out

    def body(self, i, b, a, tied):
        on = b.get('on')                                 # a lid of a loose thing, or a joint on a joint: a free body tied to it
        r = Body(kind=KINDS['free' if on else b['kind']], mu=b.get('mu', .5), roll=b.get('roll') or (ROLL if b['kind'] == 'free' else 0.), hand=b.get('hand', 0), group=zlib.crc32(b.get('group', '').encode()) >> 1, base=(F*4)(0, 0, 0, 1))
        r.prevailing = b.get('prevailing',0.)
        r.bit, r.recess = b.get('bit', 0), b.get('recess', 0.)
        if 'screw' in b:
            r.pitch, r.radius, r.span = b['screw']
            r.grid_x,r.grid_y = b.get('thread_grid',(0.,0.))
            r.dx,r.dy = b.get('thread_xy',(0.,0.))
            r.down = b.get('thread_down',False)
            if 'ridge' in b:
                r.dx,r.dy,r.down,r.start,r.depth,r.crest,r.arc,r.fade,r.face_z = b['ridge']
                r.pilot = b.get('pilot', 0.)
            elif 'face_z' in b:
                r.face_z = b['face_z']
            r.zthread, r.slope = b.get('zthread', 0.), b.get('slope', .577350269)
            if 'bearing' in b:
                r.seat, r.bearing, r.bolt_k, r.seat_k, r.seat_mu = b['bearing']
        if b['kind'] == 'gripper':                       # the hand carries the arm's reflected inertia
            sel = np.isin(a['body'], [i for i, x in enumerate(self.bodies) if x['kind'] == 'gripper' and x['hand'] == b['hand']])
            com = a['pos'][sel].reshape(-1, 3).mean(0) if HAND == 'gripper' or self.arm else np.array([0, .0123, .0719])      # the glove weighs like the gripper
            m, inertia = 1.5, np.eye(3)*.008
            r.axis = (F*3)(*b['axis'])
        elif b['kind'] in ('static', 'cable', 'link'):
            name = b['name'].removeprefix('left/')
            if b['kind'] == 'link' and name[-1:] in '1234567':
                r.hand, r.group = 8*b.get('side', 0)+int(name[-1]), int(name in REACHING)      # which arm, and which of its seven links
            return r
        else:
            m, com, inertia = b['mass'], np.array(b['com']), np.array(b['inertia'])
        inverse = np.linalg.inv(inertia)
        if b['kind'] in ('hinge', 'slide'):
            axis = np.array(b['local_axis'])
            arm = com-axis*(axis @ com)
            if on:
                r.on, r.slides = on, b['kind'] == 'slide'
            else:
                inverse = np.eye(3)/(m if b['kind'] == 'slide' else axis @ inertia @ axis+m*arm @ arm)
            if b.get('toggle'):
                index = sum(bool(other.get('toggle')) for other in self.bodies[:i])
                if (index >= 12 or b['kind'] != 'slide' or b.get('key') or b.get('drive')
                        or not b.get('hold', 0) > 0 or not b['limits'][0] <= b['bottom'] < b['at'] < b['limits'][1]):
                    raise ValueError('toggle needs a passive slide, positive drag, lo <= bottom < at < hi and at most 12 cams')
                r.key, r.keyed = -1-2*index, b['bottom']
            if b.get('hold'):
                r.hold, r.at, r.near = b['hold'], b.get('at', b['q0']), b.get('near', .002 if b['kind'] == 'slide' else .02)
                if b.get('key'):
                    r.key, r.keyed = self.names.index(b['key']), b.get('keyed', .003)
            turn = np.r_[axis*np.sin(b['q0']/2), np.cos(b['q0']/2)] if b['kind'] == 'hinge' else [0, 0, 0, 1]
            r.pivot, r.axis = (F*3)(*b['pivot']), (F*3)(*b['axis'])
            r.base = (F*4)(*mat_quat(quat_mat(b['base']) @ quat_mat(turn)))
            r.driver, r.ratio, r.tooth = b.get('driver', 0), b.get('ratio', 0.), b.get('tooth', 0.)
            if 'stall' in b:
                r.trigger,r.stall = b['trigger'],b['stall']
            r.drive, r.period, r.endless = b.get('drive', 0.), b.get('period', 0.), b.get('endless', 0)
            r.rest, (r.lo, r.hi), r.damping, r.friction, r.stiffness, r.spring = b['q0'], b['limits'], b['damping'], b['friction'], b['stiffness'], b['spring']
        place = tied.get(i)
        if place:
            r.tie, r.root, r.many = place
        r.invm, r.com, r.I, r.invI = 1/m, (F*3)(*com), (F*9)(*inertia.ravel()), (F*9)(*inverse.ravel())
        return r

    def vertices(self, body):
        """Every mesh vertex of a body, in its own frame."""
        if body not in self.points:
            z = np.load(self.path)
            self.points[body] = np.unique(z['pos'][z['body'] == body].reshape(-1, 3), axis=0).astype(float)
        return self.points[body]

    def reset(self, goal=None):
        """Rest poses, with every hand at a goal: (hands, 8) or (batch, hands, 8), pose (xyz + xyzw) and jaw gap.
        Return the targets to hold while settling. An object can keep the jaws farther apart (holding) than the commanded gap (squeeze)."""
        if goal is None:
            goal = [[.1+.4*k, -.15, .5, 0, 0, 0, 1, .08] for k in range(len(self.hands))]
        command = np.broadcast_to(goal, (self.batch, len(self.hands), 8)).astype(float)
        goal = command.astype(np.float32)
        x = np.zeros((self.batch, len(self.bodies), 14), np.float32)
        x[:, :, :7] = self.rest
        if self.arm:
            goal, poses = self.arm.start(goal)
            x[:, self.links, :7] = poses[..., :7]
        shift = 0
        for i, b in enumerate(self.bodies):
            if b['kind'] in ('hinge', 'slide'):
                x[:, i, 13] = b['q0']
                if b.get('toggle'):
                    if b['q0'] > b['at']:
                        x[:, 0, 13] += 1 << shift
                    shift += 2
            if b['kind'] == 'gripper':
                x[:, i, :7], x[:, i, 13] = goal[:, b['hand'], :7], np.maximum(goal[:, b['hand'], 7], self.sim.scene.get('holding', 0))
        self.set_state(x)
        if self.cable:
            n = np.zeros((self.batch, len(self.cable['x']), 6), np.float32)
            n[..., :3] = self.cable['x']
            self.set_nodes(n)
        if self.soft:
            self.lay()
        if self.loose:
            self.loose.reset()
        if self.liquid:
            self.liquid.reset()
        if 'squeeze' in self.sim.scene:
            command[..., 7] = self.sim.scene['squeeze']
        return command

    def stand(self, base, k=slice(None)):
        """The arm of these copies stands on another base (4, 4) from the next reset on."""
        a, foot = self.arm, self.arm.under[0, 2] != -9
        a.base, a.under = np.array(a.base), np.array(a.under)
        a.base[k] = base
        a.inverse = np.linalg.inv(a.base)
        if foot:
            a.under[k] = poses(a.base[k])

    def lay(self):
        """All sheets as at the start."""
        self.soft.reset()

    def set_nodes(self, x):
        """Set cable nodes. Restore soft state separately with soft.set."""
        if self.soft and np.shape(x)[1] == self.bends:
            x = x[:, :len(self.cable['x'])]
        x = np.ascontiguousarray(x, np.float32)
        assert x.shape == (self.batch, len(self.cable['x']), 6)
        self.check(self.lib.mesh_nodes(self.h, ptr(x), 1))

    def nodes(self):
        """Cable nodes followed by all sheets in self.soft.parts order, or all grains, or the particles of the liquid: (batch, nodes, 6), position and velocity."""
        if self.loose or self.liquid:
            return np.stack([(self.loose or self.liquid).nodes(k) for k in range(self.batch)])
        x = np.empty((self.batch, self.bends, 6), np.float32)
        self.check(self.lib.mesh_nodes(self.h, ptr(x), 0))
        return x

    def set_state(self, x):
        x = np.ascontiguousarray(x, np.float32)
        assert x.shape == (self.batch, len(self.bodies), 14)
        self.check(self.lib.mesh_set(self.h, ptr(x)))

    def state(self):
        """Per body: mesh pose, velocity of the centre of mass, spin, hinge angle or gap. And diagnostics of the last tick."""
        x, d = np.empty((self.batch, len(self.bodies), 14), np.float32), np.empty((self.batch, 8), np.float32)
        self.check(self.lib.mesh_get(self.h, ptr(x), ptr(d)))
        return x, d

    def residuals(self):
        """Peak accepted imbalance since reset or set_state, (batch, 2, 3).
        Linear (m/s) and angular (rad/s) rows each hold magnitude, mover
        index and zero-based tick. Mover MAX_BODY+i packs free cable nodes
        2*i and 2*i+1 in free-node order. Frozen ticks do not advance time.
        """
        out = np.empty((self.batch, 2, 3), np.float32)
        self.check(self.lib.mesh_residuals(self.h, ptr(out)))
        return out

    def contacts(self, env=0):
        """Rows of (body a, body b, point, normal towards a, impulse in N s per substep, friction impulse, gap in m, below 0 an overlap)."""
        out, n = np.empty((MANY, 13), np.float32), C.c_int()
        self.check(self.lib.mesh_contacts(self.h, env, ptr(out), C.byref(n)))
        return out[:n.value].copy()

    def crowd(self, env=0):
        """What the search for contacts has to look at, fullest pair first: (body a, body b, points and edges of a that may touch b), and for that pair the piece
        of the scenery behind it: (its name, the longest side of its triangles there in m) or None. A large triangle that stands at an angle has many things in its box."""
        out, at, n, m = np.empty((2*MAX_PAIR, 3), np.float32), np.empty((64, 3), np.float32), C.c_int(), C.c_int()
        self.check(self.lib.mesh_crowd(self.h, env, ptr(out), ptr(at), C.byref(n), C.byref(m)))
        out, at = out[:n.value].astype(int), at[:m.value]
        rows, piece = [(self.names[a], self.names[b], int(k)) for a, b, k in out[np.argsort(-out[:, 2], kind='stable')] if k], None
        if rows and self.names[0] in rows[0][:2]:
            z = np.load(self.path)
            still = np.flatnonzero(z['body'] == 0)
            p = z['pos'][still].reshape(-1, 3, 3)
            lo, hi = p.min(1)-.008, p.max(1)+.008
            size = np.linalg.norm(hi-lo, axis=1)
            inside = sum(np.all((lo < x) & (x < hi), 1).astype(int) for x in at)
            k = int(np.argmax(inside*1000+size)) if inside.any() else None
            if k is not None:
                piece = json.loads(str(z['meta']))['parts'][int(z['part'][still[k]])]['name'], float(np.linalg.norm(p[k]-np.roll(p[k], 1, 0), axis=1).max())
        return rows, piece

    def step(self, goals, log=False):
        """goals: (ticks, batch, hands, 8) pose and gap of each hand, one per 10 ms. A gap of WAIT freezes that copy for the tick.
        log: returns every tick's states (ticks, batch, bodies, 14), cable nodes followed by sheet nodes, or grains, or particles (.., 3) and diagnostics (.., 8)."""
        g = np.ascontiguousarray(goals, np.float32)
        assert g.shape[1:] == (self.batch, len(self.hands), 8)
        if self.arm:
            g = self.arm.along(g, self.lib)
        if not log:
            self.check(self.lib.mesh_step(self.h, ptr(g), len(g), None, None, None))
            return self.soft and self.soft.full()
        n = len(g), self.batch
        x, d, c = (np.empty((*n, *k), np.float32) for k in ((len(self.bodies), 14), (8,), (self.bends, 3)))
        self.check(self.lib.mesh_step(self.h, ptr(g), len(g), ptr(x), ptr(d), ptr(c)))
        if self.soft:
            self.soft.full()
        gone = d[..., DIAG.index('overflow')].astype(int) & BROKEN > 0          # BROKEN in physics_tick.h: the engine has stopped these: what they show since then is their last sound tick
        x[gone] = c[gone] = np.nan
        bad = broken(x, c, self.params['dt']) | ~np.isfinite(d).all(axis=-1)
        flags = d[..., DIAG.index('overflow')]
        if bad.any():
            flags[bad] = np.nan_to_num(flags[bad], nan=0, posinf=0, neginf=0).astype(int) | RUNAWAY
        return x, c, d

    def check(self, rc):
        if rc:
            raise RuntimeError(self.lib.mesh_error().decode())

    def render(self, cameras, size, ss=2, gather=2, *, samples=1):
        """Average samples per subpixel. Extra samples trace more indirect bounces
        before looking up baked light, and replace the single-sample spatial filter.
        """
        if not isinstance(samples, (int, np.integer)) or not 1 <= samples <= 65536:
            raise ValueError('Expected 1 to 65536 samples per subpixel')
        w, h = size
        cams = (Camera*len(cameras))(*[camera(c, size, self.hands, self.lens) for c in cameras])
        for c in cams:
            c.samples = samples
        out = np.empty((len(cameras), h, w, 3), np.uint8)
        self.check(self.lib.mesh_render(self.h, cams, len(cameras), w, h, ss, gather, ptr(out)))
        return out

    def ids(self, cameras, size):
        """What the middle of every pixel shows: the body's number (0: scenery, -1: nothing), and its distance along the ray. (cameras, h, w) each."""
        w, h = size
        cams = (Camera*len(cameras))(*[camera(c, size, self.hands, self.lens) for c in cameras])
        out = np.empty((len(cameras), h, w, 2), np.float32)
        self.check(self.lib.mesh_ids(self.h, cams, len(cameras), w, h, ptr(out)))
        return out[..., 0].astype(int), out[..., 1]

    def dress(self, mats, lights, exposure, glow=(1, 1, 1), lens=None):
        """Other colours, lamps and exposure from the next picture on. glow: factor for the baked light, which stays. lens: dict(soft, room, lamp), None: that of all sims."""
        a, b, c = np.ascontiguousarray(mats, np.float32), np.ascontiguousarray(lights, np.float32), np.array(glow, np.float32)
        assert a.shape == self.mats.shape and b.shape == self.lights.shape
        a = np.column_stack((a, self.reflectance))
        self.check(self.lib.mesh_dress(self.h, ptr(a), len(a), ptr(b), 2.**exposure, ptr(c)))
        self.see(lens)

    def see(self, lens=None):
        l = lens or lighting.LOOK
        self.lib.mesh_lens(self.h, C.byref(lighting.Lens(l['soft'], l['room'], l['lamp'], l.get('saturation', 1.))))

    def texture(self, i, rgb, exact=True):
        """Another picture of the same size as texture i. exact: as at the start, else quicker."""
        rgb = np.ascontiguousarray(rgb, np.uint8)
        self.check(self.lib.mesh_texture(self.h, i, ptr(rgb), rgb.shape[1], rgb.shape[0], int(exact)))

    def place(self, state=None):
        """For pictures only: shows all copies in this state (bodies, 7 or more), or each in its own (copies, bodies, 7 or more), until the next tick or place(). The physics does not notice."""
        x = self.state()[0] if state is None else np.asarray(state, np.float32)
        x = np.broadcast_to(x, (self.batch, *x.shape[-2:]))
        self.check(self.lib.mesh_set_poses(self.h, ptr(np.ascontiguousarray(x[..., :7], np.float32))))

    def close(self):
        if self.h:
            self.lib.mesh_destroy(self.h)
            self.h = None

    __del__ = close
