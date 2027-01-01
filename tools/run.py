"""Replay a sim's recorded demonstration and check its success rule.

    python -m tools.run cup_microwave apple_out ...            pass or fail, one line each
    python -m tools.run cup_microwave -v                  with a table over time
    python -m tools.run cup_microwave --film OUT_DIR      also a video and a contact sheet; real footage beside it when found
    python -m tools.run cup_microwave --look OUT.png      only the views at the start
    python -m tools.run cup_microwave --arm               the Franka repeats it, as found by tools.retarget
    python -m tools.run cup_microwave -v --until 6.5      only the first 6.5 s, for tuning a grip; also with --arm and --film. Says UNTIL, never PASS

The arm plays the saved tool calls, or the path at 100 Hz for older scenes. Without --arm, use the scene’s demo() if available.
"""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from engine.observations import Grains, Water
from engine.observations import Sheet
from engine.compile import frame, mat_quat, quat_mat
from engine import DIAG, patient
from engine.gpu import cpu
from engine.limits import FATAL, SOLVE_LIMIT, SOLVE_RECOVERED, SOLVE_WARNINGS, broken
from engine.success import find, in_hand, last_hold, other_first
from engine.pose import UMI_TO_CANON
from engine.penetration import LONG, through
from tools.jaw_overlap import MOST, sunk

SIMS = Path(__file__).resolve().parents[1]/'sims'
BY_HAND = Path(__file__).with_name('carried_objects.json')
CARRIED = .03                                             # m in the hand; honest wins 5 cm and more, shoved and knocked things under 2 cm
DATA = Path(os.environ.get('SIM_DATA', Path(__file__).resolve().parents[1]/'data'))


def demo(name):
    """Use the scene’s editable script when present, otherwise the saved path."""
    sim = find(name)
    if hasattr(sim, 'demo'):
        g = np.asarray(sim.demo(), np.float32)
        return np.arange(len(g))/100, g
    with np.load(SIMS/name/f'{name}.npz') as saved:
        return saved['t'], saved['goals']


def arm_demo(name, calls=False):
    """Fitted path and stand. For a replay also read the tool calls, if present."""
    with np.load(SIMS/name/f'{name}.npz') as z:
        path = z['t'], z['goals'], json.loads(str(z['arm']))
        if not calls:
            return path
        if 'calls' not in z:
            return *path, None
        actions = json.loads(str(z['calls']))
        if not isinstance(actions, list):
            raise ValueError('expected a list of tool calls')
        return *path, actions


def path(keys, soft=.12):
    """Goals of one hand from keys (time, position, rotation matrix, gap): straight between keys, corners rounded over `soft` seconds."""
    q = np.array([mat_quat(np.asarray(k[2], float)) for k in keys])
    for i in range(1, len(q)):
        q[i] *= 1 if q[i] @ q[i-1] >= 0 else -1
    x = np.column_stack([[k[1] for k in keys], q, [k[3] for k in keys]])
    t = np.arange(round(keys[-1][0]*100)+1)/100
    shifts = np.linspace(-soft, soft, 25)
    g = np.mean([[np.interp(t+d, [k[0] for k in keys], c) for c in x.T] for d in shifts], 0).T
    g[:, 3:7] /= np.linalg.norm(g[:, 3:7], axis=1, keepdims=True)
    return g[:, None]


class Replay:
    """What happened in one environment, with the measurements success rules are made of."""

    def __init__(self, e, states, nodes, t, env=0):
        self.env = env
        self.e, self.states, self.nodes, self.t = e, states, nodes, t
        self.scene = e.sim.scene

    def index(self, body):
        return self.e.names.index(body)

    def frame(self, name, i=-1):
        """Rotation and origin of a body, or of a fixed object, at tick i."""
        if name in self.e.names:
            s = self.states[i, self.index(name)]
            return quat_mat(s[3:7]/np.linalg.norm(s[3:7])), s[:3].astype(float)
        return frame(next(o for o in self.scene['objects'] if o['name'] == name))

    def sheet(self, name, i=-1):
        """A sheet (scene['sheets']) at tick i, with what rules ask about cloth: engine/observations.py."""
        return Sheet(self, name, i)

    def grains(self, name, i=-1):
        """The grains of one line of scene['grains'] at tick i: how many are in what, engine/observations.py."""
        return Grains(self, name, i)

    def liquid(self, i=-1):
        """The liquid of the scene (scene['liquid']) at tick i: how many ml are in what, engine/observations.py."""
        return Water(self, i)

    def local(self, p, name, i=-1):
        r, t = self.frame(name, i)
        return (np.asarray(p, float)-t) @ r

    def mesh(self, body):
        return self.e.vertices(self.index(body))

    def points(self, body, of=None, i=-1):
        """Every mesh vertex of a body, in the world or in the frame of something else."""
        r, t = self.frame(body, i)
        p = self.e.vertices(self.index(body)) @ r.T+t
        return p if of is None else self.local(p, of, i)

    def released(self, *parts, hands=None, clearance=.020):
        """Every gripper of the sim, open or shut, clear of the named surfaces, including articulated children."""
        from engine.soft import far
        indices = [i for i, name in enumerate(self.e.names)
                   if any(name == part or name.startswith(part+'/') for part in parts)]
        if not indices:
            raise ValueError(f'No bodies for {parts}')
        if not hasattr(self.e, 'release_meshes'):
            self.e.release_meshes = {}
        meshes = self.e.release_meshes
        if any(i not in meshes for i in indices):
            with np.load(self.e.path) as data:
                body, pos = data['body'], data['pos']
                for i in indices:
                    tri = pos[body == i].reshape(-1, 3, 3).astype(float)
                    meshes[i] = tri, tri.min(1), tri.max(1)
        for hand in hands or [h for h in ('hand', 'hand2') if h in self.e.names]:
            gap = self.states[-1, self.index(hand), 13]             # closed jaws count as open when they are clear: what they hold is always near
            axes, centre = self.frame(hand)
            # A wide grasp can leave the midpoint in empty space between the pads.
            pads = centre + np.array([[-.5], [.5]]) * gap * axes[:, 0]
            for i in indices:
                rot, origin = self.frame(self.e.names[i])
                tri, lower, upper = meshes[i]
                if not len(tri):
                    continue
                local = (np.vstack([centre, pads])-origin) @ rot
                for point, limit in zip(local, (clearance, .002, .002)):
                    near = np.all((lower < point+limit) & (upper > point-limit), axis=1)
                    if near.any() and far(point, tri[near]) < limit:
                        return False
        return True

    def tilt(self, body, i=-1, axis=(0, 0, 1)):
        """Degrees between a body's own axis and the vertical."""
        return np.degrees(np.arccos(np.clip((self.frame(body, i)[0] @ np.asarray(axis, float))[2], -1, 1)))

    def speed(self, body, last=.5):
        """Fastest centre of mass in the last seconds."""
        return np.linalg.norm(self.states[-round(last*100):, self.index(body), 7:10], axis=1).max()

    def falls(self, body):
        """Fastest it ever came down, m/s: 1.0 is a drop of 5 cm, 1.4 of 10 cm. `put_down=r.falls('cup') < 1.`: put there, not dropped or thrown.
        What fell, was taken up again and then put there does not count against the try (no text says `without dropping it`): only what comes from its last hold on."""
        v = self.states[:, self.index(body), 9]
        most = max(0., -float(v.min()))
        return max(0., -float(v[last_hold(self, body):].min())) if most > .9 else most

    def poured_by_hand(self, vessel, deg=30, every=4):
        """For how much of the time that a vessel was tipped by more than `deg` it moved with the hand, close to both finger pads: 1 when it is poured, near 0 when it was struck and flew. 0 if it
        never tipped. `held=r.poured_by_hand('bowl') > .8` in every sim that pours. With the hand: no point of it moves faster than 10 cm/s as seen from the hand."""
        i, hands = self.index(vessel), self.e.hands
        s = self.states[::every].astype(float)
        R = np.array([quat_mat(q/np.linalg.norm(q)) for q in s[:, i, 3:7]])
        k = np.flatnonzero(R[1:, 2, 2] < np.cos(np.radians(deg)))+1
        if not len(k):
            return 0.
        p = self.mesh(vessel).astype(float)
        p = p[np.unique(np.linspace(0, len(p)-1, 1500).astype(int))]

        def seen(j, h):
            return (p @ R[j].T+s[j, i, :3]-s[j, h, :3]) @ quat_mat(s[j, h, 3:7]/np.linalg.norm(s[j, h, 3:7]))

        def with_it(j, h):
            now = seen(j, h)
            # A rim pinch puts both pads near the same wall. A grip around
            # the bowl puts them on opposite walls with empty space between.
            half = s[j, h, 13]/2
            near = all(np.linalg.norm(now-[x, 0, 0], axis=1).min() < .02 for x in (-half, half))
            return near and np.linalg.norm(now-seen(j-1, h), axis=1).max() < .10*every/100
        return float(np.mean([any(with_it(j, h) for h in hands) for j in k]))

    def distance(self, a, b, i=-1):
        return np.linalg.norm(self.frame(a, i)[1]-self.frame(b, i)[1])

    def angle(self, body, i=-1):
        """Hinge angle in degrees, or slide travel in metres."""
        q = self.states[i, self.index(body), 13]
        return float(np.degrees(q)) if self.e.bodies[self.index(body)]['kind'] == 'hinge' else float(q)

    def track(self, body):
        return self.states[:, self.index(body), :3]


def strayed(r, name):
    """How far something has ever been from where it began, in m (hinges: degrees). Of a loose thing the point that went farthest counts, so one that was tipped over or turned round has moved too;
    only the spin of a round one (a cup without a handle) about its own upright axis does not count, which nobody sees."""
    i = r.index(name)
    s = r.states[np.unique(np.r_[0:len(r.states):5, len(r.states)-1])].astype(float)[:, i]
    if r.e.bodies[i]['kind'] != 'free':
        u = np.abs(s[:, 13]-s[0, 13]).max()
        return float(np.degrees(u) if r.e.bodies[i]['kind'] == 'hinge' else u)
    R = np.array([quat_mat(q[3:7]/np.linalg.norm(q[3:7])) for q in s])
    p = r.mesh(name).astype(float) @ R[0].T              # as it stood at the start
    mid = np.array([(p[:, k].min()+p[:, k].max())/2 for k in range(3)])          # its axis: a model's origin may lie beside it
    p = p-mid
    a = np.arange(24)*np.pi/24
    wide = np.ptp(p[:, :2] @ np.array([np.cos(a), np.sin(a)]), axis=0)
    p = p[np.unique([f(p @ d) for d in np.random.default_rng(0).normal(size=(40, 3)) for f in (np.argmin, np.argmax)])]
    R = R @ R[0].T
    at = R @ mid+s[:, :3]
    if wide.max() < 1.05*wide.min():                     # round: the shortest turn that leaves its upright axis where it is now
        for k, u in enumerate(R[:, :, 2]):
            v, c = np.array([-u[1], u[0], 0]), u[2]      # z x u
            if c > -.999:
                K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                R[k] = np.eye(3)+K+K @ K/(1+c)
    return float(np.linalg.norm(p @ (R-np.eye(3)).transpose(0, 2, 1)+(at-at[0])[:, None], axis=2).max())


def judge(r, lying=False):
    """Return success and private diagnostics. Every boolean must hold. Numbers only describe what happened.
    A scene's `passing={'cups': .05}` limits how far the hand may nudge something along the way (m, hinges in degrees).
    lying: only whether things lie as the rule wants them, however they came there: for a start, before anybody has carried anything."""
    bad = broken(r.states, r.nodes, getattr(r.e, 'params', {}).get('dt', .01))
    if bad.any():
        return False, dict(stable_physics=False, broken_tick=int(bad.argmax()))
    said = r.e.sim.success(r)
    c = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else round(float(v), 4)) for k, v in said.items()}
    for name, most in r.e.sim.scene.get('passing', {}).items():
        c[f'{name}_only_nudged'] = strayed(r, name) <= most
    ok = all(v for v in c.values() if isinstance(v, bool))
    if ok and getattr(r.e, 'path', None) and any(b['kind'] in ('hinge', 'slide') for b in r.e.bodies):
        worst = through(r.e.path, r.states)              # nobody opens a door by sticking the hand into its middle
        if worst and worst['seconds'] > LONG:
            ok, c['not_through'], c['through_mm'] = False, False, worst['mm']
    things = () if lying else by_hand(r.e.sim)
    if ok and things:                                    # put, take, stand ...: nothing that was shoved or knocked to its place
        rides = lambda n: in_hand(r, n)/max(CARRIED/2, min(CARRIED, np.linalg.norm(r.track(n)[-1]-r.track(n)[0])/2))      # a pan pulled 4 cm: half of that
        if min((max(map(rides, [n] if isinstance(n, str) else n)) for n in things if not isinstance(n, str) or n in r.e.names), default=1) < 1:       # a list inside: any one of these. `by_hand` false in the log means: ended right, but not carried there
            ok, c['by_hand'] = False, False
    if not lying and (first := other_first(r)) is not None:
        c['other_first'] = first                         # only a number: lifts one thing after the other until it finds the right one?
    return ok, c


def by_hand(sim):
    """Things the demonstrations carry (tools/carried_objects.json);
    a list inside the list: any one of these will do ("a green block" where two stand)."""
    name = getattr(sim, '__name__', '') or getattr(sim.success, '__module__', '')
    return _by_hand().get(name.rpartition('.')[2], ())


@lru_cache(1)
def _by_hand():
    return json.loads(BY_HAND.read_text())


def over(path, goals, most=9, more=()):
    """The place above the work above the workspace: over the middle of the recorded path, 20 cm above all that can move. path: a compiled sim.
    most: how far doors and drawers may lift it above the loose things; more: the tops of loose things that the compiled sim lacks.
    A scene with start_over='path': 20 cm above the highest point of the hand's path, where a door or drawer is taller than that (a wall cupboard, a shower); never lower over loose things.
    start_over='path start': as high, but over the place where the path begins. For a tall door whose open leaf stands in the middle of the path.
    start_over='path first': where the path begins, no higher, as the person had the hand. For wall cupboards: 20 cm above the path's highest point the arm does not reach, and two paths of a pair would begin at two heights."""
    z, p = np.load(path), goals[:, 0, :3]
    meta = json.loads(str(z['meta']))
    tops = [(b['kind'], (z['pos'][z['body'] == i].reshape(-1, 3).astype(float) @ quat_mat(np.array(b['pose'][3:7], float)).T+b['pose'][:3])[:, 2].max())
            for i, b in enumerate(meta['bodies']) if b['kind'] in ('free', 'hinge', 'slide')]+[('free', h) for h in more]
    tops = tops or [('free', p[:, 2].min())]             # only a cable or a cloth: it lies where the hand comes down to it
    way = meta.get('start_over')
    if way == 'path first':
        return p[0].astype(float)
    if way in ('path', 'path start'):
        tops = [(k, h if k == 'free' else min(h, p[:, 2].max())) for k, h in tops]
        if all(k != 'free' for k, _ in tops):            # nothing loose to measure from: a dresser may stand anywhere
            most = 9
    top = min(max(h for _, h in tops), most+max([h for k, h in tops if k == 'free'] or [0]))
    return np.r_[p[0, :2] if way == 'path start' else (p.min(0)[:2]+p.max(0)[:2])/2, top+.2]


def seen_from(scene, goals):
    """The way that `over` is to look at: a sim with start_over='path start' may have its own list `work`, whose first place is then where the hand waits (so far off that the wrist picture does not show the thing)."""
    return np.asarray(scene['work'], float)[:, None] if scene.get('start_over') == 'path start' and 'work' in scene else goals


def waits(base, place):
    """The hand of an arm on `base` waiting there: open, fingers straight down."""
    return np.r_[place, mat_quat(base[:3, :3] @ np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.]]) @ UMI_TO_CANON), .08]


def held(e, state, mates=None):
    """The free bodies in the hands of one state (bodies, 14), each with its hand: what the jaws touch, and what lies on that.
    mates: of each free body, those it touches at the start. Without them: what has a box that meets the box of a held one, so also a wok that the held spatula reaches into."""
    points = {i: e.vertices(i) @ quat_mat(state[i, 3:7]).T+state[i, :3] for i, b in enumerate(e.bodies) if b['kind'] == 'free'}
    out = {}
    for h in e.hands if 'holding' in e.sim.scene else ():
        p, r, gap = state[h, :3], quat_mat(state[h, 3:7]), state[h, 13]
        for i, x in points.items():
            y = (x-p) @ r                                # between the pads there may be no vertex: look at the box around each part of it
            near = np.all(y.min(0) < [gap/2, .012, .012]) and np.all(y.max(0) > [-gap/2, -.012, -.012]) and np.ptp(y[:, 0]) < 2
            if near and np.any(np.abs(y[:, 0]) < gap/2+.004):
                out[i] = h
        more = [i for i, k in out.items() if k == h]
        while more:
            k = more.pop(); a = points[k]
            for i, x in points.items():
                if i not in out and (i in mates[k] if mates else np.all(x.min(0) < a.max(0)+.003) and np.all(x.max(0) > a.min(0)-.003)):
                    out[i] = h
                    more.append(i)
    return out


def carry(e, states, old, new, inside=None):
    """States (batch, bodies, 14) with what the hands hold (inside: see held) moved along, from hand goals `old` (hands, 8) to `new` (batch, hands, 8)."""
    states = np.array(states, float)
    for i, h in (held(e, states[0]) if inside is None else inside).items():
        k = e.hands.index(h)
        r0 = quat_mat(np.asarray(old[k][3:7], float))
        for s, n in zip(states, new):
            r = quat_mat(np.asarray(n[k][3:7], float)) @ r0.T
            s[i, :3], s[i, 3:7] = r @ (s[i, :3]-old[k][:3])+n[k][:3], mat_quat(r @ quat_mat(s[i, 3:7]))
    return states


class Progress:
    """A replay can take minutes. Count simulation ticks, estimate remaining wall time."""
    def __init__(self):
        self.began = self.told = time.monotonic()

    def update(self, done, total):
        now = time.monotonic()
        if 0 < done < total and now-self.told >= 30:
            minutes = (now-self.began)*(total-done)/done/60
            print(f'    {done/100:.0f} of {total/100:.0f} s replayed, about {minutes:.0f} min left', file=sys.stderr, flush=True)
            self.told = now


def play(e, goals, each=None, start=None, every=4, at_reset=None, scripted=True):
    """Step through the goals, from the state that start(state) returns. Returns states (ticks, batch, bodies, 14), nodes (ticks, batch, nodes, 3) and diagnostics.
    For numeric replay, e = patient(name, bake=None) skips lighting and is much faster on a CPU. Call e.close() when done."""
    goals = np.asarray(goals, np.float32)
    if goals.ndim == 3:
        goals = np.broadcast_to(goals[:, None], (len(goals), e.batch, *goals.shape[1:]))
    if scripted:
        e.tune(max_lin=3, max_ang=20, max_jaw=1)          # follow people at their own pace; the usual limits are for policies
    e.reset(goals[0])
    if start:
        e.set_state(start(e.state()[0]))
    if at_reset:
        at_reset()
    out, progress = [], Progress()
    if not each:
        for i in range(0, len(goals), 100):               # a second of motion at a time, so that a slow replay can say how far it is
            out.append(e.step(goals[i:i+100], log=True))
            progress.update(i+100, len(goals))
        return [np.concatenate(a) for a in zip(*out)]
    for i in range(0, len(goals), every):                 # each(i): after tick i, for every fourth one
        out.append(e.step(goals[i:i+1], log=True))
        each(i)
        if i+1 < len(goals):
            out.append(e.step(goals[i+1:i+every], log=True))
    return [np.concatenate(a) for a in zip(*out)]


def view(v, width):
    return v if v.get('wrist') or 'pose' in v else dict(eye=v['eye'], target=v['target'], fov_px=width/2/np.tan(np.radians(v['fov'])/2), width=width)


def ffmpeg():
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    from imageio_ffmpeg import get_ffmpeg_exe
    return get_ffmpeg_exe()


def footage(e, t, size):
    """Recorded wrist frames, or None. A scene's `begins`: the second of the recording its path starts at."""
    w, h = size
    slug = e.sim.scene['task']
    for part in DATA.glob('hifi*'):
        d = part/slug.split('_', 1)[1]
        if part.name.replace('_v', '') == slug.split('_')[0] and d.exists():
            hand = json.loads((d/'episode_meta.json').read_text())['active_hand']
            f = d/f'{"left" if hand == "left" else "right"}_hand_up.mp4'
            if not f.exists():
                return None
            raw = subprocess.run([ffmpeg(), '-v', 'error', '-i', str(f), '-vf', f'scale={w}:{h}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                                 capture_output=True, check=True).stdout
            raw = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
            return raw[np.minimum(np.rint((t+e.sim.scene.get('begins', 0))*25).astype(int), len(raw)-1)]


def record(e, goals, path, size, grid, frame, scripted=True):
    """Render fewer frames on the CPU. Still simulate every tick at 100 Hz."""
    w, h = size
    cols, rows = grid
    processor = cpu()
    every = 20 if processor else 4
    last = (len(goals)-1)//every
    marks = set(np.linspace(0, last, 6).astype(int)*every)
    cmd = [ffmpeg(), '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{cols*w}x{rows*h}', '-r', str(100//every), '-i', '-',
           '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    if processor:
        cmd[-1:-1] = ['-threads', '2']
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
        start = None

        def each(i):
            nonlocal start
            pipe.stdin.write(frame(i, i in marks).tobytes())
            if processor and i == 0:
                start = time.monotonic()
            if processor and i == min(1, last)*every:
                seconds = (time.monotonic()-start)*max(0, last-1)
                print(f'CPU film at {w}x{h} per view and {100//every} fps, about {seconds:.0f} s remaining.', flush=True)

        result = play(e, goals, each, every=every, scripted=scripted)
    if pipe.returncode:
        raise subprocess.CalledProcessError(pipe.returncode, cmd)
    return result


def film(e, name, goals, t, out, size=None, scripted=True):
    """Two rows: recorded wrist (when found), simulated wrists, room views."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if type(e.arm).__name__ == 'Recorded':
        from models.scenes.robot_views import film as beside
        return beside(e, name, goals, t, out)
    size = size or ((320, 256) if cpu() else (640, 512))
    real = None if hasattr(e.sim, "demo") else footage(e, t, size)
    views = [dict(wrist=k+1) for k in range(len(e.hands))]+[view(v, size[0]) for v in e.sim.scene['views']]
    cells = len(views)+(real is not None)
    cols = 2 if cells <= 4 else 3
    rows = -(-cells//cols)
    keep = []

    def frame(i, marked):
        x = list(e.render(views, size, gather=4))
        x = ([real[i]] if real is not None else [])+x
        x += [np.zeros_like(x[0])]*(rows*cols-len(x))
        y = np.vstack([np.hstack(x[k*cols:k*cols+cols]) for k in range(rows)])
        if marked:
            keep.append(np.asarray(Image.fromarray(np.hstack(x[:cells])).resize((cells*400, 320), Image.LANCZOS)))
        return y

    r = record(e, goals, out/f'{name}.mp4', size, (cols, rows), frame, scripted)
    Image.fromarray(np.vstack(keep)).save(out/f'{name}.png')
    return r


def table(e, r, goals, d):
    moving = [i for i, b in enumerate(e.bodies) if b['kind'] in ('free', 'hinge', 'slide')]
    print('    t  | hand error mm, gap mm |', ' | '.join(e.names[i] for i in moving), '|', *DIAG)
    for i in range(0, len(goals), max(1, len(goals)//45)):
        h = ' '.join(f'{1e3*np.linalg.norm(r.states[i, b, :3]-goals[i, k, :3]):6.1f} {1e3*r.states[i, b, 13]:5.1f}' for k, b in enumerate(e.hands))
        m = ' | '.join((' '.join(f'{1e3*x:7.1f}' for x in r.states[i, b, :3])+f' {r.tilt(e.names[b], i):5.1f}') if e.bodies[b]['kind'] == 'free'
                       else f'{r.angle(e.names[b], i):8.3f}' for b in moving)
        c = f' | {"cable" if e.cable else "sheet" if e.soft else "grains" if e.loose else "liquid"} z {1e3*r.nodes[i, :, 2].min():.0f}..{1e3*r.nodes[i, :, 2].max():.0f}' if e.bends else ''
        print(f'{r.t[i]:6.2f} | {h} | {m}{c} |', ' '.join(f'{v:.4g}' for v in d[i]))


def deepest(e, goals, d):
    """When the overlap was largest, and what pressed hardest there: seconds, bodies, place."""
    k = int(d[:, 0].argmin())
    play(e, goals[:k+1])
    c = e.contacts()
    c = c[c[:, 8].argsort()[::-1]]
    pairs = list(dict.fromkeys((e.names[int(a)], e.names[int(b)]) for a, b in c[:, :2]))[:2]
    return f'{k/100:.2f} s, '+' and '.join(' in '.join(p) for p in pairs)+(' at '+' '.join(f'{x:.3f}' for x in c[0, 2:5]) if len(c) else '')


def crowded(e, goals, d, much=8000):
    """What filled the lists of the search for contacts when one was full, or what makes the sim slow at the end of the replay."""
    full = np.flatnonzero(d[:, 6].astype(int) & 11)
    if len(full):
        play(e, goals[:full[0]+1])
    rows, piece = e.crowd()
    if not rows or not len(full) and rows[0][2] < much:
        return ''
    return (f'{full[0]/100:.2f} s, a list was full and contacts were lost: ' if len(full) else 'slow, no contact lost: ')+', '.join(f'{n} points and edges of {a} near {b}' for a, b, n in rows[:2])+(
        f'; there stands {piece[0]} with faces of up to {100*piece[1]:.0f} cm: cut it up (cut_up)' if piece and piece[1] > .15 else '')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('sims', nargs='+'); a.add_argument('-v', action='store_true'); a.add_argument('--film'); a.add_argument('--look'); a.add_argument('--arm', action='store_true')
    a.add_argument('--until', type=float, metavar='SECONDS')
    a = a.parse_args()
    good = 0
    for name in a.sims:
        still = not a.arm and not hasattr(find(name), 'demo') and not (SIMS/name/f'{name}.npz').exists()       # a new scene, no motion yet
        t, g, arm, calls = arm_demo(name, calls=True) if a.arm else (None, None, None, None) if still else (*demo(name), None, None)
        e = patient(name, bake=bool(a.film or a.look), arm=arm)
        if still:                                            # the hand waits off to the side while things settle
            t = np.arange(round((a.until or 1)*100)+1)/100
            g = np.tile(np.float32([[.1+.4*k, -.15, .5, 0, 0, 0, 1, .08] for k in range(len(e.hands))]), (len(t), 1, 1))
        if a.look:
            e.reset(g[0])
            Path(a.look).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.vstack(e.render([view(v, 960) for v in e.sim.scene['views']], (960, 768), gather=6))).save(a.look)
            continue
        clock = time.time()
        if calls is not None:
            from play.solution import Solution
            sim = Solution(e, g[0])
            sim.trace = []
            result, = sim.play(calls)
            if result['broke']:
                print(f'FAIL {name} physics broke at tick {result["ticks"]}')
                e.close()
                continue
            g, d = map(np.concatenate, zip(*sim.trace))
            t = np.arange(len(g))/100
            s, n = np.array(sim.states[0])[:, None], np.array(sim.nodes[0])[:, None]
        if a.until:
            end = max(2, round(a.until*100)+1)
            t, g = t[:end], g[:end]
            if calls is not None:
                s, n, d = s[:end], n[:end], d[:end]
        if a.film:
            # Draw the targets just executed, including reset and settling, at the same servo limits.
            s, n, d = film(e, name, g, t, a.film, scripted=calls is None)
        elif calls is None:
            s, n, d = play(e, g)
        r = Replay(e, s[:, 0], n[:, 0], t)
        flags = d[:, 0, DIAG.index('overflow')].astype(int)
        limits = np.count_nonzero(flags & SOLVE_LIMIT)
        recovered = np.count_nonzero(flags & SOLVE_RECOVERED)
        bad = np.flatnonzero(flags & FATAL)
        if len(bad):
            print(f'FAIL {name} physics broke at tick {bad[0]} (overflow {flags[bad[0]] & ~SOLVE_WARNINGS}, Newton limit warnings {limits}, recovered ticks {recovered})', flush=True)
            e.close()
            continue
        if a.v:
            table(e, r, g, d[:, 0])
        ok, c = judge(r)
        clock, deep = time.time()-clock, [g for g in sunk(e, s[:, 0], t) if g[0] > MOST]
        ok = ok and not deep                             # the replay may pass although the engine missed that the pads are inside the thing
        good += ok
        squeezed = np.flatnonzero(d[:, 0, DIAG.index('pinch')] > 0)
        w = [f(d[:, 0, i]) for i, f in enumerate((np.min, np.max, np.max, np.max, np.max, np.max, np.max, np.min))]
        print(f'{f"UNTIL {t[-1]:.1f} s" if a.until else "PASS" if ok else "FAIL"} {name}{" (tool calls)" if calls is not None else " (saved Franka path)" if a.arm else " (editable demo)" if hasattr(e.sim, "demo") else ""}: {json.dumps(c)}  [overlap {-1e3*w[0]:.2f} mm, cable {-1e3*w[7]:.2f} mm, pinch {w[2]:.0f} N{f" from {t[squeezed[0]]:.2f} s" if len(squeezed) else ""}, bump {w[3]:.0f} N, arm {w[4]:.0f} N, '
              f'overflow {np.bitwise_or.reduce(flags) & ~SOLVE_WARNINGS}, Newton limit warnings {limits}, recovered ticks {recovered}, {len(g)/clock:.0f} ticks/s]', flush=True)
        lag = np.linalg.norm(s[:, 0, e.hands, :3]-g[:, :, :3], axis=2).max(1)
        if lag.max() > .010:
            print(f'    HAND UP TO {1e3*lag.max():.0f} mm FROM WHERE IT IS SENT, at {t[lag.argmax()]:.1f} s: does it lean on something?', flush=True)
        for d_, when, _, part in deep:
            print(f'    JAWS SUNK IN: {1e3*d_:.1f} mm into {part} at {when:.1f} s, unnoticed by the engine: give the faces the jaws touch points about every 5 mm, only there (tools.jaw_overlap)', flush=True)
        if w[0] < -.001:
            print(f'    OVERLAP OVER 1 mm{" with the arm" if a.arm else ""}: {deepest(e, g, d[:, 0])}', flush=True)
        full = crowded(e, g, d[:, 0])
        if full:
            print(f'    CROWDED: {full}', flush=True)
        e.close()
    if len(a.sims) > 1 and not a.until:
        print(f'{good}/{len(a.sims)} pass')
    sys.exit(not a.look and not a.until and good < len(a.sims))
