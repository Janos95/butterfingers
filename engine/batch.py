"""Control copies of a scene in batches and read their camera images."""
import os

import numpy as np
from PIL import Image

from engine.compile import HAND, quat_mat
from engine import DIAG, WAIT, Engine
from engine.limits import FATAL, RUNAWAY, SOLVE_LIMIT, SPEED
from engine.franka import base_pose
from engine.liquid import Drops
from engine.pose import UMI_TO_CANON, apply_rel_delta_tcp, quat_to_rot, rot_to_euler_xyz_deg, slerp
from tools.run import Replay, arm_demo, demo, judge
from tools.view import lens, whole

FRANKA_JOINT_LIMITS_DEG = [[-166, 166], [-101, 101], [-166, 166], [-176, -4], [-166, 166], [-1, 215], [-166, 166]]


def _arm_state(pos_mm, rpy_deg, jaw_mm, q_deg=None, limits=None, pos_key='ee_mm'):
    st = {pos_key: [round(float(v), 1) for v in pos_mm], 'rpy_deg': [round(float(v), 1) for v in rpy_deg], 'jaw_mm': round(float(jaw_mm), 1)}
    if q_deg is not None:
        st['q_deg'] = [int(round(float(v))) for v in q_deg]
        if limits:
            st['q_margin_deg'] = [int(round(min(float(q)-lo, hi-float(q)))) for q, (lo, hi) in zip(q_deg, limits)]
    return st


def _check_action(action, arms):
    if not isinstance(action, dict) or action.get('kind') not in ('move', 'grip', 'done'):
        raise ValueError(f'action must be a dict with kind move|grip|done, got {action!r}')
    kind = action['kind']
    if kind == 'done':
        return action
    keys = SIDES if arms == 2 else (('waypoints',) if kind == 'move' else ('width_mm',))
    if not any(action.get(k) is not None for k in keys):
        raise ValueError(f'{kind} action missing required key ({keys}): {action!r}')
    return action

SIDES = 'right', 'left'                                  # hand 0 and hand 1 of a two-handed sim
LIN, ANG, JAW = .003, np.radians(1.6), .001              # fastest motion per 10 ms tick: 0.3 m/s, 160 deg/s, 0.1 m/s
# A policy's moves begin and end softly (minimum jerk) and are on average as fast as Polymetis moves a Franka if nobody says otherwise: an eighth of the joints' limits, that is
# 0.13 m/s half a metre from the shoulder and 18.7 deg/s for the wrist, at most 1.9 times that on the way. At 160 deg/s with a sudden stop long things swung loose in the jaws.
WAY, TURN = .0013, np.radians(.187)
SHORT, GRIP, DONE, SETTLE = 50, 20, 150, 6               # ticks: least per waypoint, least per grip, after `done`, after any action
STILL, PATIENCE = 20, 150                                # ticks: so long must what the hand holds have stayed where it is, seen from the hand, before pictures are taken; no longer than that
JAW_MAX = .095
CALM, CREEP = 30, .001                                   # ticks; m: what has rested so long that it would not move farther than this in all the time ahead is left as it is (Group.wait)
SWING, SWAY = 120, .005                                  # ticks; m: the same for what bends, which may swing by so much, and creep by so much in all the time ahead
POOL = 300                                               # ticks: the same for a liquid and all around it (Group.lies)
JUMP = SPEED*.01                                          # m per tick, 10 m/s: nothing moves like that unless the physics broke down


def half(a, b):
    """The middle of the long way round from the hand pose a to b."""
    q = a[3:7]-b[3:7]*np.sign(a[3:7] @ b[3:7] or 1)
    return q/np.linalg.norm(q)


def other_way(a, b, said):
    """Is a turn by nearly 180 degrees shorter against the sense in which it was asked for (said: roll, pitch, yaw in degrees)? The hand never stands exactly on its goal, so the short way of "179.99" was a matter of tenths, and a nut was turned off instead of on."""
    M = (quat_to_rot(a) @ UMI_TO_CANON).T @ quat_to_rot(b) @ UMI_TO_CANON
    return M.trace() < -.93 and np.abs(said).max() <= 180 and np.array([M[2, 1]-M[1, 2], M[0, 2]-M[2, 0], M[1, 0]-M[0, 1]]) @ said < 0


class Press:
    """How hard one try presses with its jaws, only counted: no rule or picture knows of it. A real Franka Hand holds with 70 N and gives 140 N at most.
    jaws: all contacts of the jaws with loose things together, N; between the jaws themselves the drive makes 80 of them (40 each), what is above comes from the arm pushing and from
    knocks. arm: with how much the arm pushes at that moment, 60 N at most."""
    HARD = 140                                           # N

    def __init__(self):
        self.now = self.long = self.peak = self.arm = self.sum = self.arm_long = 0.

    def add(self, diag):
        jaws, arm = diag[:, 2], diag[:, 4]
        k = int(jaws.argmax()) if len(jaws) else -1
        if k >= 0 and jaws[k] > self.peak:
            self.peak, self.arm = float(jaws[k]), float(arm[k])
        if k < 0 or jaws[k] <= self.HARD:
            self.now = self.sum = 0.
            return
        for x, a in zip(jaws.tolist(), arm.tolist()):
            self.now, self.sum = (self.now+1, self.sum+a) if x > self.HARD else (0., 0.)
            if self.now > self.long:
                self.long, self.arm_long = self.now, self.sum/self.now

    def told(self):
        """long: the longest time over HARD, s, and the arm's mean push in it; peak: the highest value, N, and the arm's push then."""
        return dict(long=round(self.long/100, 2), arm_long=round(self.arm_long), peak=round(self.peak), arm_peak=round(self.arm))


class Group:
    def __init__(self, name, n, arm=False, until=True, size=None, squash=(256, 256), ss=2, gather=2, go_on=False, clock=False):
        self.name, self.n, self.quality = name, n, dict(ss=ss, gather=gather)
        self.size, self.squash = size or ((256, 256) if arm else (320, 256)), None if arm else squash
        self.base = None
        if arm:
            self.t, self.goals, stand = arm_demo(name)
            if 'arms' in stand:
                self.base = np.stack([base_pose(a['base']) for a in stand['arms']])
            else:
                self.base, self.posture = base_pose(stand['base']), np.asarray(stand['q'], float)
        else:
            self.t, self.goals = demo(name)
        self.jaw_max, self.clock = .08 if arm else JAW_MAX, clock
        e = Engine(name, n, arm=stand if arm else None)
        self.setup(e, self.goals[0], until, go_on)
        self.title, self.task = self.scene['title'], self.scene['task']
        cams = ['ext', 'wrist'] if self.arms == 1 else ['ext', 'left_wrist', 'right_wrist']
        self.spec = dict(
            name=self.name, title=self.title, task=self.title,
            embodiment='franka_panda' if arm else 'umi_glove',
            arms=int(self.arms), dof=7 if arm else 0,
            jaw_mm=[0, 80] if arm else [0, 95], cameras=cams,
            gripper='panda_hand' if arm else dict(gripper='yam_jaw', glove_hand='umi_jaw')[HAND],
            joint_limits_deg=[list(r) for r in FRANKA_JOINT_LIMITS_DEG] if arm else [],
        )
        self.way = np.array(self.scene.get('work', self.goals[:, 0, :3]), float)          # some recordings specify the whole work area
        if not arm:
            eye = np.array(self.scene['head'] if 'head' in self.scene else np.load(os.path.join(os.path.dirname(e.sim.__file__), f'{name}.npz'))['head'], float)
            mid = self.goals[:, :, :3].mean((0, 1))
            self.head = dict(eye=eye, target=[mid[0]*.5, mid[1]*.8+.02, mid[2]*.5], up=(0, 1, 0), fish=250)
        if arm:
            self.head = lens(stand['view'] if 'view' in stand else whole(e.path, self.way, self.base)[0])
            if self.arms == 2:
                self.outside = self.head

    def setup(self, e, first, until, go_on):
        self.e, self.n, self.arms, self.scene = e, e.batch, len(e.hands), e.sim.scene
        self.first_goal = first.astype(float)
        self.until, self.go_on, self.trace = until, go_on, None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.e.close()

    def so_far(self, k):
        """The try of copy k until now, as rules see it."""
        x = self.nodes[k]
        return Replay(self.e, np.array(self.states[k]), x if isinstance(x, Drops) else np.array(x), None)

    # ---- episodes
    def lie(self):
        """Where every body is now, in every copy: [{name: [x, y, z] in m}]. Of a sheet the middle of its nodes."""
        return [{**{name: [round(float(x), 4) for x in self.states[k][-1][i, :3]] for i, name in enumerate(self.e.names)}, **{name: [round(float(x), 4) for x in self.nodes[k][-1][own].mean(0)] for name, own in self.bent()}} for k in range(self.n)]

    def bent(self):
        """What bends in this scene: [(name, its part of the nodes)]."""
        e = self.e
        n = len(e.cable['x']) if e.cable else 0
        parts = [('cable', slice(0, n))] if n else []
        if e.soft:
            parts.extend((name, slice(n+r.start, n+r.stop)) for name, r in zip(e.soft.names, e.soft.parts))
        if e.loose:
            parts.extend(zip(e.loose.names, e.loose.parts))
        if e.liquid:
            parts.append((e.liquid.name, slice(0, e.bends)))
        return parts

    def shape(self):
        """How every sheet, or the cable, lies now, in every copy: [{name: [[x, y, z] of each node in mm]}]. engine/observations.py measures on it."""
        return [{name: np.round(1e3*self.nodes[k][-1][own], 1).tolist() for name, own in self.bent()} for k in range(self.n)]

    def cord(self, x):
        """The cable lies so (nodes, 3 or more) in all copies, or so (copies, nodes, 3 or more) in each, at rest."""
        n = np.zeros((self.n, np.shape(x)[-2], 6), np.float32)
        n[..., :3] = np.asarray(x)[..., :3]
        self.e.set_nodes(n)

    def pictures(self, states, nodes=None):
        """What the cameras show at given states (turns, bodies, 7 or more) with the cable's nodes (turns, nodes, 3 or more), in the present look: (turns, cameras, height, width, 3), outside first.
        A group with several copies draws as many turns at once, which is quicker; the pictures are the same. The physics' own state is lost where there is a cable."""
        out, wrists = [], [0] if self.arms == 1 else [1, 0]
        for k in range(0, len(states), self.n):
            turns = np.arange(k, k+self.n).clip(max=len(states)-1)
            if self.e.cable:
                self.cord(np.asarray(nodes)[turns])
            self.e.place(np.asarray(states)[turns])
            m = min(self.n, len(states)-k)
            got = self.e.render([c for i in range(m) for c in (dict(self.head, env=i), *[dict(wrist=h+1, env=i) for h in wrists])], self.size, **self.quality)
            out.append(got.reshape(m, 1+len(wrists), *got.shape[1:]))
        return np.concatenate(out)

    def frame_pair(self):
        """Frame both complete hands and the work at reset, then keep this camera fixed."""
        from tools.view import EDGE, HALF
        target = self.outside['target']
        forward = target-self.outside['eye']
        forward = forward/np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        s = self.states[0][-1]
        hands = s[self.e.hands, :3]
        if (hands[0]-hands[1]) @ right <= 0:
            raise ValueError('Choose an outside view with the left hand on the left')
        points = [target[None], self.goals[..., :3].reshape(-1, 3)]
        for i, b in enumerate(self.e.bodies):
            if b['kind'] in ('gripper', 'free', 'hinge', 'slide'):
                points.append(self.e.vertices(i) @ quat_mat(s[i, 3:7]).T+s[i, :3])
        basis = np.stack([right, up, forward])
        xyz = (np.concatenate(points)-target) @ basis.T
        centre = (xyz.min(0)+xyz.max(0))/2
        xyz -= centre
        span = np.abs(xyz[:, :2])/[1, self.size[1]/self.size[0]]
        distance = (span.max(1)/(EDGE*HALF)-xyz[:, 2]).max()
        aim = target+centre @ basis
        eye = aim-forward*distance
        uv = ((hands-eye) @ right)/((hands-eye) @ forward)
        if uv[0] <= uv[1]:
            raise ValueError('Outside view reverses the hands')
        self.head = lens(dict(eye=eye, target=aim))

    def reset(self, at_reset=None):
        """Start every copy at the first pose of the committed path."""
        e, goal = self.e, self.first_goal
        e.tune(max_lin=1.2*LIN*100, max_ang=1.2*ANG*100, max_jaw=1.2*JAW*100)
        e.reset(goal)
        if at_reset:
            at_reset()
        self.deepest = 0.
        self.goal = np.repeat(goal[None], self.n, 0)
        self.states, self.nodes = [[] for _ in range(self.n)], [Drops() if e.liquid else [] for _ in range(self.n)]
        self.turn, self.over, self.said, self.broke = [0]*self.n, [False]*self.n, [False]*self.n, [False]*self.n
        self.press = [Press() for _ in range(self.n)]
        self.lost = [0]*self.n                           # errors that invalidate this try
        self.solve_limits = [0]*self.n                   # ticks with a small residual at the Newton limit
        self.ahead = [np.zeros((0, self.arms, 8))]*self.n    # hand goals still to come, of turns that have begun
        self.watched, self.patience = [set() for _ in range(self.n)], [0]*self.n         # what the hand held when its turn began or ended; ticks that the pictures may still wait for it
        self.time = [0]*self.n
        self.run([np.repeat(self.goal[k][None], 51, 0) for k in range(self.n)])
        self.woven, self.crossed, self.crossed_prev = self.through(0), [0]*self.n, [0]*self.n
        if any(self.broke) or judge(self.so_far(0), lying=True)[0]:
            raise RuntimeError(f'{self.name}: physics failed or the rule already holds at reset')
        if self.arms == 2 and self.base is not None:
            self.frame_pair()
        return self.observe(range(self.n))

    def run(self, paths):
        """Hand goals per copy, (ticks, hands, 8) each. Copies with shorter paths freeze at their end."""
        T, deepest = max(map(len, paths)), 0.
        g = np.zeros((T, self.n, self.arms, 8), np.float32)
        g[..., 6], g[..., 7] = 1, WAIT
        for k, p in enumerate(paths):
            g[:len(p), k] = p
        states, nodes, diag = self.e.step(g, log=True)
        if self.trace is not None:
            self.trace.append((g[:, 0], diag))
        for k, p in enumerate(paths):
            n = len(p)
            if not n:
                continue
            s, x = states[:n, k], nodes[:n, k]
            before = (self.states[k][-1][None], self.nodes[k][-1][None]) if self.states[k] else (s[:1], x[:1])
            hop = [np.abs(np.diff(np.concatenate([a[..., :3], b[..., :3]]), axis=0)).max((1, 2), initial=0) for a, b in zip(before, (s, x))]
            bad = ~((hop[0] < JUMP) & (hop[1] < JUMP))       # also true for NaN
            flags = diag[:n, k, DIAG.index('overflow')].astype(int)
            flags[bad] |= RUNAWAY
            bad = (flags & FATAL) != 0
            if bad.any():                                # keep only the sound states
                self.broke[k], n = True, int(bad.argmax())
                self.lost[k] |= int(flags[n]) & ~SOLVE_LIMIT
            self.states[k].extend(s[:n].copy()); self.nodes[k].extend(x[:n].copy())
            deepest = min(deepest, diag[:n, k, 0].min(initial=0))
            self.press[k].add(diag[:n, k])
            self.solve_limits[k] += int(np.count_nonzero(flags[:n+1] & SOLVE_LIMIT))
            self.lost[k] |= int(np.bitwise_or.reduce(flags[:n], initial=0)) & ~SOLVE_LIMIT
        self.deepest = min(self.deepest, deepest)
        return deepest

    def plan(self, k, action):
        """Hand goals of one action. Waypoints count from where the hands are now; a grip keeps pushing where they were sent."""
        s, goal = self.states[k][-1], self.goal[k]
        names = SIDES if self.arms == 2 else ('waypoints',)
        kind = action['kind']
        steps, said = [goal.copy()], {}                  # said: the turn a waypoint asks for, seen from the one before
        least = DONE if kind == 'done' else GRIP if kind == 'grip' else SHORT
        if kind == 'grip':
            widths = [action.get(n) for n in SIDES] if self.arms == 2 else [action['width_mm']]
            end = goal.copy()
            for h, w in enumerate(widths):
                if w is not None:
                    end[h, 7] = np.clip(w/1e3, 0, self.jaw_max)
            steps.append(end)
        elif kind == 'move':
            ways = [action.get(n) or [] for n in names]
            here = [np.asarray(s[h, :7], float) for h in self.e.hands]
            for j in range(max(map(len, ways))):
                end = steps[-1].copy()
                for h, w in enumerate(ways):
                    if j < len(w):
                        delta = np.clip(w[j], [-400]*3+[-179.99]*3, [400]*3+[179.99]*3)     # 180 has no sense
                        end[h, :7] = apply_rel_delta_tcp(here[h], delta)
                        said[len(steps), h] = delta[3:]-(np.clip(w[j-1][3:], -179.99, 179.99) if j else 0)
                steps.append(end)
        else:
            steps.append(goal.copy())
        out = []
        for i, (a, b) in enumerate(zip(steps, steps[1:]), 1):
            n = least
            far = [(i, h) in said and other_way(a[h, 3:7], b[h, 3:7], said[i, h]) for h in range(self.arms)]
            for h in range(self.arms):
                angle = 2*np.arccos(min(1, abs(a[h, 3:7] @ b[h, 3:7])))
                n = max(n, int(np.ceil(max(np.linalg.norm(b[h, :3]-a[h, :3])/WAY, angle/TURN, abs(b[h, 7]-a[h, 7])/JAW))))
            for u in np.arange(1, n+1)/n:
                if kind == 'move':
                    u = u**3*(10-15*u+6*u*u)
                p = a+u*(b-a)
                for h in range(self.arms):
                    p[h, 3:7] = slerp(a[h, 3:7], b[h, 3:7], u) if not far[h] else slerp(half(a[h], b[h]), b[h, 3:7], 2*u-1) if u > .5 else slerp(a[h, 3:7], half(a[h], b[h]), 2*u)
                out.append(p)
        self.goal[k] = steps[-1]
        return np.array(out+[steps[-1]]*SETTLE)

    def step(self, actions):
        """One action dict per copy (or None to freeze). Returns observations (None for copies that waited or are done) and infos (None for those that waited)."""
        turn = self.begin_turn(actions)
        while not self.settled(turn):
            self.advance()
        return self.end_turn(turn)

    def push(self, k, actions):
        """Moves the hand of copy k by action dicts that are not the policy's: no turn is counted. Returns what it sees then."""
        for act in actions:
            self.ahead[k] = self.plan(k, _check_action(act, self.arms))
            self.advance()
        return self.observe([k])[k]

    # A turn in three parts, so that copies whose turns begin at different moments can move in the same ticks (see engine/host.py).
    def begin_turn(self, actions):
        info, live = [None]*self.n, []
        for k, action in enumerate(actions):
            if action is None:
                continue
            if self.over[k]:
                raise RuntimeError('This episode is over')
            action = _check_action(action, self.arms)
            live.append(k)
            self.turn[k] += 1
            info[k], self.said[k] = {}, action['kind'] == 'done'
            self.over[k] = self.said[k] and not self.go_on
            self.ahead[k] = self.plan(k, action)
            self.watched[k], self.patience[k] = self.touched(k), 0 if self.said[k] else PATIENCE
        return live, info

    def settled(self, turn):
        return not any(len(self.ahead[k]) for k in turn[0])

    def advance(self, most=None):
        """Move every copy with ticks ahead of it until the first one arrives, or for `most` ticks; without `most` until all arrive."""
        left = [len(p) for p in self.ahead if len(p)]
        n = min(most, *left) if most else max(left)
        self.time = [t+min(n, len(p)) for t, p in zip(self.time, self.ahead)]
        self.run([p[:n] for p in self.ahead])
        self.ahead = [p[:0] if self.broke[k] else p[n:] for k, p in enumerate(self.ahead)]
        for k in range(self.n):                          # arrived: a little longer, as long as what the hand holds still swings, slides or falls
            if self.patience[k] and not len(self.ahead[k]) and not self.broke[k]:
                self.watched[k] |= self.touched(k)
                more = min(STILL//2, self.patience[k]) if self.swings(k) else 0
                self.ahead[k], self.patience[k] = np.repeat(self.goal[k][None], more, 0), self.patience[k]-more if more else 0

    def touched(self, k):
        """The loose things that the jaws of copy k press on."""
        c, kind = self.e.contacts(k), [b['kind'] for b in self.e.bodies]
        return {int(b if kind[int(a)] == 'gripper' else a) for a, b, push in c[:, [0, 1, 8]] if push > 0 and {kind[int(a)], kind[int(b)]} == {'gripper', 'free'}}

    def swings(self, k):
        """Has one of the watched things moved by more than 1 mm or 1 degree in the last STILL ticks, seen from the hand? Or has a link of the arm turned by more
        than 1 degree: the elbow swings on for up to 3 s after the hand has arrived, and may knock against what the hand holds."""
        def seen(s, i, h):
            r = quat_mat(s[h, 3:7]).T
            return r @ (s[i, :3]-s[h, :3]), r @ quat_mat(s[i, 3:7])
        then, now = self.states[k][-min(STILL, len(self.states[k]))], self.states[k][-1]
        if np.any(np.abs((then[self.e.links, 3:7]*now[self.e.links, 3:7]).sum(-1)) < np.cos(np.radians(.5))):
            return True
        for i in self.watched[k]:
            h = min(self.e.hands, key=lambda h: np.linalg.norm(now[h, :3]-now[i, :3]))
            (p, r), (q, w) = seen(then, i, h), seen(now, i, h)
            if np.linalg.norm(p-q) > .001 or np.trace(r.T @ w) < 1+2*np.cos(np.radians(1)):
                return True
        return False

    def wait(self, seconds, k=0):
        """The world goes on for so long while the policy of copy k thinks; its hand keeps pose and grip. The rule is asked every second and at the end: if it holds, the episode ends there (with until=True).
        When everything has come to rest and nothing in the scene moves by itself (scene['moves']), only the time goes on. Returns what step() does, but nobody looks unless the episode is over."""
        left, asked, played = round(100*seconds), 0, 0
        info = [None]*self.n
        while left and not self.broke[k]:
            if self.rests(k, left):
                n = left
                for kept in (self.states[k], self.nodes[k]):
                    kept.extend(kept[-1:]*min(n, 100))   # no rule looks back farther than a second at what rests
            else:
                n = min(left, CALM)
                self.run([np.repeat(self.goal[i][None], n*(i == k), 0) for i in range(self.n)])
                played += n
            left, asked, self.time[k] = left-n, asked+n, self.time[k]+n
            if self.until and not self.broke[k] and (asked >= 100 or not left):
                asked = 0
                if judge(self.so_far(k))[0]:
                    break
        else:
            if not self.broke[k]:
                info[k] = dict(done=False, time=self.time[k]/100, played=played/100)
                return [None]*self.n, info
        info[k], self.said[k] = dict(played=played/100), False
        return self.end_turn(([k], info))

    def rests(self, k, ticks):
        """Would nothing move farther than CREEP (what bends: SWAY) in so many ticks, going by the last CALM (SWING) of them?"""
        if self.scene.get('moves') or len(self.states[k]) <= CALM:
            return False
        a, b = self.states[k][-CALM-1], self.states[k][-1]
        way = (np.abs(b-a)[:, [0, 1, 2, 3, 4, 5, 6, 13]]*[1, 1, 1, .2, .2, .2, .2, 1]).max(initial=0)      # a turn counts at 10 cm from the middle
        if way*ticks/CALM >= CREEP or not self.e.bends:
            return way*ticks/CALM < CREEP
        if self.e.liquid:
            return self.lies(k, ticks)
        if len(self.nodes[k]) <= SWING:
            return False
        x = np.array(self.nodes[k][-SWING-1::5])         # a hanging cloth or cable swings on by a millimetre for minutes, but comes back; what creeps does not
        back = np.abs(x[-1]-x[:-6]).max(2)/np.arange(SWING, 29, -5)[:, None]
        return np.ptp(x, 0).max() < SWAY and back.min(0).max()*ticks < SWAY

    def lies(self, k, ticks):
        """Does the liquid lie still, and all that holds it? By the last POOL ticks: every body would move less than CREEP in so many more, a hand that holds a glass too; no particle has moved by CREEP, so nothing runs, drips
        or creeps over a rim; and the middle of them all, that is the level, would shift by less than CREEP. The particles shiver on the spot, so their speed says nothing."""
        if len(self.nodes[k]) <= POOL:
            return False
        s = np.array(self.states[k][-POOL-1::20])[:, :, [0, 1, 2, 3, 4, 5, 6, 13]]*[1, 1, 1, .2, .2, .2, .2, 1]
        x = np.array(self.nodes[k][-POOL-1::10])
        level = np.abs(x[-10:].mean((0, 1))-x[:10].mean((0, 1))).max()
        return np.ptp(s, 0).max()*ticks/POOL < CREEP and np.ptp(x, 0).max() < CREEP and level*ticks/(POOL-100) < CREEP

    def through(self, k, at=-1):
        return self.e.soft.crossed(self.nodes[k][at]) if self.e.soft else 0

    def end_turn(self, turn):
        live, info = turn
        for k in live:
            ok, checks = judge(self.so_far(k))
            info[k].update(success=bool(ok and not self.broke[k]), checks=checks, broke=self.broke[k])
            now = max(0, self.through(k)-self.woven)
            lasting = min(self.crossed_prev[k], now)
            if now and not lasting and len(self.nodes[k]) > 20:
                lasting = min(now, max(0, self.through(k, -21)-self.woven))
            self.crossed_prev[k] = now
            self.crossed[k] = max(self.crossed[k], lasting)
            self.over[k] = self.over[k] or self.broke[k] or (self.until and info[k]['success'])
            if self.go_on and self.said[k] and not self.over[k]:
                info[k]['refused' if self.go_on == 'refuse' else 'false_done'] = True
                self.turn[k] -= self.go_on == 'refuse'
            info[k].update(done=self.over[k], ticks=len(self.states[k]), time=self.time[k]/100, turns=self.turn[k], force=self.press[k].told(), lost=self.lost[k], solve_limits=self.solve_limits[k], crossed=self.crossed[k])
        seen = self.observe([k for k in live if not self.broke[k] and not info[k].get('refused')])      # a refused `done`: nobody looks again
        for k in live:
            if self.over[k]:                             # nobody acts on it any more, but it shows how the episode ended
                info[k]['last'], seen[k] = seen[k] and seen[k]['images'], None
            elif info[k].get('false_done'):
                info[k]['last'] = seen[k] and seen[k]['images']
        return seen, info

    def observe(self, copies):
        """Labelled images and numeric state dict, for the listed copies."""
        copies, out = list(copies), [None]*self.n
        if not copies:
            return out
        names = ['ext', 'wrist'] if self.arms == 1 else ['ext', 'left_wrist', 'right_wrist']
        order = [0] if self.arms == 1 else [1, 0]
        cams = [c for k in copies for c in [dict(self.head, env=k), *[dict(wrist=h+1, env=k) for h in order]]]
        images = self.e.render(cams, self.size, **self.quality)
        for j, k in enumerate(copies):
            views = images[j*len(names):(j+1)*len(names)]
            if self.squash:
                views = [np.asarray(Image.fromarray(v).resize(self.squash, Image.BICUBIC)) for v in views]
            arms = []
            for side, h in enumerate(self.e.hands):
                s = self.states[k][-1][h]
                if self.base is not None:                # the point between the fingers that the model is told lies 6.4 mm behind ours
                    base = self.base if self.arms == 1 else self.base[side]
                    joints = self.e.links[9*side+1:9*side+8]
                    r = base[:3, :3].T @ quat_mat(s[3:7]) @ UMI_TO_CANON
                    p = base[:3, :3].T @ (s[:3]-base[:3, 3])-.0064*r[:, 2]
                    arms.append(_arm_state(p*1e3, rot_to_euler_xyz_deg(r), np.clip(s[13], 0, .08)*1e3, np.degrees(self.states[k][-1][joints, 13]), self.spec['joint_limits_deg']))
                    continue
                arms.append(_arm_state(s[:3]*1e3, rot_to_euler_xyz_deg(quat_mat(s[3:7]) @ UMI_TO_CANON), max(0, s[13])*1e3, pos_key='tip_mm'))
            arm_state = arms[0] if self.arms == 1 else dict(left=arms[1], right=arms[0])
            state = dict(turn=int(self.turn[k]), **(dict(time_s=round(self.time[k]/100, 1)) if self.clock else {}), **arm_state)
            out[k] = dict(images=list(zip(names, views)), state=state)
        return out
