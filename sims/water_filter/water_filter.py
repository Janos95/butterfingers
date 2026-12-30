"""Source: https://huggingface.co/datasets/toloka/homer-v2 (dataset) | 508–660 s | Licence: CC BY 4.0

HomER v2 id 730, 508-660 s, CC BY 4.0. A chain for two arms: a tabletop gravity water filter is put together from its parts.
In the film: lower clear tank in the white foot; tap through the hole in its front, held outside with one hand while the other screws the nut on inside (522-545 s); round dish into the tank; collar frame; ring and black cartridge into the collar; dome filter through the floor of the upper tank, held inside while the nut is screwed on from below (598-645 s); upper tank on; lid. Same parts here.
Sizes from the pictures against each other (foot, tanks, frame and lid have one outline: straight back, round front), 0.6 of the real size so that one hand reaches everything; the real thing is about 26 cm wide.
Guessed: weights, wall 2.5 mm, play of 1.5 to 2 mm in each joint, how deep the parts go into each other, both threads (pitch 4 and 4.4 mm, 1.5 turns).
Changed: both tanks lie on their flat backs at the start, each on a red carton (one lies beside them in the film) so that hands can turn beside them, and the tap is fitted before the lower tank goes into the foot (in the film the tank stands and the upper one is held in the air); the nuts are longer so that the jaws get at them; the ring is already in the collar; ring wall and the knobs of cartridge and lid are there for the jaws; the dome filter stands in the ring at the start.
What is hidden: the nuts are inside and under a floor; nut and tap, nut and dome each turn along if they are not held; a tap that is tight may still have its spout askew, then both have to be turned; a part that is turned a little stays 5 to 12 mm too high on the one below."""
import numpy as np

from engine import threads

# as in models/water_filter.py, metres
FOOT, SHOULDER, LOW, UP, PLATE, FLOOR, TAP = .046, .034, .108, .106, .004, .032, .045
T = .0002
Z = dict(low=FOOT, dish=FOOT-SHOULDER+.003, collar=FOOT-SHOULDER+LOW)
Z['cartridge'] = Z['collar']+PLATE-.001
Z['up'] = Z['collar']+PLATE
Z['lid'] = Z['up']+UP
D = ('low', 'collar', 'up', 'lid')                       # these fit one way round only
LIE = np.array([[0, 0, -1.], [1, 0, 0], [0, -1, 0]])     # a tank on its back, open to the left
SPOUT = np.array([[0, 1., 0], [0, 0, -1], [-1, 0, 0]])   # the tap in the lower tank, spout down
HOLE, FLAT = np.array([0, -.077, TAP]), np.array([0, 0, FLOOR+.004])
B = {n: np.array(p, float) for n, p in dict(low=(-.125, .10, .076+.0804), up=(.05, -.165, .076+.0804)).items()}
C, S = np.cos(np.radians(11)), np.sin(np.radians(11))
PITCH = np.array([[1, 0, 0], [0, C, -S], [0, S, C]])       # the left hand comes up to the nut from below, its jaws get broader towards the palm
GRIP = dict(tap=np.array([0, 0, .015]), tapnut=np.array([0, 0, -.023]))      # where the jaws hold them at the start


hand = np.load(__file__.replace('.py', '.npz'))['source_goals'][0]


def _held(i, name):
    from engine.compile import mat_quat, quat_mat
    H = quat_mat(hand[i, 3:7])
    R = H @ np.array([[0, 1., 0], [-1, 0, 0], [0, 0, 1]]) if i == 0 else H @ PITCH @ SPOUT
    return dict(at=(hand[i, :3]-R @ GRIP[name]-(H[:, 2]*.002 if i else 0)).tolist(), quat=mat_quat(R).tolist())


def _lying():
    from engine.compile import mat_quat
    return {n: dict(at=(B[n]+[0, 0, T]).tolist(), quat=mat_quat(LIE).tolist()) for n in B}


FREE = dict(foot=(.02, .11, 0, 0), collar=(-.25, -.14, .012, 60), dome=(-.25, -.14, .015, 0), dish=(-.17, -.31, 0, 0),
            cartridge=(.12, -.295, .060, 0), lid=(.275, -.13, .011, 100))
AT = dict(**_lying(), tap=_held(0, 'tap'), tapnut=_held(1, 'tapnut'), **{n: dict(at=[x, y, z+T], yaw=a) for n, (x, y, z, a) in FREE.items()},
          domenut=dict(at=[.21, -.29, -.004+T], quat=[np.cos(.13), np.sin(.13), 0, 0]))         # its thread side down
FILTER_MODELS = dict(tapnut='filter_tap_nut', domenut='filter_dome_nut')
MASS = dict(foot=.34, low=.24, up=.20, collar=.17, lid=.12, dome=.15, cartridge=.13, dish=.12, tap=.045, tapnut=.012, domenut=.012)
scene = dict(
    title='Put the water filter together on its white foot, from bottom to top: clear tank with the steel tap screwed tight into its front, spout down; round white dish in that tank; cream collar; black cartridge in the collar; the other clear tank with the white dome screwed tight to its floor from inside; lid. Every part sits all the way down, all rounded fronts face the same way as that of the foot, and both hands have let go',
    task='water_filter', hands=2, holding=.024, head=[0, -.62, .72], exposure=.7, metric_contacts=True,
    objects=[*[dict(name=n, model=FILTER_MODELS.get(n, f'filter_{n}'), mass=MASS[n], friction=dict(foot=.5, dome=.6).get(n, .3), roll=.0005, **AT[n], **k)
               for n, k in dict(low={}, up={}, tap=dict(thread_mu=.18, **threads.seat(.0108, 1e5)), tapnut={}, dome=dict(thread_mu=.18, **threads.seat(.0108, 1e5)), domenut={}, foot={}, collar={}, dish={}, cartridge={}, lid={}).items()],
             *[dict(name=n, model='filter_box', mass=.5, friction=.5, at=[x, y, T]) for n, x, y in (('box', -.002, -.165), ('box2', -.177, .10))],
             dict(name='table', model='filter_table', at=[0, 0, 0]),
             dict(name='room', model='filter_room', at=[0, 0, -.60])],
    views=[dict(eye=(.02, -.78, .70), target=(0, -.05, .06), fov=52), dict(eye=(-.62, -.62, .56), target=(0, -.02, .08), fov=50)])


def success(r):
    F, f = r.frame('foot')
    out, num = {}, {}
    for n, z in Z.items():
        R, p = r.frame(n)
        d = F.T @ (p-f)-[0, 0, z]
        q = F.T @ R
        ok = r.tilt(n) < (4. if n == 'dish' else 1.2) and abs(d[2]) < .0015
        ok &= (np.abs(d[:2]).max() < .05) if n == 'dish' else np.hypot(d[0], d[1]) < .012
        if n in D:
            ok &= q[1, 1] > .998
        out[n] = bool(ok)
        num[n+'_up_mm'], num[n+'_off_mm'] = 1e3*float(d[2]), 1e3*float(np.hypot(d[0], d[1]))
    for n, tank, at, turn in (('tap', 'low', HOLE, SPOUT), ('dome', 'up', FLAT, np.eye(3))):
        (A, a), (M, m), (N, k) = r.frame(tank), r.frame(n), r.frame(n+'nut')
        gap, off, lift = float((M.T @ (k-m))[2]), float(np.hypot(*(M.T @ (k-m))[:2])), float((A @ turn)[:, 2] @ (m-a-A @ at))
        q = (A @ turn).T @ M
        out[n+'_tight'] = abs(gap) < .0003 and off < .001 and abs(lift) < .0006 and q[2, 2] > .9994
        num[n+'_gap_mm'], num[n+'_lift_mm'], num[n+'_turn'] = 1e3*gap, 1e3*lift, float(np.degrees(np.arctan2(q[1, 0], q[0, 0])))
        num[n+'_nut_turn'] = float(np.degrees(np.arctan2((M.T @ N)[1, 0], (M.T @ N)[0, 0])))
    out['spout_down'] = abs(num['tap_turn']) < 20
    parts = [*Z, 'tap', 'dome', 'tapnut', 'domenut']
    return dict(**out, foot_stands=r.tilt('foot') < 1., still=max(r.speed(n) for n in parts) < .02,
                released=min(r.distance(h, n) for h in ('hand', 'hand2') for n in parts) > .02, **num)
