"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0183/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=16250.920,16261.080 | 16250.920–16261.080 s | Licence: CC BY 4.0

A compact black umbrella with a C-shaped handle, in a crumpled cloth sleeve, goes into the open one of twelve grey steel lockers: onto its shelf, left of a snack bag. It starts in the hand, pointing up and forward, half a metre before the lockers.

Rebuilt from hifi4_put_the_umbrella_in_the_locker__0183_967 (right hand): 0 to 1.5 s the hand stands, to 4.5 s it lowers the umbrella to the opening, to 7 s it pushes it in, 7.2 s it lets go, 8.5 s it is out again. In the end no part looks out, the handle's ends lie about 3 cm behind the front.
Lockers: opening, neighbours' doors, vents and shelf fitted with the wrist camera to nine frames, 1 to 2 px; they are those of the older locker sims within 3 mm: opening 235 mm wide, shelf 21 cm under its top, door open by about 115 degrees. It swings freely.
Umbrella: the head camera fitted to the lockers in four frames, then the umbrella as a thing held still by the hand in three of them and two wrist frames, 1 to 3 px (about 3 mm): sleeve 247 mm long, 72 mm wide at the ribs, 76 at its flat end; the C 71 mm high, 31 mm inside, bar 20 x 13 mm.
Its longer leg shows for 115 mm; that both legs end about there comes from the last frames, where they lie on the shelf. Snack bag about 92 x 145 mm, 2 cm from the front right corner; the marker lies on the locker's floor.
Different from the video: the sleeve is stiff here, the real one is loose cloth that gives where it touches (ego-hard/needs/umbrella_in_locker.md has the numbers). The recording's closed jaws stick inside the C, its bend on their tips; the Franka's fingers are too short for that, so it holds
both legs of the C from behind, the umbrella in the same place. The red cards on the table, the plastic sheet hung over the right side of the lockers and the key rings are thinner than 1 mm or nearly so and are left out.
Guessed: the umbrella's weight (.33 kg), the handle's soft matt coat (friction of rubber; the sleeve on the shelf .4), its height across the view of the head camera (42 to 48 mm), the lockers' depth (.42 m; the umbrella's far end came to .39), the marker's and the bag's weight, the shelf's height over the floor, the table.
Path: worked out. To 4.4 s the umbrella goes exactly as recorded (--lean -.0259 -.0236), then it is laid flat and pushed in straight: the recorded end has it turned 20 degrees to the left, there the stiff sleeve would stand 3 cm deep in the wall.
Only the Franka plays it (tools.run --arm); the default hand drops the umbrella on this path."""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import hinge, loose
from tools.run import SIMS

SPOT, YAW, SHELF = (.4403, .3538), 1.19, 1.1154         # the lockers' middle on the floor, where they face; height of the open locker's shelf
_z = np.load(SIMS/'umbrella_in_locker/umbrella_in_locker.npz')
hand = _z['source_goals'][0, 0]
# The umbrella in the recording's hand (x across the jaws, -z out of the fingers), fitted to head and wrist pictures: the way of its shaft, and the front of the handle's bend on that line.
ALONG = np.array([.0485, .317, -.947])
ALONG = ALONG/np.linalg.norm(ALONG)
UP = np.array([0, 1., 0])-ALONG[1]*ALONG
UP = UP/np.linalg.norm(UP)
FRONT = np.array([-.0034, -.0165, -.0347])
IN_HAND = np.stack([ALONG, np.cross(UP, ALONG), UP], 1)


def place(x, y, z=0.):
    """A place given in the frame of the open locker: x from its left edge, y inward, z above its shelf."""
    a, x = np.radians(YAW), x-.422
    return [float(SPOT[0]+x*np.cos(a)-y*np.sin(a)), float(SPOT[1]+x*np.sin(a)+y*np.cos(a)), float(SHELF+z)]


_R = quat_mat(hand[3:7])
scene = dict(
    title='Push the umbrella into the open locker, onto the shelf beside the snack bag, until all of it is inside', task='hifi4_put_the_umbrella_in_the_locker__0183_967', exposure=1.1, floor=0, start_over='path first', holding=.0712,
    objects=[
        dict(name='umbrella', model='curved_handle_umbrella', at=(hand[:3]+_R @ FRONT).tolist(), quat=mat_quat(_R @ IN_HAND).tolist(), **loose('rubber', .33, glide=.4)),
        dict(name='snack', model='locker_snack_bag', at=place(.190, .135, .0003), yaw=YAW-2, **loose('plastic', .06)),
        dict(name='marker', model=('board_marker', dict(r=.0088, length=.138)), at=place(.224, .090, .9322-SHELF+.0090), quat=mat_quat(np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])).tolist(), **loose('plastic', .015)),
        dict(name='lockers', model=('locker_bank', dict(pull=(.010, .038, .106), moving=(1, 2), q0=1.98)), at=[*SPOT, 0], yaw=YAW, joints={'door': hinge(2., .258, q0=1.98)}),
        dict(name='room', model=('induction_loft', dict(x0=-2.2, x1=2.6, y0=-3.0, y1=.55, h=2.9, floor='grey', back='windows', left='brick')), at=[*SPOT, 0], yaw=YAW),
        dict(name='desk', model=('white_desk', dict(size=(1.0, .6))), at=[-.75, .52, .74], yaw=YAW),
    ],
    views=[dict(eye=(-.55, -.60, 1.65), target=(.12, .25, 1.18), fov=58), dict(eye=(.65, -.75, 1.60), target=(.10, .30, 1.15), fov=55)],
)


GRIP = dict(s=-.092, up=.01475, gap=.055)               # where the Franka holds the C: across the ends of both legs, from behind


def demo(s=GRIP['s'], up=GRIP['up'], gap=GRIP['gap'], last=(.085, .146, .031)):
    """The recorded way of the umbrella to the locker, 4.4 s, then straighter than there and with the C laid flat; the hand holds both legs of the handle from behind. Goals, 100 per second."""
    from scipy.spatial.transform import Rotation, Slerp
    g = _z['source_goals'][:440, 0].astype(float)
    r = np.stack([quat_mat(q) for q in g[:, 3:7]])
    turn, spot = r @ IN_HAND, g[:, :3]+r @ FRONT
    a, ease = np.radians(YAW), lambda n: (1-np.cos(np.pi*np.arange(1, n+1)/n))/2
    along, over = np.array([-np.sin(a), np.cos(a), .012]), np.array([np.cos(a), np.sin(a), 0])
    along /= np.linalg.norm(along)
    end, f = np.stack([along, np.cross(over, along), over], 1), ease(420)
    q = Slerp([0, 1], Rotation.from_matrix([turn[-1], end]))(np.minimum(1, 1.6*f)).as_matrix()
    way = spot[-1]+f[:, None]*(np.array(place(*last))-spot[-1])
    way[:, 2] = spot[-1, 2]+np.clip(1.25*f-.05, 0, 1)*(SHELF+last[2]-spot[-1, 2])
    turn, spot = np.concatenate([turn, q, np.repeat(q[-1:], 60, 0)]), np.concatenate([spot, way, np.repeat(way[-1:], 60, 0)])
    hold = np.stack([[0, 0, 1.], [0, 1., 0], [-1., 0, 0]], 1)
    p, h = spot+turn @ np.array([s, 0, up]), turn @ hold
    out = np.column_stack([p, [mat_quat(m) for m in h], np.full(len(p), gap)])
    let = np.repeat(out[-1:], 60, 0)
    let[:, 7] = np.linspace(gap, .080, 60)
    off = np.repeat(let[-1:], 260, 0)
    off[:, :3] -= along*(.20*np.r_[ease(200), np.ones(60)])[:, None]
    out = np.concatenate([out, let, off])
    out[1:, 3:7] *= np.cumprod(np.where((out[:-1, 3:7]*out[1:, 3:7]).sum(1) < 0, -1, 1))[:, None]
    return out[:, None].astype(np.float32)


def success(r):
    p = r.points('umbrella')
    a = np.radians(YAW)
    q = p-place(0, 0)
    x, y, z = q[:, 0]*np.cos(a)+q[:, 1]*np.sin(a), -q[:, 0]*np.sin(a)+q[:, 1]*np.cos(a), q[:, 2]
    return dict(inside=bool(y.min() > 0 and x.min() > 0 and x.max() < .26), on_the_shelf=bool(z.min() > -.004 and z.max() < .2), still=r.speed('umbrella') < .02, released=float(np.linalg.norm(r.points('umbrella', 'hand'), axis=1).min()) > .06,
                front_mm=float(1e3*y.min()), low_mm=float(1e3*z.min()))
