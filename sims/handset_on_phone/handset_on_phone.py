"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0047/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=9367.360,9380.480 | 9367.360–9380.480 s | Licence: CC BY 4.0

Lay the handset back onto the telephone. built for hardness; not measured finely.

Film: HiFi-UMI-2K put_down_the_phone_handset__0047_602 (CC BY 4.0), 0 to 13.1 s: the right hand takes the beige handset, which lies on its two cups on a white table, by its sides, carries it 35 cm to the telephone,
turns it by some 35 degrees and lays it into the cradle on the left of the keys (10 s); the coiled cord follows. It is the telephone of phone_up, measured there: cradle and wells leave 1.7 mm on either side of the
handset and 3 mm at its ends, the wells are 3 mm deep. Places here are read by eye from the head picture (some 2 cm). THE PATH IS OURS, with the Franka.
Stand-ins: the coiled cord is a smooth soft one that does not stretch, long enough. Guesses: weights (telephone .55 kg, handset .16 kg), friction. Left out: plants and the rest of the room, all over 15 cm from the way.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import MU, loose

SLOPE, FRONT = 12., .020                                 # of the telephone's face
WIDTH, DEPTH = .165, .210
SEAT = np.array([.0360, .0058, -.0069])                  # the handset's origin in the frame of the face, when it lies in both wells
YAW, MID = -120., np.array([.555, .150])                 # the telephone: direction, middle of its foot
a, b = np.radians(YAW), np.radians(SLOPE)
turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
LIE = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
AT = np.array([*MID, 0])-turn @ [WIDTH/2, DEPTH/2, 0]
spot = lambda x, y, z: (AT+turn @ [x, y, z]).tolist()    # in the telephone's axes
HAND, HYAW = np.array([.330, -.175, .0002]), -86.        # the handset's near end on the table, its direction
c, s = np.cos(np.radians(HYAW)), np.sin(np.radians(HYAW))
near = lambda y, z: [float(HAND[0]-s*y), float(HAND[1]+c*y), z]              # behind (y < 0) or along the handset

scene = dict(
    title='Lay the handset back onto the telephone, so that both its ends sit down in the two hollows of the cradle beside the keys. Then move the hand away', task='handset_on_phone', exposure=.3,
    objects=[
        dict(name='handset', model=('slim_handset', dict(wide=.0570, high=.044, back=4.5, rgb=(.84, .81, .72))), at=HAND.tolist(), yaw=HYAW, **loose('plastic', .16)),
        dict(name='phone', model=('cradle_phone', dict(slope=SLOPE, front=FRONT, rgb=(.84, .81, .72))), at=[*AT[:2].tolist(), .0001], yaw=YAW, **loose('rubber', .55)),
        dict(name='desk', model='stapler_white_desk', at=[.12, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-1.8, x1=2.2, y0=-2.2, y1=2.0, floor='planks', back='white', left='white')), at=[0, 0, -.74]),
    ],
    cables=[dict(name='cord', radius=.0042, density=.05, EI=4e-6, friction=MU['plastic'], step=.012, rgb=(.80, .77, .68),
                 start=dict(to='phone', at=[-.004, .030, .012], dir=[-1, 0, 0]), end=dict(to='handset', at=[0, -.010, .016], dir=[0, -1, 0]),
                 points=[spot(-.030, .028, .008), spot(-.060, .000, .0044), [.460, .235, .0044], [.390, .190, .0044], [.330, .110, .0044], [.300, .020, .0044], [.270, -.060, .0044], [.262, -.130, .0044], near(-.045, .008), near(-.030, .014)])],
    views=[dict(eye=(1.05, -.35, .55), target=(.48, .02, .02), fov=42), dict(eye=(.50, .75, .30), target=(.50, .10, .03), fov=36)],
)


def success(r):
    p = (r.points('handset', 'phone')-[0, 0, FRONT]) @ LIE                   # in the frame of the sloping face: seated, the cups' rims are 7 mm below it; on a well's edge a corner stands 1 to 3 mm higher (measured: seated -7.0 to -6.65, not seated -5.95 and up)
    lo, hi = p.min(0), p.max(0)
    left, near = p[:, 0] < (lo[0]+hi[0])/2, p[:, 1] < lo[1]+.04
    far = p[:, 1] > hi[1]-.04
    corners = np.array([p[e & s][:, 2].min(initial=.1) for e in (near, far) for s in (left, ~left)])      # the lowest point at each corner: all four have to be down
    slid = np.linalg.norm(r.frame('phone')[1][:2]-r.frame('phone', 0)[1][:2])
    return dict(both_ends_down=bool(corners.min() > -.0080 and corners.max() < -.0063), in_cradle=bool(lo[0] > -.002 and hi[0] < .070 and lo[1] > -.014 and hi[1] < DEPTH+.003), back_up=bool(r.tilt('handset') < SLOPE+3),
                phone_stands=r.tilt('phone') < 3, still=r.speed('handset') < .03, released=np.linalg.norm(r.points('handset', 'hand'), axis=1).min() > .01, lowest_mm=1e3*corners.min(), highest_mm=1e3*corners.max(), slid_mm=1e3*slid)
