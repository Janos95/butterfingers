"""Source: https://rh20t.github.io/ (dataset) | 0.1–46.8 s | Licence: CC BY-SA 4.0

A writing brush is hung by the loop at its end on a peg of a brush rack.

From RH20T, configuration 3, task 45, scene 4, episode 162 (CC BY-SA 4.0). Measured with the calibrated cameras (wrist 2 mm, outside 1.2 pixels): brush and rack stand where they did;
pegs 36.6 mm apart, 329 mm above the mat, the two rows 50 mm from tip to tip, beam 14 mm; each peg ends in a bulb of 7.6 mm behind which its neck is 4.2 mm; one peg of the far row is missing;
brush 241 mm long and 8.5 mm thick; loop 23 mm long, 5.5 mm wide inside, cord 1.5 mm.
Guessed: weights .012 and .62 kg, stiffness of the cord, friction, the shape of the feet and of the carved beam, the picture on the mat.
What is hard: the loop is narrower than the bulb and has to be pushed over it, at the far end of a brush that is held in the middle; the wrist camera sees the other end of the brush.
The path is ours. Passes when the cord lies over a peg between bulb and beam and the brush hangs from it alone, let go, with the rack standing.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import MU, loose

TOP, TIP = np.array([.8074, -.1319, .0052]), np.array([.5880, -.0170, .0052])          # the brush lies there: the end with the cord, the other end
RACK, TURN = (.7230, .1935), float(np.degrees(np.arctan2(-.0848, .1192)))              # the middle of the rack; its beam's direction
up = (TOP-TIP)/np.linalg.norm(TOP-TIP)                   # the brush's own z: out at the end with the cord
side = np.cross([0, 0, 1.], up)
Q = np.stack([side, np.cross(up, side), up], 1)
at = lambda x, y, z: (TOP+Q @ [x, y, z]).tolist()
loop = [(-.0013, 0, .0015), (-.0021, 0, .0050), (-.0032, 0, .0100), (-.0036, 0, .0150), (-.0031, 0, .0195), (-.0017, 0, .0222), (0, 0, .0230)]
loop = loop+[(-x, y, z) for x, y, z in loop[-2::-1]]

scene = dict(
    title='Hang the writing brush by its cord loop on one of the pegs of the black brush rack', task='rh20t_cfg3_0162', exposure=.5, clearance=1.,
    objects=[
        dict(name='brush', model='clear_brush', at=TOP.tolist(), quat=mat_quat(Q).tolist(), **loose('lacquer', .012)),
        dict(name='rack', model='brush_rack', at=[*RACK, .0002], yaw=TURN, **loose('wood', .62)),
        dict(name='mat', model='painted_mat', at=[.62, .02, 0], yaw=0),
        dict(name='room', model=('shell', dict(back=1.6, half=(1.9, 1.7))), at=[.62, 0, 0], yaw=-90),
    ],
    physics=dict(cable_loops=16),
    cables=[dict(name='cord', radius=.00075, density=.0013, EI=5e-7, friction=MU['cloth'], step=.0026, rgb=(.30, .22, .19), clear=1,
                 start=dict(to='brush', at=[-.0013, 0, 0], dir=[0, 0, 1]), end=dict(to='brush', at=[.0013, 0, 0], dir=[0, 0, 1]), points=[at(*p) for p in loop])],
    views=[dict(eye=(.42, .30, .52), target=(.70, .10, .20), fov=52), dict(eye=(.95, .50, .50), target=(.70, .13, .25), fov=45)],
)


def success(r):
    """The cord lies over a peg between its bulb and the beam, and the peg alone carries the brush."""
    b = r.points('brush')
    n = np.array([r.local(p, 'rack') for p in r.nodes[-1]])
    x, y, z = n[n[:, 2].argmax()]
    side = abs(y)
    k = round(x/.0366-.5)+.5
    return dict(over_a_peg=.007 < side < .0205 and abs(x-k*.0366) < .006 and .3300 < z < .3365, off_the_mat=b[:, 2].min() > .05, hangs=r.speed('brush') < .15, rack_stands=r.tilt('rack') < 3,
                released=np.linalg.norm(b-r.frame('hand')[1], axis=1).min() > .04, node_mm=1e3*z, along_mm=1e3*side)
