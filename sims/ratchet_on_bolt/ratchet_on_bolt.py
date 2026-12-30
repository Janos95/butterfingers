"""Source: https://holoassist.github.io/ (dataset) | 121–135 s | Licence: CDLA-Permissive-2.0

Put the ratchet's socket on the bolt of the engine and tighten it. HoloAssist R192-24Oct-ATV, 121 to 135 s (CDLA Permissive 2.0).

The person has turned the little lever on the ratchet's back, pushes the socket over the bolt's head with the thumb behind it, and tightens with short strokes, back and forth, about four in ten seconds; then the ratchet is taken off.
From the film (896 x 504, about .75 mm a pixel by a thumb nail of 12 mm): head of the ratchet 28 mm, socket some 14 mm thick and 25 long, a stroke about 80 degrees. The socket is taken as 10 mm (M6). NOT seen: play (.15 mm
a side; ISO 691 allows .02 to .23), the pawl (36 teeth guessed), how hard the bolt turns (.14 N m guessed), how far it had to go (200 degrees guessed: three strokes), in which way the bolt looks: the camera looks steeply down and sees
the bolt's axis in its picture plane, so it was laid level, towards the robot. STAND-IN: the bolt turns on the spot (it would go .55 mm in), its end is a stop. The path is ours.
"""
import numpy as np

from engine.materials import hinge, loose

BOLT = (.60, 0., .42)                                    # where its washer lies on the flange; robot's base at the origin
TIGHT = 3.5                                              # rad
E = np.array([[0, 0, -1.], [0, 1, 0], [1, 0, 0]])         # engine's x, y, z in the room: up, to the left as the robot sees it, towards the robot
START, TURNED, TIPPED = (.045, .030, .075), 12., 6.       # the ratchet's mouth from the bolt in x, y, z of the engine; how far its handle is turned, how far it leans


def rz(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def lean(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def quat(R):
    w = np.sqrt(1+np.trace(R))/2
    return [float((R[2, 1]-R[1, 2])/4/w), float((R[0, 2]-R[2, 0])/4/w), float((R[1, 0]-R[0, 1])/4/w), float(w)]


scene = dict(
    title='Put the socket of the ratchet on the bolt head on the engine and tighten the bolt until it turns no further; leave the socket on the bolt',
    task='ratchet_on_bolt', exposure=.9, holding=.0248, start_over='path first',
    objects=[
        dict(name='ratchet', model='small_ratchet', at=[float(v) for v in np.array(BOLT)+E@np.array(START)], quat=quat(E@rz(TURNED)@lean(TIPPED)), **loose('metal', .130),
             joints={'socket': hinge(.022, .010, friction=.006, damping=.0002, pawl=36)}),
        dict(name='engine', model='engine_block', at=list(BOLT), quat=quat(E), joints={'bolt': hinge(.010, .010, friction=.14, damping=.006, mu=.3)}),
        dict(name='stand', model='atv_stand', at=[BOLT[0], BOLT[1], 0]),
        dict(name='room', model=('loft', dict(x0=-1.8, x1=2.4, y0=-2., y1=2., floor='grey', back='white', left='white')), at=[0, 0, -.0101]),
    ],
    views=[dict(eye=(.22, -.42, .86), target=(.58, -.02, .43), fov=40), dict(eye=(.20, .40, .80), target=(.58, 0, .43), fov=40)],
)


def success(r):
    R, o = r.frame('ratchet')
    m, z = E.T @ (o-np.array(BOLT)), E.T @ R[:, 2]
    a = -r.angle('engine/bolt')                         # degrees
    return dict(tight=a > np.degrees(TIGHT)-2, socket_on=np.hypot(*m[:2]) < .0015 and m[2] < .0035 and z[2] > np.cos(np.radians(8)), turned=a, mouth_mm=1e3*m[2])
