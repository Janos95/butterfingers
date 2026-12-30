"""Source: https://www.youtube.com/watch?v=UHlWwQfVoNU | 58–101 s | Licence: CC BY

Put the three shaving heads into the shaver's frame, lay the holder over them and lock it. built for hardness; not measured finely.

Film: youtube UHlWwQfVoNU (CC BY), 58 to 101 s: hands lay three round shaving heads, back up, into the black triangular frame, then lay the black holder with its three rings over them and turn its grip until it locks.
Measured in pictures of 1440 lines with the rim of a head taken for 23.7 mm (Philips SH30): frame 57 mm wide, heads 24.2 mm from middle to middle, grip some 13 mm. A head's body has .2 to .4 mm of play in its hole (three guides),
its two notches .3 mm on either side of the ribs; a head that is not turned right stands 1.6 mm proud, and then the holder does not lock.
In the film the left hand holds the frame: here it is fixed, face down on a rubber ring. THE PATH IS OURS, with the Franka.
Guesses: heights (rim 3.2 mm over the seats), the shape of the lock (three lobes on a post, .3 mm of play), weights. Stand-ins: cutter and cap of a head are one piece; the lock holds by friction, it does not click;
the wire that sticks out of the frame is left out.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import MU, loose

SEAT, RING = .0130, .0140                                # as SHAVER in models/shaver_and_clock.py
FRAME, YAW = np.array([.500, .030]), 20.
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
SEATS = [FRAME+RING*(np.array([[c, -s], [s, c]]) @ [np.cos(np.radians(m)), np.sin(np.radians(m))]) for m in (90, 210, 330)]
HEADS = [(.470, -.060, 65.), (.545, -.085, 120.), (.455, -.135, 5.)]        # where they lie, where their notches point
HOLDER, HYAW = (.560, .125), -35.

scene = dict(
    title='Put the three round shaving heads, as they lie there with their backs up, into the three holes of the black shaver frame, each turned so that it sinks onto its seat. Then lay the black holder with its three rings over them and turn its round grip counterclockwise until it is locked under the post in the middle. Then move the hand away',
    task='shaver_heads', exposure=.45, clearance=0., physics=dict(iterations=12),      # light things in jaws that shut hard need more rounds
    objects=[
        *[dict(name=f'head_{i+1}', model='shaving_head', at=[x, y, .0001], yaw=a, **loose('metal', .004)) for i, (x, y, a) in enumerate(HEADS)],
        dict(name='holder', model='shaver_holder', at=[*HOLDER, .0001], yaw=HYAW, **loose('plastic', .004), joints={'grip': dict(mass=.002, friction=.004, damping=.0002, mu=MU['plastic'])}),
        dict(name='frame', model='shaver_head_frame', at=[*FRAME.tolist(), 0], yaw=YAW, mu=MU['plastic']),
        dict(name='desk', model='shaver_desk', at=[.12, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-1.8, x1=2.2, y0=-2.2, y1=2.0, floor='planks', back='white', left='white')), at=[0, 0, -.74]),
    ],
    views=[dict(eye=(.86, -.10, .34), target=(.50, .01, .01), fov=34), dict(eye=(.50, .32, .22), target=(.50, .02, .01), fov=30)],
)


def success(r):
    heads = [r.frame(f'head_{i}') for i in (1, 2, 3)]
    inn = []
    for p in SEATS:                                      # any head in any hole: down on its seat, level
        inn.append(any(np.linalg.norm(t[:2]-p) < .0008 and abs(t[2]-(SEAT-.004)) < .0005 and R[2, 2] > .998 for R, t in heads))
    R, t = r.frame('holder')
    G, _ = r.frame('holder/grip')
    turned = (np.degrees(np.arctan2(G[1, 0], G[0, 0]))-YAW) % 120
    on = np.linalg.norm(t[:2]-FRAME) < .0008 and abs(t[2]-(SEAT+.001)) < .0006 and R[2, 2] > .998
    return dict(heads_in=sum(inn) == 3, holder_on=bool(on), locked=bool(on and 42 < turned < 78), still=max(r.speed(n) for n in ('head_1', 'head_2', 'head_3', 'holder')) < .03,
                released=np.linalg.norm(r.points('holder', 'hand'), axis=1).min() > .01, seated=sum(inn), turned_deg=float(turned), holder_mm=1e3*(t[2]-SEAT-.001))
