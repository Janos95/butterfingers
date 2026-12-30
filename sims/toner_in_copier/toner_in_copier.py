"""Source: https://holoassist.github.io/ (dataset) | 58–71 s | Licence: CDLA-Permissive-2.0

Push the black toner bottle into its hole in the copier (Ricoh MP C305).

Recording: HoloAssist z157-aug-27-22-printer_big, 58 to 71 s (CDLA-Permissive-2.0). The bottle is brought to the copier from the front, its head goes into the empty hole on the far left, and it is pushed in by its end until only
the round knob shows, level with the knobs of the other three.

Measured from the headset's camera and its recorded poses (points of six pictures meet to 1 to 2.5 mm; the copier comes out 502 mm wide, its data sheet says 498): the four axes (75, 67 and 71 mm apart), black bottle 57 mm thick
(+-1.5), knob 36, hole 60 (+-2) in a plate 15 mm behind the knobs' faces, the opening's upper edge 41 mm above the axis and its left wall 31 mm beside it, the hood, the strip, the flap. Length 425 mm (+-10) from its picture on the
window sill. So 1.75 mm of air all round in the hole.
Guesses: everything inside, which no picture shows: two rails, a seat for the flat topped head with 1.5 mm of air and a funnel mouth, a ceiling as high as the opening. Weight 400 g, friction. Height above the floor 80 cm.
STAND-INS: the real machine's shutter and latch, which give the last 10 mm some resistance, are missing; the other three bottles are fixed.

THE PATH IS OURS: held from above behind its middle, in as far as the hood lets the hand; taken again at its end, pushed on; the last 9 cm with the closed finger tips from the front.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose
from tools.run import path

AXIS = .245                                              # height of the bottle's place above the flap; z = 0 is about the flap
GRIP = .150                                              # the hand holds it that far from the knob's face


def turn(yaw=0., pitch=0.):
    a, b = np.radians([yaw, pitch])
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])


START, YAW = np.array([-.050, -.460, AXIS+.070]), 8.       # the hand at the start
knob = START-turn(YAW) @ [0, GRIP, 0]

scene = dict(
    title='Push the black toner bottle into the empty round hole at the far left of the copier, label upwards, as far as it goes, until the face of its round grey knob is level with the knobs of the other three bottles, and let go of it',
    task='toner_in_copier', exposure=.5, holding=.0570, floor=AXIS-.80, clearance=1.75,
    objects=[
        dict(name='toner', model='copier_toner', at=knob.tolist(), quat=mat_quat(turn(YAW)).tolist(), **loose('plastic', .40)),
        dict(name='copier', model='copier', at=[0, 0, AXIS]),
        dict(name='room', model='copier_corner', at=[0, 0, AXIS]),
    ],
    views=[dict(eye=(.55, -.75, .75), target=(.05, -.05, .25), fov=50), dict(eye=(-.10, -.65, .50), target=(.03, .0, .24), fov=50)],
)


def demo():
    """Keys: s, place, turn, jaws. The knob's face is `GRIP` behind the hand; .0315 is half the palm, which must stay before the hood."""
    I, out = turn(), .076
    z, stop = AXIS-.0012, -.034
    k = [(0, START, turn(YAW), .050), (.5, START, turn(YAW), .050), (2.5, (0, -.330, z+.001), I, .050), (3.5, (0, -.260, z+.0008), I, .050), (8., (0, stop, z), I, .050), (8.4, (0, stop, z), I, .050), (9.2, (0, stop, z), I, .070),
         (10.2, (0, stop, z+.075), I, .070), (11.6, (0, stop-.095, z+.075), I, .070), (12.8, (0, stop-.095, z), I, .070), (13.6, (0, stop-.095, z), I, .050), (14., (0, stop-.095, z), I, .050), (17., (0, stop, z), I, .050),
         (17.4, (0, stop, z), I, .050), (18.2, (0, stop, z), I, .070), (19.2, (0, stop, z+.075), I, .070), (20.5, (0, -.190, z+.090), turn(0, 35), .010), (22.5, (0, -.150, z), turn(0, 80), .0), (23.5, (0, -.115, z), turn(0, 80), .0),
         (27.5, (0, -.0070, z), turn(0, 80), .0), (28.3, (0, -.0070, z), turn(0, 80), .0), (29.8, (0, -.090, z), turn(0, 80), .0), (31., (0, -.120, z), turn(0, 80), .0)]
    return path([(t, np.asarray(p, float), r, g) for t, p, r, g in k])


def success(r):
    x, y, z = r.local(r.track('toner')[-1][:3], 'copier')
    along, up = r.frame('toner')[0][:, 1], r.frame('toner')[0][:, 2]
    # seated, its knob's face is .5 mm behind the line of the others; with the head before its seat it stands out 50 mm, with the shoulder on the funnel 40
    return dict(all_the_way_in=-.004 < y < .003, in_the_left_hole=abs(x) < .004 and -.005 < z < .004, straight=along[1] > .999, label_up=up[2] > .95, still=r.speed('toner') < .02,
                released=np.linalg.norm(r.points('toner', 'hand'), axis=1).min() > .03, out_mm=-1e3*y, side_mm=1e3*x, high_mm=1e3*z)
