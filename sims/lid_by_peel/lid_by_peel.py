"""Source: https://hd-epic.github.io/ (dataset) | 410.7–414.5 s | Licence: CC BY-NC 4.0

HD-EPIC P03-20240217-210958 410.7–414.5 s, CC BY-NC 4.0.
Start in hand at the transfer, as at 411.4 s, own path. Rigid moulded PP.
Original 1408x1408 at 4 Hz from 410 s. Rays from the published SLAM:
far right top corner (1129,843), (1083,825), (1110,841), (1156,875),
(1191,865) in samples 4/6/7/8/10 intersect within 3 mm. Near right
and left corners give 275 x 458 at 155 above feet. Back rail sample 9
(1157,868) to (973,768), 11 intervals on this plane = 188 mm. Wires
~2 px, estimate 2.2 mm. Round rectangle fit to 18th silhouette ~300 x
216, R65–70. Lip from sample 1, ~21 px over ~473 px long edge, ~13 mm
including both flanges, uncertain 2 mm. Web 1.5 guessed. Side play .95.
Board by same rails ~310 x 210. Pan, lower shelf and wire bends estimated.
"""
import numpy as np
from engine.materials import loose
from engine.compile import mat_quat


def lean(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


START = [.119, -.080, .365]
ANGLE = -22
scene = dict(task='lid_by_peel', title='Stand the translucent plastic lid upright in the drying rack beside the wooden board and let go',
             holding=.013, clearance=1., exposure=.45,
             objects=[dict(name='lid', model='lunch_lid', at=START, quat=mat_quat(lean(ANGLE)).tolist(), **loose('plastic', .107)),
                      dict(name='board', model='wood_peel', at=[-.0684, 0, .256], **loose('wood', .47)),
                      dict(name='rack', model='wire_dryer', at=[0, 0, .0001], **loose('metal', .88)),
                      dict(name='pan', model='small_pan', at=[-.055, -.206, .0725],
                           quat=[-.1465, 0, 0, .98921], **loose('metal', .44)),
                      dict(name='counter', model='kitchen_counter', at=[0, 0, 0])],
             views=[dict(eye=(.61, -.64, .63), target=(0, -.035, .22), fov=52),
                    dict(eye=(.65, .24, .46), target=(0, 0, .20), fov=49)])


def success(r):
    p = r.points('lid', 'rack')
    x, y, z = r.local(r.frame('lid')[1], 'rack')
    bx, by, bz = r.local(r.frame('board')[1], 'rack')
    # Below top rail height, between the rails. Any slot counts, the text says no more than beside.
    return dict(in_rack=abs(x) < .225 and abs(y) < .112 and .049 < p[:, 2].min() < .1575,
                upright=abs(r.tilt('lid', axis=(1, 0, 0))-90) < 22,
                beside=abs(bx-x) < .25 and abs(by-y) < .13 and bz > .18,
                released=r.released('lid'),
                still=max(r.speed(n) for n in ('lid', 'rack', 'board', 'pan')) < .035,
                bottom_mm=1000*p[:, 2].min(), off_mm=x*1000)
