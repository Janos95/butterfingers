"""Source: https://rh20t.github.io/ (dataset) | 0.1–42 s | Licence: CC BY-SA 4.0

RH20T cfg5 episode 733, task_0053_user_0007_scene_0004_cfg_0005, CC BY-SA 4.0, 0.1–42 s.
9702: 182 px green plate and 54 × 11 px peg, roughly 182 and 55 × 11 mm.
1850: centres about 1.2 diameters apart, green behind white. Both loose.
Plate spacing from the two grips. Assumed rim normal follows the direction of
the closing jaws at 22.3 s, 20 degrees up from horizontal. Thickness 2.3 mm,
plate heights 31.5 and 40.5, table height, masses and spring are estimates.
Cloth represented by the fixed tabletop. A torsion spring closes the two rigid
halves. At .395 rad the teeth are 8.8 mm apart. The hidden rim has ~3 mm per side.

The path is ours. Recorded Franka joints at 10 Hz and widths in mm replayed
first, interpolated to 100 Hz and limited to 80 mm. Grip remains at 6.5 mm
instead of 5.0 while carrying. The plate starts to tilt at 33.5 s, moves
8.5 mm and the peg lands inside instead of over the rim when released.
Here the hand squeezes 23 mm from the pivot and approaches each rim along
its slope, carrying the open clip across the table and releasing it.
"""
import numpy as np

from engine.materials import hinge, loose
from engine.compile import mat_quat

GREEN = np.array([.4832, .095, .03505])
WHITE = np.array([.597, -.100, .03505])
SLOPE = np.arctan(2.75)
OPEN = .111


def axes(yaw, slope):
    c, s = np.cos(yaw), np.sin(yaw)
    a, b = np.cos(slope), np.sin(slope)
    return np.array([[c*a, -s, -c*b], [s*a, c, -s*b], [b, 0, a]])


def pivot(plate, yaw):
    return plate + [.09342*np.cos(yaw), .09342*np.sin(yaw), .0404]


YAW = np.pi/2+.17
scene = dict(
    task='peg_change_plate', exposure=.5,
    title='Take the red clothes peg off the green plate and clip it onto the rim of the white plate. Let go and move your hand away.',
    objects=[dict(name='peg', model='spring_peg', at=pivot(GREEN, YAW).tolist(),
                  quat=mat_quat(axes(YAW, SLOPE+OPEN/2)).tolist(), **loose('plastic', .0034),
                  joints=dict(top=hinge(.0028, .024, 'fold', stiffness=.12, rest=-.22))),
             dict(name='green', model=('peg_rim_plate', dict(rgb=(.60, .81, .66))), at=GREEN.tolist(), **loose('plastic', .091)),
             dict(name='white', model=('peg_rim_plate', dict(rgb=(.92, .92, .93), rise=.009)), at=WHITE.tolist(), **loose('plastic', .091)),
             dict(name='table', model='peg_table', at=[.5, 0, .035]),
             dict(name='room', model='loft', at=[0, 0, -.74])],
    views=[dict(eye=(.35, -.46, .78), target=(.54, 0, .045), fov=51),
           dict(eye=(.97, .39, .53), target=(.53, 0, .07), fov=55)])


def success(r):
    # Signed normal distance to the rim mid-surface at each opposing tooth.
    def tooth(name):
        R, t = r.frame(name)
        x, y, z = r.local(t-.0225*R[:, 0], 'white')
        radius = np.hypot(x, y)
        return radius, (z-.040-2.75*(radius-.090))/np.hypot(1,2.75)
    a, u = tooth('peg')
    b, v = tooth('peg/top')
    return dict(on_rim=.079 < min(a, b) and max(a, b) < .092,
                straddling=min(u, v) < -.0007 and max(u, v) > .0007,
                pinching=.0018 < abs(u-v) < .005,
                still=r.speed('peg') < .02 and r.speed('white') < .02,
                released=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in ['peg', 'peg/top']) > .04)
