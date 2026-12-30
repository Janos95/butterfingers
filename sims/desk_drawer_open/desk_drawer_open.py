"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0146/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=3774.720,3785.600 | 3774.720–3785.600 s | Licence: CC BY 4.0

Pull open the top-left drawer of the white study desk.
Recording: hifi4_open_the_drawer_of_the_desk__0146_273, right hand.

The operator walks up to the white hutch desk against the brick wall (0.0-2.9 s), then stands still.
The right gripper grasps the flared brass knob of the top-left pedestal drawer at 4.5 s (recorded gap 15.5-15.8 mm),
pulls the drawer straight out 18.9 cm along yaw -31.2 deg during 5.0-7.8 s, releases at 8.0-8.2 s and retracts (10.8 s).

Measured from pull-line fit (5.0-7.8 s: max dev 6.7 mm, pitch 2.2 deg, pull 18.9 cm) and wrist frames (w75-w215,
--tip 322,331; marker cap on desk top at z = +6 mm with TABLE_Z = 0.571). Guesses: drawer mass (2.2 kg), room layout
beyond the desk and brick wall.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose, slide

# Pull direction from 5.0-7.8 s fit: u = (+0.8545, -0.5180, 0), desk yaw = 58.8 deg so local -y = u.
# Hand pad midpoint at 5.0 s (holding knob): (-0.030, +0.137, -0.138).
# Knob in desk_with_hutch sits at local (0, -0.0148, -0.1388); knob front tip at y = -0.032.
YAW = 58.8
KNOB = (-.030, .137)                                      # world (x, y) of knob grip center (local y = -0.024)
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
_a = np.radians(YAW+32)
_ca, _sa = np.cos(_a), np.sin(_a)
# Lay marker_pen (local +z along barrel, +x along clip) flat on table with clip pointing up (+z_world)
Q_PEN = mat_quat(np.array([[0, -_sa, _ca], [0, _ca, _sa], [1, 0, 0]])).tolist()


def at(x, y, z=0.):
    """A place in the desk's frame: x along front, y into desk, z above desk top."""
    yy = y + .046                                         # shift so local y = -0.046 lies at KNOB
    return [KNOB[0]+c*x-s*yy, KNOB[1]+s*x+c*yy, z]


scene = dict(
    title='Open the top-left drawer of the white desk at least 12 cm',
    task='hifi4_open_the_drawer_of_the_desk__0146_273',
    exposure=.75,
    real={'desk/drawer': .189},
    objects=[
        dict(name='desk', model=('desk_with_hutch', dict(knob=.0170, back=False)), at=at(0, 0, 0), yaw=YAW,
             joints={'drawer': slide(2.2, 'runner')}),
        dict(name='marker', model='marker_pen', at=at(-.08, .08, .0056), quat=Q_PEN, **loose('plastic', .02)),
        dict(name='box', model='desk_box', at=at(.25, .36, .0003), yaw=YAW, **loose('wood', .35)),
        dict(name='chair', model='office_chair', at=at(.95, -.55, -.735), yaw=YAW+210),
        dict(name='room', model=('hutch_loft', dict(floor='marble', back='brick', left='brick', right='windows',
                                                  x0=-2.2, x1=2.2, y0=-2.4, y1=.59)), at=at(0, 0, -.735), yaw=YAW),
    ],
    views=[
        dict(eye=at(.45, -.78, .55), target=at(.05, .05, -.10), fov=54),
        dict(eye=at(-.35, -.72, .48), target=at(.05, .05, -.10), fov=52),
    ],
)


def success(r):
    q = [r.angle('desk/drawer', i) for i in range(-50, 0)]
    return dict(
        open=q[-1] > .12,                                 # real pull ~18.9 cm; half fails
        still=np.ptp(q) < .002,
        released=r.distance('hand', 'desk/drawer') > .06,
        others_stay=all(np.linalg.norm(r.track(n)[-1, :2]-r.track(n)[0, :2]) < .06 for n in ('marker', 'box')),
        travel_m=float(q[-1]),
    )

# desk_box: wooden desk box, office, desk
