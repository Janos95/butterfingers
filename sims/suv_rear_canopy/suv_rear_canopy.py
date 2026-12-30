"""Source: https://assembly-101.github.io/ (dataset) | 200.7–202 s | Licence: CC BY-NC 4.0

Assembly101 a28, nusar-2021_action_both_9013-a28_9013_user_id_2021-02-02_134923,
C10115 and C10118 at 200.7–202 s, before the screws go in. CC BY-NC 4.0,
non-commercial (pablovela5620/assembly101-720p). Own path from the tilted carry.

Top view at 1080 wide: deck ~175 x 102 px, canopy 41 x 96, bosses 46 px apart.
Side: wheel 53 px and canopy 66 x 50. Scale estimated from the operator's
hand. The sockets underneath at 199 s and the tubular posts at 198 s are
visible but their engagement depth and 1 mm radial play are estimates.
Simplified shell, axle friction, masses, walls and unmodelled loose tools.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from engine.materials import loose

BASE = np.array([.568, -.045, .0001])
TURN = Rotation.from_euler('z', 35, degrees=True)
LEAN = Rotation.from_euler('y', -20, degrees=True)
START = BASE + TURN.apply([-.026, 0, .132])
scene = dict(task='suv_rear_canopy', holding=.004, start_over='path first', exposure=.55, clearance=1.,
             title='Fit the black canopy over the spare wheel on the green SUV. Seat both lower rails flat with both roof holes aligned over the green screw posts, then let go.',
             objects=[
                 dict(name='canopy', model='canopy', at=START.tolist(), quat=(TURN*LEAN).as_quat().tolist(), **loose('plastic',.038)),
                 dict(name='suv', model='toy_suv', at=BASE.tolist(), yaw=35, **loose('plastic',.29),
                      joints={f'wheel{i}': dict(mass=.018, friction=.002, damping=.001, mu=.45) for i in range(4)}),
                 dict(name='table', model='toy_suv_bench', at=[0,0,0]),
                 dict(name='room', model=('loft',dict(x0=-2.,x1=2.,y0=-2.,y1=1.)), at=[0,0,-.75])],
             views=[dict(eye=(.73,-.45,.38),target=(.594,-.02,.107),fov=40),
                    dict(eye=(.34,.38,.34),target=(.595,-.02,.107),fov=42)])


def success(r):
    a, b = r.frame('canopy')
    u, v = r.frame('suv')
    posts = np.array([[.016,y,z] for y in (-.026,.026) for z in (.015,.036)])
    rails = np.array([[x,y,0.] for x in (-.022,.024) for y in (-.051,.051)])
    err = np.linalg.norm(((posts @ a.T + b-v) @ u-posts)[:,:2],axis=1).max()
    gap = abs(((rails @ a.T + b-v) @ u)[:,2]-.074).max()
    return dict(both_posts=err < .0013, both_rails=gap < .0016, upright=u[2,2]>.98,
                released=np.linalg.norm(r.points('canopy')-r.frame('hand')[1],axis=1).min()>.04, still=r.speed('canopy')<.025,
                miss_mm=1000*err, gap_mm=1000*gap)
