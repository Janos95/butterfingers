"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-02-05/Mon_Feb__5_15%3A06%3A28_2024/recordings/MP4/28451778.mp4 | 0–1.78 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the silver calculator off the wooden burl bowl and place it on the concrete table.
Recording: DROID TRI+52ca9b6a+2024-02-05-15h-06m-28s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

The arm approaches the silver calculator resting tilted in a rustic carved wood burl bowl on the grey concrete console
table (0.0-4.2 s), pinches its 10.6 mm thick display edge cleanly (4.2-4.6 s), lifts it out of the bowl and carries it
~36 cm across to the empty concrete table on the right (4.6-6.6 s), sets it down flat on the table and releases (6.6-7.5 s).

Measured from calibrated room cameras (droid at, leveled with concrete table slope 0.039,-0.013 -> TOP = -0.0695 m):
burl bowl center [0.583, 0.502], blue painter's tape roll [0.417, 0.682], silver steel bowl [0.633, -0.080];
calculator thickness 10.6 mm from Robotiq jaw width during 4.8-6.6 s; calculator pose from grasp frame at 4.50 s and
bottom-right corner triangulation [0.490, 0.397, -0.036].
Guesses: calculator mass 0.14 kg, tape roll mass 0.12 kg, silver bowl mass 0.28 kg.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, YAW, MID = -.0695, -5.8, (.5380, .3050)
BOWL_XY = (.583, .502)
TAPE_XY = (.417, .682)
SBOWL_XY = (.633, -.080)

# Calculator resting pose tilted cleanly in the burl bowl cradle (aligned with grasp normal at t = 4.50 s):
# zc = face normal, yc = horizontal toward LCD (-y), xc = down-front along width
_zc = np.array([-.767, -.085, .636])
_zc /= np.linalg.norm(_zc)
_yc = np.cross([0., 0., 1.], _zc); _yc /= np.linalg.norm(_yc)
_xc = np.cross(_yc, _zc); _xc /= np.linalg.norm(_xc)
# Model calc has origin at underside center (z=0), width=0.096 along x, length=0.146 along y, thick=0.0106
# Place center so gripped upper-right LCD edge (+yc) passes right through grasp midpoint [0.5232, 0.4153, -0.0032]
_P_GRIP = np.array([.5232, .4153, -.0032])
CALC_AT = (_P_GRIP + .020*_xc - .051*_yc - .0053*_zc).tolist()
CALC_Q = mat_quat(np.column_stack([_xc, _yc, _zc])).tolist()

# Align burl bowl yaw so its +x aligns with back of calc (-xc_xy)
BOWL_YAW = 6.3

HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0106, full=True, points=.005)))

scene = dict(
    title='Pick up the silver calculator from the wooden dish and put it on the table',
    task='calc_off_plate',
    exposure=.3,
    arm=HAND,
    real={'calc': .09},
    then=dict(seconds=1.0, move=(0, 0, 0)),
    objects=[
        dict(name='room', model=('concrete_room', dict(x0=-1.6, x1=.08, y0=-1.5, y1=2.2, z0=-.74, h=2.4)),
             at=[MID[0]+.25, MID[1], TOP], yaw=YAW),
        dict(name='table', model=('concrete_table', dict(depth=.40, length=1.19, height=.74)),
             at=[MID[0], MID[1], TOP], yaw=YAW),
        dict(name='burl_bowl', model=('burl_bowl', dict(r=.168, height=.018, base_h=.0095)),
             at=[BOWL_XY[0], BOWL_XY[1], TOP+.0003], yaw=BOWL_YAW),
        dict(name='calc', model=('calc', dict(width=.096, length=.146, thick=.0106, rise=0.)),
             at=CALC_AT, quat=CALC_Q, **loose('plastic', .14)),
        dict(name='tape', model=('tape_roll', dict(r=.052, core=.038, height=.048)),
             at=[TAPE_XY[0], TAPE_XY[1], TOP+.0003], **loose('plastic', .12)),
        dict(name='silver_bowl', model=('silver_bowl', dict(r_top=.094, r_foot=.048, height=.064)),
             at=[SBOWL_XY[0], SBOWL_XY[1], TOP+.0003], **loose('metal', .28)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('calc_off_plate'),
)


def success(r):
    tr = r.track('calc')
    p = tr[-1]
    pts = r.points('calc')
    # Off the burl bowl (bowl center at BOWL_XY, radius 0.138 m) and resting flat on the concrete table
    off_bowl = float(np.hypot(p[0]-BOWL_XY[0], p[1]-BOWL_XY[1])) > .20
    on_table = -.004 < pts[:, 2].min()-TOP < .006 and -.12 < p[1] < .35 and .28 < p[0] < .75
    flat = settled(r, 'calc')
    still = r.speed('calc') < .02
    up = r.track('calc')[:, 2]-r.track('calc')[0, 2]       # taken off, not swept off: at some moment it hung between the jaws
    taken = any(np.linalg.norm(r.points('calc', i=i)-r.frame('hand', i)[1], axis=1).min() < .012 for i in range(0, len(up), 5) if up[i] > .015)
    others = all(np.linalg.norm(r.track(n)[-1, :2] - r.track(n)[0, :2]) < .06 for n in ('tape', 'silver_bowl'))
    return dict(
        taken=taken,
        off_bowl=off_bowl,
        on_table=on_table,
        flat=flat,
        still=still,
        put_down=r.falls('calc') < 1.,
        released=r.distance('hand', 'calc') > .05,
        others_stay=others,
        moved_cm=round(float(np.linalg.norm(p[:2] - tr[0, :2])*100), 1),
    )
