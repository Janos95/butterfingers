"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-25/Thu_May_25_14%3A11%3A21_2023/recordings/MP4/23404442.mp4 | 0–3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the red pen out of the open wooden drawer and place it on the white lab bench. Recording: DROID IRIS+7dfa2da3+2023-05-25-14h-11m-21s (a person teleoperates a Franka, CC-BY 4.0).

The white lab bench (cart height +49 mm lower relative to bench than 14h-16m-25s; counter triangulated to z=+0.095 m within 1.8-3.5 mm) has an open wooden top
drawer (~30 cm) holding a dark-red pen. The arm reaches into the drawer, grips the pen barrel at 5.8-6.4 s (3.7 mm gap), lifts it over the drawer rim, carries
it rightward over the counter beside the textbook, and releases at 11.6-12.4 s. Guesses: pen 18 g plastic, drawer 2.8 kg runner slide from engine.materials.
The drawer opens 28.5 cm, then the arm's table is in its way.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose, slide

BENCH, YAW = (.515, .400, .095), -97.0
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    return [BENCH[0] + c * x - s * y, BENCH[1] + s * x + c * y, BENCH[2] + z]


def to_local(p):
    d = np.asarray(p) - np.asarray(BENCH)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])


HAND = dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0145, full=True, points=.005)))

scene = dict(
    title='Take the red pen out of the open drawer and put it on the counter',
    task='red_pen_out_drawer',
    exposure=.0,
    arm=HAND,
    objects=[
        dict(name='bench', model=('white_lab_bench', dict(drawer_open=.275, drw_bot=-.164)), at=list(BENCH), yaw=YAW,
             joints={'drawer': slide(mass=2.8, kind='runner', q0=.275, limits=[0., .285])}),
        dict(name='pen', model='red_pen', at=at(.0252, -.0991, -.1536), yaw=-107.5, **loose('plastic', .018)),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
    ],
    views=views('red_pen_out_drawer'),
)


def success(r):
    pp = to_local(r.track('pen')[-1])
    h = r.frame('hand')[1]
    return dict(
        pen_on_counter=(-.70 < pp[0] < 1.30) and (-.01 < pp[1] < .66) and (-.01 < pp[2] < .08),
        still=r.speed('pen') < .03,
        put_down=r.falls('pen') < 1.,
        hand_clear=np.linalg.norm(r.points('pen') - h, axis=1).min() > .05,
        drawer_stays=abs(r.angle('bench/drawer') - r.angle('bench/drawer', 0)) < .05,
        travel_mm=1e3 * float(np.linalg.norm(pp - to_local(r.track('pen')[0]))),
    )
# red_pen, red pen, k,
