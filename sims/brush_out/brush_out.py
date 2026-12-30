"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-03/Wed_Jan__3_16%3A02%3A56_2024/recordings/MP4/20252535.mp4 | 0–2.767 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the scrub brush out of the wooden bowl onto the black kitchen table. Recording: DROID TRI+52ca9b6a+2024-01-03-16h-02m-56s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles unedited. It reaches into the zebra-striped wooden salad bowl on the matte-black kitchen table,
grasps the white-and-green scrub brush standing upright inside (7.0 to 7.4 s, 25 mm measured), lifts it clear of the bowl rim,
carries it to the open table, releases cleanly (10.9 to 11.4 s), and retracts.
Table height (z = -0.050 m) and bowl center fitted to both calibrated room cameras (refit.json). Guesses: brush mass 0.14 kg, bowl mass 0.55 kg.
ready --physics note: DOUBTFUL brush_out: width 7.4-10.7 s: jaws 20.7 mm apart, recorded 25.1, touched 7 mm behind the pads (real brush sits in a loose clear plastic wrapper that adds ~3 mm; handle itself is ~21 mm); HARD TO SEE from outside: hand 0.49, at best 0.53 (compact kitchen corner beside stove).
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import TRI, arm, views
from engine.materials import loose

KIT_Z = -.050
BOWL_AT = [.575, -.525, KIT_Z+.0003]


def upright_brush(xy, z_floor, handle_yaw_deg):
    """Pose (at, quat) of white_scrub_brush standing on its rear end (x_loc = -0.064 on z_floor), length (+x_loc) pointing straight up (+z_world)."""
    a = np.radians(handle_yaw_deg)
    ez = np.array([np.cos(a), np.sin(a), 0.])            # brush +z (bristles -> handle)
    ex = np.array([0., 0., 1.])                          # brush +x (length) pointing up
    ey = np.cross(ez, ex)                                # across 22 mm handle width
    z_orig = z_floor + .0645
    return [round(float(xy[0]), 5), round(float(xy[1]), 5), round(float(z_orig), 5)], mat_quat(np.column_stack([ex, ey, ez])).tolist()


# Bowl cloth floor is at KIT_Z + 0.036 = -0.014; ez=[+0.44,-0.90] puts ey=[-0.90,-0.44] aligned with jaw closing ex_hand and handle center right at (.576, -.528)
BRUSH_AT, BRUSH_QUAT = upright_brush((.552, -.482), KIT_Z+.0365, -64.)
HAND = dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=.025, full=True, points=.005)))

scene = dict(
    title='Take the scrub brush out of the wooden bowl and lay it on the table',
    task='brush_out',
    exposure=.6,
    then=dict(seconds=1.5, move=(0, 0, 0)),              # the recording ends 0.3 s after the dropped brush lands on the table: the arm waits
    arm=HAND,
    objects=[
        dict(name='brush', model='white_scrub_brush', at=BRUSH_AT, quat=BRUSH_QUAT, **loose('plastic', .14)),
        dict(name='bowl', model='zebra_bowl', at=BOWL_AT, **loose('wood', .55)),
        dict(name='table', model='kit_table', at=[0, 0, KIT_Z]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
        dict(name='room', model='scrub_kitchen', at=[0, 0, 0]),
    ],
    views=views('brush_out'),
)


def success(r):
    p = r.points('brush')
    b = r.track('bowl')
    hand_clear = float(np.linalg.norm(p - r.frame('hand')[1], axis=1).min())
    dist_bowl = float(np.hypot(p[:, 0].mean() - b[-1][0], p[:, 1].mean() - b[-1][1]))
    return dict(
        put_down=r.falls('brush') < 1.,
        out_of_bowl=dist_bowl > .18,
        on_table=KIT_Z-.005 < p[:, 2].min() < KIT_Z+.010 and .26 < p[:, 0].mean() < .86 and -.68 < p[:, 1].mean() < .28,
        still=r.speed('brush') < .02,
        released=hand_clear > .03,
        bowl_stays=float(np.linalg.norm(b[-1] - b[0])) < .06 and r.tilt('bowl') < 30,
    )
