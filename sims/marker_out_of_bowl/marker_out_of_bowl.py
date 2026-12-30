"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-04-27/Thu_Apr_27_15%3A35%3A54_2023/recordings/MP4/23404442.mp4 | 0–2.47 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the green marker out of the grey bowl and put it on the table. Recording: DROID IRIS+7dfa2da3+2023-04-27-15h-35m-54s (10.5 s, a person teleoperates a Franka, CC-BY 4.0).

Same light-wood IRIS corner table (leveled with slope 0.082,0.025) as marker_behind_bowl (18 s later).
The arm reaches into the matte-grey round bowl, grasps the green whiteboard marker (5.7 s, 18 mm jaws), lifts it out of the bowl,
carries it ~24 cm onto the light-wood table (8.2 s), releases cleanly, and retracts high by 10.4 s.
Measured in calibrated room cameras (refit.json, 1-1 px) and verified via camera overlays against room1, room2, and wrist views.
Guesses: bowl/marker masses and glaze/plastic friction from engine/materials.py, folded cloth static off to the side.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP = -.2385                                             # leveled light-wood tabletop z
BOWL = (.476, -.216)                                     # grey bowl center on table
MARKER = (.482, -.218)                                   # green marker resting inside grey bowl

scene = dict(
    title='Take the green marker out of the grey bowl',
    task='marker_out_of_bowl',
    exposure=.3,
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.018, full=True, points=.005))),
    objects=[
        dict(name='bowl', model='serving_grey_bowl', at=[*BOWL, TOP + .0003], **loose('glaze', .35)),
        dict(name='marker', model=('wide_white_marker', dict(green=True)), at=[*BOWL, TOP + .022], yaw=-40., **loose('plastic', .025)),
        dict(name='table', model='serving_wood_table', at=[.64, -.02, TOP], yaw=14.),
        dict(name='room', model='wood_corner_room', at=[0, 0, 0]),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
    ],
    then=dict(seconds=1.0, move=(0, 0, 0)),
    views=views('marker_out_of_bowl'),
)


def success(r):
    b, m = r.points('bowl'), r.points('marker')
    bc = r.frame('bowl')[1]
    out = np.hypot(*(m[:, :2] - bc[:2]).T).min()
    return dict(
        out_of_bowl=out > .065,
        on_table=-.003 < m[:, 2].min() - TOP < .014 and m[:, 2].max() - TOP < .040,
        bowl_stays=np.linalg.norm(r.track('bowl')[-1] - r.track('bowl')[0]) < .06 and r.tilt('bowl') < 30,
        released=np.linalg.norm(m - r.frame('hand')[1], axis=1).min() > .03,
        still=r.speed('marker') < .04 and r.speed('bowl') < .03,
        gap_mm=1e3 * out,
    )
