"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-02-12/Mon_Feb_12_13%3A33%3A15_2024/recordings/MP4/20252535.mp4 | 0–4.383 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the small black ladle/scoop on top of the glass jar with a brown cork lid.
Recording: DROID TRI+52ca9b6a+2024-02-12-13h-33m-15s.

In the green-wall modern kitchen, the arm reaches across the L-shaped white quartz counter, grips the small black
plastic scoop/ladle by its handle at 8.2-8.6 s (22.7 mm measured jaw width), lifts and carries it ~81 cm right over
the cylindrical glass jar with a flat brown cork lid, sets it onto the cork lid at 16.5-17.3 s, and retracts clear
through 18.5 s.
Measured: both calibrated room cameras (20252535, 25947356) give counter inside L-corner ([0.583, 0.122, 0.149], 1.2 mm
ray gap), cork lid top center ([0.664, -0.079, 0.343], 1.8 mm ray gap -> jar height 0.194 m), and cardboard tube top
(4.9 mm gap); scoop start pose from the recorded grasp at 8.6 s.
Guesses: scoop mass (0.035 kg), jar mass (0.65 kg, drawn as pale solid glass), background props and room walls.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = 0.149
JAR_AT = [0.664, -0.079, TOP + 0.0004]
# Counter L-corner is at [0.583, 0.122, TOP] -> in faucet_green_kitchen local frame, L-corner is at (x=0, y=+0.36)!
# Check counter yaw in 2147: jar at [0.664, -0.079], scoop at [0.502, 0.568] on left L-return wing -> CAB_AT ~ [0.583, -0.238, TOP], yaw ~ 0!
CAB_AT = [0.583, -0.238, TOP]
CAB_YAW = 0.0

scene = dict(
    title='Put the black scoop on top of the glass jar with a brown lid',
    task='ladle_on_jar',
    exposure=-0.25,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=0.0227, full=True, points=.005))),
    objects=[
        dict(name='ladle', model='black_ladle', at=[0.501, 0.570, TOP + 0.0004], yaw=69.5,
             **loose('plastic', 0.035)),
        dict(name='jar', model='faucet_glass_jar', at=JAR_AT, yaw=180.0, **loose('glass', 0.65)),
        dict(name='kitchen', model=('faucet_green_kitchen', dict(with_drawer=False, with_jar_props=True)),
             at=CAB_AT, yaw=CAB_YAW),
        dict(name='room', model='green_room', at=[0, 0, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('ladle_on_jar'),
)


def success(r):
    p = r.points('ladle', of='jar')
    j_track = r.track('jar')
    on_lid = (np.hypot(*p[:, :2].T).min() < 0.055
              and 0.188 < p[:, 2].min() < 0.215
              and p[:, 2].max() < 0.260)
    hand_clear = np.linalg.norm(r.points('ladle') - r.frame('hand')[1], axis=1).min() > 0.05
    return dict(
        on_lid=bool(on_lid),
        jar_stays=float(np.linalg.norm(j_track[-1] - j_track[0])) < .06 and r.tilt('jar') < 30,
        still=r.speed('ladle') < 0.05 and r.speed('jar') < 0.05,
        put_down=r.falls('ladle') < 1.,
        hand_clear=bool(hand_clear),
    )
