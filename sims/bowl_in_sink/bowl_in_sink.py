"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-02-12/Mon_Feb_12_11%3A35%3A48_2024/recordings/MP4/20252535.mp4 | 0–3.2 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the metal bowl into the kitchen sink. Recording: DROID TRI+52ca9b6a+2024-02-12-11h-35m-48s.

The arm approaches the shiny stainless-steel mixing bowl on the white quartz counter left of the sink, grips its rolled
6 mm rim at 3.5-4.0 s (6.5 mm measured jaw width), lifts and carries it ~73 cm right over the stainless sink basin,
lowers it gently onto the sink floor/grid at 10.5-11.1 s, releases, and retracts clear through 13.5 s.
Measured: both calibrated room cameras (20252535, 25947356) give countertop height (TOP = 0.162 m), faucet base
([0.878, -0.021], 2.8 mm gap), air-gap ([0.871, -0.187], 1.3 mm gap, yaw -2.2 deg), and sink corners (5.0 mm gap);
the bowl from its rim and foot in both.
Guesses: bowl mass (0.18 kg), background counter props and room walls.
The original bowl stood 10 cm away from its real place and was too small, so the jaws took only the edge of the rim. Its rim (197 mm across), foot and height (57 mm)
and its place, and those of the saucepan and the pitcher behind it, were measured in both room cameras before the first touch.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP = 0.162
FAUCET_AT = [0.878, -0.021, TOP]
COUNTER_YAW = -2.2
BOWL = [.460, .499]

scene = dict(
    title='Put the metal bowl into the steel sink',
    task='bowl_in_sink',
    exposure=-0.35,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=0.0065, full=True, points=.005))),
    real={'bowl': 0.07},
    objects=[
        dict(name='bowl', model=('metal_bowl', dict(r_top=.0985, r_bot=.044, h=.057, bow=.5, seg=64)), at=[*BOWL, TOP + 0.0004], **loose('metal', 0.18)),
        dict(name='counter', model=('faucet_sink_counter', dict(with_faucet=True, with_pots=True, pots=((-.162, .425), (-.307, .4405)), pitcher=(.037, .14))),
             at=FAUCET_AT, yaw=COUNTER_YAW),
        dict(name='room', model='faucet_sink_room', at=[0, 0, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('bowl_in_sink'),
)


def success(r):
    p = r.points('bowl', of='counter')
    in_sink = (-0.46 < p[:, 0].min() and p[:, 0].max() < -0.055
               and -0.34 < p[:, 1].min() and p[:, 1].max() < 0.04
               and -0.23 < p[:, 2].min() < -0.17 and p[:, 2].max() < -0.07)
    hand_clear = np.linalg.norm(r.points('bowl') - r.frame('hand')[1], axis=1).min() > 0.05
    return dict(
        in_sink=bool(in_sink),
        upright=settled(r, 'bowl'),
        still=r.speed('bowl') < 0.05,
        put_down=r.falls('bowl') < 1.,
        hand_clear=bool(hand_clear),
    )
