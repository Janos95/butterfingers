"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-10-31/Tue_Oct_31_13%3A45%3A02_2023/recordings/MP4/25455306.mp4 | 0–2.83 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the black lid with the grey handle off the toy pot and lay it on the table.
Recording: DROID PennPAL+c5f808b7+2023-10-31-13h-45m-02s (12 s; a person teleoperates a Franka, CC-BY 4.0), the recorded path unedited.
The hand comes from the near side of the table, shuts its jaws on the flat grey handle of the lid (6.5 to 7 s, 26 mm), lifts the lid off the pot, carries it away to the left as the arm sees it and lets go over the bare table between pot and black tray (10 s).
Measured with both room cameras: the table's height (.0118, five corners of black tape), pot, lid and handle, plate, sauce bottles, teal pot, small pan, kettle, tray, green cup, chocolate box, by clicks in both pictures.
The wrist camera's place is that of clip_on_peg (same lab).
Guessed: weights; the fruit on the plate, one still life; the oven's front edge comes from single clicks that disagree by 4 to 7 cm along it.
Weak point: the pot turns by about 30 degrees (by eye) while the lid is taken off, in the video by about 3.
Fixed: everything but lid, pot and the ketchup bottle.
For this path the arm stands on the other side of the table and grips the lid elsewhere (jaws 40 mm apart, the recorded hand 23); the outside camera looks from the recorded arm's side.
The training start (first place in `work`) is ours as well: beside the oven, where the wrist picture shows neither pot nor lid."""
from pathlib import Path

import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.0322, -.0747, .1401, .00025, .98802, .15428, .00207], 370.1, 0.         # the wrist camera of the same arm, fitted to a chessboard (clip_on_peg)
TOP = .0118                                              # the table: five corners of black tape, each from both room cameras (.009 to .0125)
POT = [.7585, .0560]
E = TOP+.0002

scene = dict(
    title='Take the black lid off the pot with the grey handles and put it on the white table', task='far_black_lid_off_pot', exposure=.8, start_over='path start',
    work=[[.75, .65, TOP+.12], *np.load(Path(__file__).with_name('far_black_lid_off_pot.npz'))['work'].round(3).tolist()],         # the first: where the arm waits, so that the wrist picture does not show the thing
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.026, full=True, points=.005))),
    objects=[
        dict(name='lid', model='side_handle_lid', at=[*POT, E+.0870+.0002], yaw=-67., **loose('plastic', .055)),
        dict(name='pot', model='fry_pot', at=[*POT, E], yaw=-80, **loose('plastic', .150)),
        dict(name='plate', model='deep_plate', at=[.5310, .0060, E]),
        dict(name='fruit', model='fruit_display', at=[.5310, .0060, E+.0190]),
        dict(name='ketchup', model=('sauce', dict(r=.0195, shoulder=.0940, height=.1190)), at=[.7455, -.0985, E], **loose('plastic', .045)),
        dict(name='sauce', model=('sauce', dict(r=.0165, shoulder=.0700, height=.1130)), at=[.6640, -.1930, E]),
        dict(name='cream', model='corn_dish', at=[.8950, -.0230, E], yaw=100),
        dict(name='rest', model='fruit_table_clutter', at=[0, 0, TOP]),
        dict(name='tray', model='breakfast_black_tray', at=[.4200, .2700, E], yaw=75),
        dict(name='blue_pot', model=('blue_pot', dict(height=.0860)), at=[.9299, .2997, E], yaw=60),
        dict(name='pan', model=('toy_pan', dict(r=.0560)), at=[.9225, .1435, E], yaw=-75),
        dict(name='pan_lid', model='toy_lid', at=[.9225, .1435, E+.0212], yaw=-60),
        dict(name='kettle', model='teal_kettle', at=[.9640, .4890, E], yaw=60),
        dict(name='bowl', model='mint_bowl', at=[.8809, -.3620, E]),
        dict(name='white_plate', model='paper_plate', at=[.4450, -.2880, E]),
        dict(name='blue_dish', model=('small_saucer', dict(r=.0520, height=.0120)), at=[.4660, -.1350, E]),
        dict(name='oven', model=('breakfast_oven', dict(door_fixed=True)), at=[.6850, .6120, E], yaw=88),
        dict(name='table', model=('breakfast_table', dict(depth=.900, y0=-.790, y1=1.060)), at=[.2500, 0., TOP], yaw=2.),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('far_black_lid_off_pot'),
)


def success(r):
    p, h, pot = r.points('lid'), r.track('lid'), r.track('pot')
    return dict(on_table=-.003 < p[:, 2].min()-TOP < .004, flat=not 6 <= r.tilt('lid') <= 135, was_on_pot=np.linalg.norm(h[0][:2]-pot[0][:2]) < .01, beside_pot=np.linalg.norm(h[-1][:2]-pot[-1][:2]) > .125,
                pot_stays=np.linalg.norm(pot[-1]-pot[0]) < .06 and r.tilt('pot') < 30, put_down=r.falls('lid') < 1.3, still=r.speed('lid') < .03, released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                pot_moved_mm=1e3*np.linalg.norm(pot[-1]-pot[0]))
