"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-22/Mon_Jan_22_11%3A10%3A01_2024/recordings/MP4/20252535.mp4 | 0–4.567 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the green cap onto the whiteboard marker that stands on a small table, without knocking it over. DROID TRI+52ca9b6a+2024-01-22-11h-10m-01s (CC-BY 4.0), whole recording.

A person drives the robot: jaws shut on the cap at 5.6 s, above the marker at 8 s, then eight seconds of feeling for it; down from 15.5 s, let go at 17.4 s, away.
Measured in both room cameras (they agree with those of remote_on_book, filmed 16 minutes earlier, to 5 mm; table, sofa and room are that sim's): marker 115 mm tall, 121 with the cap (+-2), barrel 17, neck 9.6, felt 6.4 mm thick (+-1);
cap 28 mm long, 16.6 to 17.6 thick; places by rays that meet to 1 to 5 mm.
Never seen, so guessed: the inside of the cap (mouth 15.4 mm, a cone, a tube with .3 mm of play round the neck), weights (marker 14 g, cap 3 g).
STAND-IN: no press fit; the cap comes to rest on the dome by its weight. Book, remote control, card and crayons lie fixed; the drawer, open in the film, is shut.
The recorded path (cap_on_marker.npz) knocks the marker over in the sim at 10.5 s, 4 mm beside its tip: with the inside of the cap and the grip guessed, that says little. The Franka's path is ours.
Checked: .5 to 3 mm off 16 of 16 pass; nothing, always open, fist and 25 mm beside the goal fail; 0 of 32 random tries near the goal; passes with rests of 10 s; overflow 0; 41 ticks/s on a shared card.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, MID, YAW = -.0935, (.6310, -.0340), 1.5
SEAT = .0948                                              # the cap's mouth over the marker's foot, when it is on

scene = dict(
    title='Put the green cap onto the marker that stands on the table and push it down all the way, without knocking the marker over', task='cap_on_marker', exposure=.6, clearance=.3,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0174, full=True, points=.005))),
    objects=[
        dict(name='marker', model='capped_board_marker', at=[.5228, -.0610, TOP+.0002], yaw=60, **loose('plastic', .014)),
        dict(name='cap', model='board_cap', at=[.5825, -.1095, TOP+.0002], yaw=0, **loose('plastic', .003)),
        dict(name='book', model='white_paperback', at=[.6740, .1190, TOP+.0052], quat=[np.cos(np.radians(6)/2), np.sin(np.radians(6)/2), 0, 0]),
        dict(name='tv', model=('dark_remote', dict(size=(.215, .045, .021), keys='tv')), at=[.6950, .1270, TOP+.0106], yaw=-8),
        dict(name='card', model=('white_card', dict(size=(.131, .071))), at=[.7190, -.0800, TOP+.0002], yaw=-6),
        dict(name='green_crayon', model=('thick_crayon', dict(length=.085)), at=[.7030, -.0080, TOP+.0002], yaw=193),
        dict(name='blue_crayon', model=('thick_crayon', dict(length=.078, rgb=(.05, .25, .45))), at=[.6860, .0120, TOP+.0002], yaw=215),
        dict(name='table', model='small_side_table', at=[*MID, TOP], yaw=YAW),
        dict(name='room', model='sofa_corner', at=[.1075, -.0525, 0]),
        dict(name='stand', model=('robot_stand', dict(ground=-.5998)), at=[0, 0, 0]),
    ],
    views=views('cap_on_marker'),
)


def success(r):
    (A, a), (B, b) = r.frame('marker'), r.frame('cap')
    R, p = A.T @ B, A.T @ (b-a)
    lean = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
    return dict(cap_down=abs(p[2]-SEAT) < .0015 and np.hypot(*p[:2]) < .002, cap_straight=lean < 4, marker_stands=r.tilt('marker') < 3 and abs(r.frame('marker')[1][2]-TOP) < .003, still=max(r.speed(n) for n in ('marker', 'cap')) < .02,
                released=np.linalg.norm(r.points('cap')-r.frame('hand')[1], axis=1).min() > .03, high_mm=1e3*(p[2]-SEAT), off_mm=1e3*np.hypot(*p[:2]))
