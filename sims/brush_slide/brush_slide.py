"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-22/Mon_May_22_16%3A12%3A16_2023/recordings/MP4/23404442.mp4 | 0–2.35 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Slide a hand brush by its handle over a table, to the table's corner. Recording: DROID IRIS+7dfa2da3+2023-05-22-16h-12m-16s
(a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. It closes on the black handle at 6.8 s (jaws 37 mm), slides the brush 15 cm to the left and turns it by 55 degrees on the table
until 8.6 s, lets go at 9.1 s and leaves. The brush rests on its shell and its bristles, the handle stands free 15 mm over the table, before and after.
Measured: the brush, its shape and place, from 14 points clicked in both room cameras at the start and at the end (rays pass within 6 mm), its handle's width from the
jaws; the outlines of lid and food box, the rims of mug and cup, the table's corner and edges (2 px). In the replay the handle's end comes to rest 7 mm from where the
video shows it.
Guesses: masses (brush 160 g); bristles do not bend and slide like plastic; what hides below the shell. The clear food box is drawn pale and solid, the
sweets lie fast on the table (the video does not touch them)."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP, YAW = -.0605, -13.6                                 # height of the table; its turn seen from the arm
CORNER = (.4283, .1495)                                  # the table's corner at the arm's left
SWEETS = [(.232, -.518, -72), (.207, -.544, -99), (.150, -.545, -155), (.182, -.590, -102), (.192, -.640, -85), (.040, -.516, -163), (.095, -.548, -137), (.060, -.556, -128), (.112, -.575, -103)]
HAND = dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.036, full=True)))

scene = dict(
    title='Slide the hand brush by its black handle to the table corner next to the chair and turn it by at least 35 degrees, its bristles towards the corner', task='brush_slide', exposure=.35, arm=HAND,
    objects=[
        dict(name='brush', model='office_brush', at=[.4575, -.2977, TOP+.0003], yaw=45.5, **loose('plastic', .16)),
        dict(name='lid', model='office_red_lid', at=[.6215, -.3695, TOP+.0003], yaw=61.2, **loose('plastic', .030)),
        dict(name='mug', model='xmas_mug', at=[.5704, -.5112, TOP+.0003], yaw=-4., **loose('glaze', .38)),
        dict(name='box', model='clear_food_box', at=[.7170, -.2731, TOP+.0003], yaw=8.3, **loose('plastic', .045)),
        dict(name='cup', model=('paper_cup', dict(r=.0460, foot=.0330, height=.1150)), at=[.7849, -.0436, TOP+.0003], **loose('paper', .011)),
        dict(name='office', model=('oak_office', dict(ground=-.72, sweets=SWEETS)), at=[*CORNER, TOP], yaw=YAW),
        dict(name='stand', model=('office_low_stand', dict(ground=round(TOP-.72, 4))), at=[0, 0, 0]),
    ],
    views=views('brush_slide'),
)


def success(r):
    (a, p), (b, q) = r.frame('brush', 0), r.frame('brush')
    middle = b @ [.17, 0, .015]+q
    turned = np.degrees((np.arctan2(b[1, 0], b[0, 0])-np.arctan2(a[1, 0], a[0, 0])+np.pi) % (2*np.pi)-np.pi)
    gone = {n: np.linalg.norm(r.track(n)[-1]-r.track(n)[0]) for n in ('lid', 'mug', 'box', 'cup')}
    return dict(at_corner=np.hypot(*(middle[:2]-CORNER)) < .27, turned=turned > 35, on_table=r.tilt('brush') < 4 and abs(q[2]-TOP) < .006,
                still=r.speed('brush') < .02, let_go=np.linalg.norm(r.points('brush')-r.frame('hand')[1], axis=1).min() > .03,
                others_stay=max(gone.values()) < .06 and max(r.tilt(n) for n in ('mug', 'box', 'cup')) < 30,
                corner_mm=1e3*np.hypot(*(middle[:2]-CORNER)), turned_deg=turned, handle_moved_mm=1e3*np.linalg.norm(q-p))
