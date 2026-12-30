"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-10-26/Thu_Oct_26_17%3A43%3A45_2023/recordings/MP4/20521388.mp4 | 0–7.28 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A blue bottle of chewing gum is moved along a desk to a place next to a white paper cup. DROID RAIL+eh61f232+2023-10-26-17h-43m-45s, 31 s (CC-BY 4.0), the desk of pen_holder_to_cup an hour earlier, by day.

The hand waits 4.5 s, comes over the desk, closes on the bottle's lid at 15.6 s (55 mm), carries it 28 cm to the arm's left, feels its way down beside the cup, pushes the cup 2 cm with the bottle and lets go at 26.4 s.
Measured with both room cameras (both FINE): cup and bottle at start and end by rim and foot (1 to 4 px), the desk's height with them, the desk's front edge and right end, pen holder, mouse, keyboard, screen, camera ball by corners on the desk's plane or
seen in both (1 to 6 mm). Models of the desk's parts from crate_and_blocks.py; bottle, mouse, pens in the holder and the room by day are new.
In the sim the bottle ends 9 mm and the cup 10 mm from their places in the video.
Guesses: weights (bottle 120 g, holder with pens 170 g, mouse 130 g), the pens lean in the holder and are one piece with it, the cloth is a stiff low heap that leaves the bottle's place free, room and town outside the window.
The path of the recorded hand is unedited.
The rule: the bottle upright on the desk, its middle within 12.5 cm of the cup's (5 cm between them at most), put down and not thrown, still, the hand off it, the cup upright and moved by less than 6 cm."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, YAW, FRONT = -.0523, 2.3, .4795                     # height of the desk, turn of its front edge, where that edge crosses y = 0


def on(x, y, up=.0002):
    return [x, y, round(TOP+up, 4)]


scene = dict(
    title='Move the blue gum bottle next to the white paper cup', task='gum_bottle_to_cup', exposure=1.25,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.055, full=True, points=.005))),
    objects=[
        dict(name='gum', model='gum_bottle', at=on(.5877, -.2970), yaw=-60., **loose('plastic', .12)),
        dict(name='cup', model=('cup_nook_paper', dict(height=.1035)), at=on(.5843, .0190), **loose('paper', .010)),
        dict(name='mouse', model='dark_mouse', at=on(.5870, -.1985), yaw=6., **loose('plastic', .13)),
        dict(name='holder', model='full_holder', at=on(.6145, .2108), yaw=93.6, **loose('plastic', .17)),
        dict(name='desk', model='office_desk', at=[FRONT, 0, TOP], yaw=YAW),
        dict(name='room', model='day_office', at=[FRONT, 0, TOP], yaw=YAW),
        dict(name='stand', model=('rail_stand', dict(ground=-.7996)), at=[0, 0, 0]),
    ],
    views=views('gum_bottle_to_cup'),
)


def success(r):
    p, cup, was = r.frame('gum')[1], r.frame('cup')[1], r.track('cup')
    q = r.points('gum')
    return dict(next_to_cup=bool(np.linalg.norm((p-cup)[:2]) < .15), on_the_desk=bool(abs(q[:, 2].min()-TOP) < .004), upright=settled(r, 'gum'), cup_stands=bool(r.tilt('cup') < 30 and np.linalg.norm((was[-1]-was[0])[:2]) < .06),
                put_down=r.falls('gum') < 1.3, still=r.speed('gum') < .03, let_go=np.linalg.norm(q-r.frame('hand')[1], axis=1).min() > .03,
                x_mm=1e3*p[0], y_mm=1e3*p[1], cup_x=1e3*cup[0], cup_y=1e3*cup[1], apart_mm=1e3*np.linalg.norm((p-cup)[:2]))
