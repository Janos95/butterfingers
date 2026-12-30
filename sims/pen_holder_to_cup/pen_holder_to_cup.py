"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-10-26/Thu_Oct_26_18%3A41%3A43_2023/recordings/MP4/20521388.mp4 | 0–1.02 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move the green pen holder next to the white paper cup. Recording: DROID RAIL+d027f2ae+2023-10-26-18h-41m-43s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

4.1 s: the jaws close in the two notches between the large tubes (46 mm), carry the holder 32 cm to the other side of the desk, 10 cm above it, turn it by 47 degrees and let it go there at 7.1 s.
Measured: holder (honeycomb of 50 mm, 84, 60 and 48 mm high), crayon, pencil (moved 5 mm along itself, within the measuring error: in the video the holder does not end on its tip), cup, keyboard with both room cameras; the second one is doubtful, its lines of sight pass the first's by 1 to 10 mm. The jaws' width
fits the 50 mm: fingers 22 mm wide rest in notches of 120 degrees. Marker, second pencil, mouse, laptop, screen, cloth from one camera and the table's height.
Guesses: walls of 2 mm and weight of the holder, all other weights, room. Left out: cables, a kettle, a second screen, a scrap of plastic in the holder; the cloth is stiff.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, YAW = -.0520, 3.7                                   # height of the desk, turn of its front edge
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
START = .6085, -.1115


def on(x, y, up=.0002):
    return [x, y, round(TOP+up, 4)]



scene = dict(
    title='Move the green pen holder next to the white paper cup', task='pen_holder_to_cup',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.046, full=True, points=.005))), then=dict(seconds=.8, move=(0, 0, 0)),
    objects=[
        dict(name='holder', model='green_pen_holder', at=on(*START), yaw=-9.6, **loose('plastic', .11)),
        dict(name='cup', model='cup_nook_paper', at=on(.5750, .4250), **loose('paper', .010)),
        dict(name='crayon', model='orange_crayon', at=on(.5457, -.0186), yaw=55.7, **loose('plastic', .022)),
        dict(name='pencil', model='yellow_hex_pencil', at=on(.5751, .1320), yaw=35.1, **loose('wood', .006)),
        dict(name='far_pencil', model='yellow_hex_pencil', at=on(.5720, -.3330), yaw=214.7, **loose('wood', .006)),
        dict(name='marker', model='green_marker', at=on(.6350, -.4105), **loose('plastic', .018)),
        dict(name='desk', model='meeting_desk', at=[.5000, 0, TOP], yaw=YAW),
        dict(name='room', model='crate_meeting_room', at=[0, 0, 0], yaw=YAW),
        dict(name='stand', model=('rail_stand', dict(ground=-.7998)), at=[0, 0, 0]),
    ],
    views=views('pen_holder_to_cup'),
)


def success(r):
    p, cup = r.frame('holder')[1], r.frame('cup')[1]
    others = max(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) for n in ('cup', 'crayon', 'marker', 'far_pencil'))
    return dict(next_to_cup=np.linalg.norm((r.points('holder')-cup)[:, :2], axis=1).min() < .17, on_the_desk=abs(r.points('holder')[:, 2].min()-TOP) < .008, upright=settled(r, 'holder'), put_down=r.falls('holder') < 1.3, still=r.speed('holder') < .05,
                others_stay=others < .06 and r.tilt('cup') < 30, let_go=np.linalg.norm(r.points('holder')-r.frame('hand')[1], axis=1).min() > .02)
