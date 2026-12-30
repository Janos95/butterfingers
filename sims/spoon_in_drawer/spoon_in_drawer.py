"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-06/Mon_Nov__6_10%3A51%3A33_2023/recordings/MP4/20252535.mp4 | 0–5.733 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the large spoon from the counter into the open drawer. Recording: DROID TRI+52ca9b6a+2023-11-06-10h-51m-33s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles, unedited. Island, drawer and cameras: models/scenes/island_setup.py. The spoon's length and place are clicked in both room cameras; the jaws
hold its neck at 11 mm, as recorded. Guesses: 65 g, friction .5. The other tools are part of the drawer or of the counter and do not move."""
from models.scenes.island_setup import TOP, Kitchen, clear

K = Kitchen('spoon_in_drawer')
scene = K.scene('Put the steel spoon from the counter into the open drawer', .011, [dict(name='spoon', model='big_spoon', mass=.065, friction=.5, **K.lie((.0046, -.0401, TOP+.0005), (.153, .1235, TOP+.0005)))])


def success(r):
    return dict(in_drawer=K.in_drawer(r, 'spoon'), hand_clear=clear(r, 'spoon') > .05, still=r.speed('spoon') < .02,
                laid_down=r.falls('spoon') < 1.3, top_mm=1e3*K.seen(r, 'spoon')[:, 2].max(), drawer_mm=1e3*(r.angle('island/drawer')-r.angle('island/drawer', 0)))
