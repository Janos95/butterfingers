"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-05-18/Thu_May_18_12%3A12%3A50_2023/recordings/MP4/23897859.mp4 | 0–4.28 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the glass lid off the toy pot and lay it on the stove plate beside it. Recording: DROID ILIAD+7ae1bcff+2023-05-18-12h-12m-50s (18.4 s; a person teleoperates a Franka, CC-BY 4.0), the recorded path unedited.

The hand comes from the side of the fridge to the pot on the right front plate of a wooden toy kitchen, shuts its jaws on the lid's knob, lifts the lid and sets it on the empty plate beside the pot, towards the sink, and lets go. The training start stands off
to the side (first place in `work`), so that the wrist picture does not show the lid.

Measured with both room cameras: three stove plates, the pot, the lid's knob at the start and where the lid ends, the pressure cooker on the fridge. The kitchen model is the one of the other sims of this toy kitchen, with the stove's plates drawn where these pictures show them.
Weak points: the height of the painted stove (.0659, from a sim of the same kitchen) and what the room cameras give (.059) differ by 7 mm. The pot is pushed 18 mm, in the video about 10. Weights are guessed. The lid's glass is drawn dark and solid.
The jaws grip the lid on 94 % of its way (Franka; recorded hand 91 %), and all the time it is in the air (`tools.grips`)."""
from pathlib import Path

import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

YAW, TOP = -87.4, .0659                                   # the kitchen's x axis (along its front to the right); the painted stove's height
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
MODEL, SEEN = np.mean([(.3165, .5350), (.3165, .6625), (.4485, .6625)], 0), np.mean([(.4960, -.1450), (.6230, -.1380), (.6275, -.2695)], 0)      # the middles of three stove plates in the kitchen's axes and as measured


def at(x, y, z=0.):
    """A place in the kitchen: x along its front to the right, y into the wall, z from its own zero, 7.65 cm under the counter."""
    x, y = x-MODEL[0], y-MODEL[1]
    return [round(float(SEEN[0]+c*x-s*y), 4), round(float(SEEN[1]+s*x+c*y), 4), round(z+TOP-.0765, 4)]


PLATE = TOP+.0024+.0002                                   # what stands on a stove plate stands on its black rings
POT, RIM = [.5025, -.2571], .0575
scene = dict(
    title='Take the lid off the grey pot and put it on the empty stove plate next to the pot, on the side of the sink', task='far_toy_lid_to_burner', exposure=.45, start_over='path start',
    work=[[.34, .17, TOP+.15], *np.load(Path(__file__).with_name('far_toy_lid_to_burner.npz'))['work'].round(3).tolist()],         # the first: where the arm waits, so that the wrist picture does not show the thing
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.030, full=True, points=.005))),
    objects=[
        dict(name='lid', model='toy_glass_lid', at=[*POT, PLATE+RIM+.0002], **loose('glass', .085)),
        dict(name='pot', model='grey_toy_pot', at=[*POT, PLATE], yaw=YAW, **loose('metal', .16)),
        dict(name='tomato', model=('red_tomato', dict(d=.036, h=.034)), at=[.4780, -.2330, PLATE+.0032], **loose('plastic', .02)),
        dict(name='kitchen', model=('toy_stove_kitchen', dict(open_door=False, sink='steel', stove=True)), at=at(0, 0), yaw=YAW),
        dict(name='cooker', model='pressure_cooker', at=at(-.193, .650, .4387), yaw=YAW+17.6),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('far_toy_lid_to_burner'),
)


def success(r):
    h, p, end = r.frame('lid')[1], r.points('lid'), np.array(at(.3165, .5350))
    pot = r.track('pot')
    return dict(on_plate=np.linalg.norm((h-end)[:2]) < .04 and abs(p[:, 2].min()-PLATE) < .004, level=not 5 <= r.tilt('lid') <= 135, was_on_pot=np.linalg.norm(r.frame('lid', 0)[1][:2]-pot[0][:2]) < .01,
                pot_stays=np.linalg.norm(pot[-1]-pot[0]) < .05 and r.tilt('pot') < 4, put_down=r.falls('lid') < 1.3, still=r.speed('lid') < .03, released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                off_cm=100*np.linalg.norm((h-end)[:2]), pot_moved_mm=1e3*np.linalg.norm(pot[-1]-pot[0]))
