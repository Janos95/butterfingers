"""Numbers shared by the sims of the DROID recordings AUTOLab+7cb094d5 (toy kitchen); no Blender needed."""
from engine.materials import hinge

# The wrist camera: pose in the hand frame, focal length at a width of 640, no fisheye (as TRI in models/scenes/robot_views.py). Fitted together with the kitchen's place in three recordings: 5 finger pins (2 px rms)
# and 13 corners of the kitchen in wrist pictures (6 px). Some of these recordings have it stored turned by half a turn: the pictures show the fingers at the bottom.
LAB = [.0322, -.0740, .1400, .0040, .9880, .1540, -.0082], 366.1, 0.
MASS = dict(upper=1.05, lower=.60, middle=.35)           # kg: volume times the density of wood, handles and the dispenser's box with them


def door(name, angle=0.):
    """A door of the toy kitchen, open by so many degrees. The doors are light and swing on by themselves: in 10h-58m-28s the lower one is let go at 64 degrees with 120 degrees/s and still has 105 half a second later
    (its handle, followed through 15 frames of the room camera): .7 rad/s2, .009 Nm in all. In 09h-53m-05s the tall one swings from 85 to 18 degrees at 78 degrees/s without getting slower (outline in 4 wrist pictures).
    The furniture hinge of engine/materials.py (.13 Nm) would stop them half way. Brushed open in 10h-58m-28s the tall door stops dead at 155 degrees: that is where the model's hinge ends."""
    return {**hinge(MASS[name], .26, angle=angle), 'friction': .006, 'damping': .002}


OPEN = 'robotiq_hand', dict(grip=.080, full=True)        # for recordings in which the jaws stay open: the bars behind the fingertips stand as they do there, not halfway to shut
