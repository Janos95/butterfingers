"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0365/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=11596.480,11606.200 | 11596.480–11606.200 s | Licence: CC BY 4.0

Pick up the roll of tape by its wall. Recording: hifi3_pick_up_the_tape.

One finger goes into the roll and one stays outside, down to the table; they close on the near wall at 6.5 s, drag the roll a little towards the
wearer and lift it at 7 s. Measured: the wall fills a gap of 23 mm, outer diameter 12 cm, place to about 5 mm. The height, 48 mm, is what such rolls have.
"""
import numpy as np

from engine.success import in_jaws

PLACE = [.2190, .2690]
TURN = 30.5
c, s = np.cos(np.radians(TURN)), np.sin(np.radians(TURN))
at = lambda x, y, z=0: [-.086+c*x+s*y, .405+s*x-c*y, z]        # from the table's far left corner: along its far edge, and towards the wearer

scene = dict(
    title='Pick up the tape', task='hifi3_pick_up_the_tape', exposure=1.35,
    objects=[
        dict(name='tape', model='tape_roll', at=[*PLACE, 0], yaw=70, mass=.25, friction=.6),
        dict(name='table', model=('maple_table', dict(size=(1.10, .75))), at=at(0, .75), yaw=TURN),
        dict(name='clip', model='bulldog_clip', at=at(.75, .14), yaw=60),
        dict(name='far_table', model=('white_desk', dict(size=(1.2, .7))), at=[.80, 2.05, 0], yaw=30),
        dict(name='chair', model='office_chair', at=[1.497, .169, -.74], yaw=-60),
        dict(name='chair_2', model='office_chair', at=[1.35, 1.25, -.74], yaw=-150),
        dict(name='chair_3', model='office_chair', at=[-.75, 2.05, -.74], yaw=40),
        dict(name='room', model=('work_hall', dict(floor='dark_boards', back='red_brick', y1=2.9)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.62, -.18, .44), target=(.18, .20, .08), fov=52), dict(eye=(-.32, -.06, .38), target=(.20, .22, .08), fov=52)],
)


def success(r):
    # Held at the end, off the table and over the wearer's side of it: the wall still between the fingers.
    grip = [np.linalg.norm(r.local(r.points('tape', i=i), 'hand', i), axis=1).min() for i in (-min(150, len(r.states)), -1)]
    back = min(100, len(r.states))
    return dict(lifted=r.points('tape')[:, 2].min() > .03, in_hand=max(grip) < .03 or in_jaws(r, 'tape'), steady_in_hand=np.linalg.norm(r.local(r.frame('tape')[1], 'hand')-r.local(r.frame('tape', -back)[1], 'hand', -back)) < .01)
