"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0323/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=16277.600,16286.440 | 16277.600–16286.440 s | Licence: CC BY 4.0

Put the mouse down at the number pad end of the keyboard. Test only: held-out recording. Recording: hifi3_place_the_mouse_to_the_right_of_the_keyboard.

The hand takes the mouse on the left of the keyboard at 2.8 s, its jaws on both sides, lifts it over the keyboard and lets go of it on the other side at
6.3 s; the jaws open only .4 mm then and slip off upwards, so the mouse is made 66.4 mm wide, just narrower than that opening. Places come from clicks in
four to seven wrist frames, right to about 10 mm; the mouse starts about 15 mm from its clicks, where the closing jaws take it without turning it.
"""
import numpy as np

scene = dict(
    title='Move the mouse from the phone end of the keyboard to the number pad end and set it down beside the keyboard.', task='hifi3_place_the_mouse_to_the_right_of_the_keyboard', exposure=.8,
    objects=[
        dict(name='mouse', model=('silver_mouse', dict(width=.0664)), at=[-.2120, .1450, .0002], yaw=87, mass=.075, friction=.6),
        dict(name='keyboard', model=('keyboard', dict(size=(.437, .140))), at=[.122, .2285, .0002], yaw=23.6),
        dict(name='phone', model='phone', at=[-.304, .296, .0002], yaw=23),
        dict(name='lamp', model='column_lamp', at=[.345, .545, .0002], yaw=20),
        dict(name='desk', model=('white_desk', dict(size=(.83, .64))), at=[.092, .287, 0], yaw=23),
        dict(name='rack', model='steel_rack', at=[-1.55, 1.05, 0], yaw=35),
        dict(name='sunflowers', model='sunflower_pot', at=[-1.02, 1.12, .2402], yaw=20),
        dict(name='chair', model='office_chair', at=[1.15, .75, -.74], yaw=110),
        dict(name='room', model=('loft', dict(x0=-3.0, x1=3.0, y0=-2.4, y1=3.4, floor='white', back='windows', left='brick')), at=[0, 0, -.74], yaw=0),
    ],
    views=[dict(eye=(.10, -.52, .58), target=(.08, .22, .02), fov=62), dict(eye=(.66, -.06, .36), target=(.24, .27, .02), fov=60)],
)


def success(r):
    (c, s), k = (np.cos(np.radians(23.6)), np.sin(np.radians(23.6))), r.frame('mouse')[1]-(.122, .2285, 0)
    along, across = c*k[0]+s*k[1], c*k[1]-s*k[0]         # in the keyboard's own axes
    return dict(right_of_keyboard=.23 < along < .45, beside_it=abs(across) < .15, on_desk=abs(k[2]) < .004, flat=r.tilt('mouse') < 4, still=r.speed('mouse') < .02,
                released=r.distance('hand', 'mouse') > .10)
