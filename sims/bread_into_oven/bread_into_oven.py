"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-06-15/Thu_Jun_15_13%3A39%3A51_2023/recordings/MP4/17368348.mp4 | about 3.667–10.333 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A slice of bread is taken from a red plate with a flat wooden spatula and brought into an open toaster oven. DROID ILIAD+j807b3f8+2023-06-15-13h-39m-51s, about frame 220 to 620.

The slice must not be gripped. A pushed blade only shoves it along: it has to be driven against the plate's far rim and the oven's open door until the blade is under more than half of it, 128 mm from the plate's
middle (120 mm is too little). Then the slice lies with its far edge under the door, 76 mm over the table: up by 12 mm, out sideways, and only then up. The slice hides the blade's tip in both pictures, so how far it is under
shows only when the bread is lifted. In the oven the blade is tilted and drawn out from under the slice.
Measured in both outside pictures (cameras fitted to the oven's corners): places of plate, slice, spatula, pot, cup, oven and door; plate 262 mm, slice 102 x 127 mm.
Guesses: thickness of the slice (17 mm, 55 g) and of the spatula (5 mm, its end bevelled to .8 mm), frictions from the table.
Stand-ins: real bread is soft and lets a thin blade slip under; here it is rigid with edges rounded by 7.5 mm. It lies flat in the plate, in the film it leans about 10 degrees on the rim towards the door.
The spatula lies a little farther from the plate than in the film, so that its blade is not under the plate's rim. Salt and toy fruit are fixed (they stand far off). The path is ours.
"""
import numpy as np

from engine.materials import hinge, loose
from engine.success import between

OVEN = (.790, -.110)
scene = dict(
    title='Use the wooden spatula to put the bread from the red plate fully onto the rack inside the toaster oven without gripping the bread. Leave the spatula outside the oven and the plate in place.', task='bread_into_oven',
    exposure=0.,
    objects=[
        dict(name='room', model=('wooden_office', dict(table=(.27, 1.03, -.80, .48), back=1.06)), at=[0, 0, 0]),
        dict(name='oven', model='black_oven', at=[*OVEN, .0002], joints={'door': dict(hinge(.60, .165), angle=97.5)}),
        dict(name='plate', model=('office_red_plate', dict(r=.1312, height=.0265)), at=[.553, -.268, .0003], **loose('glaze', .42)),
        dict(name='bread', model='white_slice', at=[.555, -.261, .0041], yaw=-152., **loose('food', .055)),
        dict(name='spatula', model='flat_spatula', at=[.285, -.405, .0003], yaw=-8., **loose('wood', .065)),
        dict(name='pot', model='small_steel_pot', at=[.4565, -.033, .0003], yaw=52., **loose('metal', .21)),
        dict(name='lid', model='steel_lid', at=[.4565, -.033, .0616], yaw=20., **loose('metal', .07)),
        dict(name='cup', model='flat_tumbler', at=[.503, .196, .0003], **loose('plastic', .09)),
        dict(name='bookend', model='office_bookend', at=[.655, .217, .0002], yaw=-41.),
        dict(name='salt', model='white_salt', at=[.490, .118, .0003], yaw=20.),
        dict(name='corn', model='yellow_corn', at=[.555, .085, .0003], yaw=80.),
        dict(name='jug', model='steel_jug', at=[.935, .135, .0002], yaw=150.),
    ],
    views=[dict(eye=[.10, .36, .55], target=[.62, -.19, .06], fov=52)],
)


def success(r):
    p, s = r.points('bread', 'oven'), r.points('spatula', 'oven')
    b, a = r.track('bread'), r.track('spatula')
    up = np.flatnonzero(b[:, 2] > .07)
    near = lambda i: np.linalg.norm(r.points('spatula', 'bread', i)[:, :2], axis=1).min() < .02 and np.abs(r.points('spatula', 'bread', i)[:, 2]).min() < .02
    return dict(in_the_oven=p[:, 0].min() > -.004 and p[:, 0].max() < .201 and p[:, 1].min() > -.101 and p[:, 1].max() < .169 and .095 < p[:, 2].min() < .160, on_the_spatula=len(up) > 0 and near(up[0]),
                never_gripped=not any(between(r, 'bread', q) for q in r.states[::10].astype(np.float32)), spatula_out=not ((s[:, 0] > -.002) & (s[:, 1] > -.10) & (s[:, 1] < .168) & (s[:, 2] > .09) & (s[:, 2] < .235)).any(),
                still=r.speed('bread', last=.3) < .02, plate_stays=np.linalg.norm(r.track('plate')[-1]-r.track('plate')[0]) < .10 and r.tilt('plate') < 20,
                others_stand=all(r.tilt(n) < 30 for n in ('pot', 'cup')), low_mm=1e3*p[:, 2].min(), front_mm=1e3*p[:, 0].min())
