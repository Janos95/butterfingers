"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0080/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=7337.280,7360.000 | 7337.280–7360.000 s | Licence: CC BY 4.0

Put the blue notebook into the yellow drawer of a black box that is pulled out only in part. Recording: hifi4_pick_up_the_office_supplies_and_put_them_into_the_open_storage_box__0080_510, 2.3 to 22.7 s (CC BY 4.0).

The notebook lies flat and is only 13 thick: it has to be drawn over the table's edge (the film: 8 cm) and taken there from in front. The drawer is open over 186 mm, the
notebook is 213 long: it goes in slanted, its far end under the black sleeve, and its near end has to come down behind the front wall.

Measured: one fit of 3 head and 3 wrist pictures (.6 pixels) says 141 to 145 (+-15) wide at the table's height and 1.4 long to wide, so an A5 notebook, 148 x 213; 12 to 13 thick by the jaws' gap; the drawer is 182 (+-6) wide and
the sleeve 194, from their ratio to the notebook in two pictures; 186 (+-8) of the drawer stand out. Heights (drawer 52, front 48, sleeve 62) from one wrist picture, +-8. Guesses: the drawer's whole length (245), card of 2.5,
weights, friction. The box stands turned by 7 degrees, 35 cm beside the notebook, both 5 cm behind the edge.
STAND-IN: the notebook is one stiff piece; the real one's pages fan out a little and its cover gives in the jaws.
THE PATH IS OURS, for one arm: in the film a second hand helps to draw the notebook and to push it in.
"""
import numpy as np

from engine.materials import loose

BOX, YAW, OUT = (.175, .050), 6.5, .186                  # middle of the drawer's front, its turn, how far it stands out of the sleeve
WIDE, LONG, FLOOR = .182, .245, .0025
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
at = lambda x, y, z=0.: [BOX[0]+c*x-s*y, BOX[1]+s*x+c*y, z]

scene = dict(
    title='Put the blue notebook into the yellow drawer of the black box, so that it lies flat on the bottom of the drawer, and let go of it',
    task='notebook_in_drawer_box', exposure=.6, start_over='path first',
    objects=[
        dict(name='notebook', model='blue_notebook', at=[-.175, .050+.1065, .0001], yaw=1.5, **loose('leather', .30)),
        dict(name='drawer', model='notebook_tray', at=at(0, 0, .0001), yaw=YAW, **loose('paper', .15)),
        dict(name='sleeve', model='notebook_sleeve', at=at(0, OUT, .0001), yaw=YAW, **loose('paper', .17)),
        dict(name='table', model=('stool_plain_table', dict(size=(1.4, .80), top=(.80, .68, .52))), at=[0, .40, 0]),
        dict(name='room', model='plain_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.42, -.30, .62), target=(.03, .08, .0), fov=45), dict(eye=(.62, .05, .35), target=(.10, .10, .02), fov=48)],
)


def success(r):
    p = r.points('notebook', 'drawer')
    x, y, z = np.abs(p[:, 0]).max(), p[:, 1], p[:, 2]
    # between the drawer's walls (182 x 245 outside), its underside on the bottom: on the front wall one end would stand 45 mm high, on the sleeve 60
    return dict(inside=bool(x < WIDE/2 and y.min() > 0 and y.max() < LONG), on_the_bottom=bool(-.002 < z.min() < FLOOR+.004 and z.max() < FLOOR+.013+.006), still=r.speed('notebook') < .03, box_stands=r.tilt('drawer') < 5,
                released=np.linalg.norm(r.points('notebook', 'hand'), axis=1).min() > .01, front_mm=1e3*y.min(), high_mm=1e3*z.max())
